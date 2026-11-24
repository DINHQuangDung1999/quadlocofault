from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from modules import GCNLayer, TemporalConvBlock
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable


class GCNTemporalEncoder(nn.Module):
    """Encode a ``[q, qdot, previous_action, omega, gravity, command]`` history."""

    ISAAC_JOINT_ORDER = (
        "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
        "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
        "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
    )
    LEG_GROUPED_JOINT_IDS = (0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11)

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        node_base_dim: int,
        projection_dim: int,
        gcn_hidden_dim: int,
        tcn_hidden_dim: int,
        tcn_out_dim: int,
        gcn_out_dim: int,
        edges: list[tuple[int, int]],
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.node_base_dim = node_base_dim
        self.num_nodes = num_nodes
        self.num_joints = num_nodes - 1
        if self.num_joints != 12 or node_dim != 3 or node_base_dim != 9:
            raise ValueError(
                "GCNTemporalEncoder requires 12 joints with three features per joint "
                "and nine base/command features."
            )
        self.projection_dim = projection_dim
        self.tcn_hidden_dim = tcn_hidden_dim
        self.gcn_hidden_dim = gcn_hidden_dim
        self.tcn_out_dim = tcn_out_dim
        self.gcn_out_dim = gcn_out_dim
        adj = self._build_adj(num_nodes, edges)
        self.register_buffer("adj_norm", self._normalize_adj(adj))
        self.register_buffer(
            "joint_permutation",
            torch.tensor(self.LEG_GROUPED_JOINT_IDS, dtype=torch.long),
        )
        # ``joint_permutation`` converts Isaac Lab joint order into GCN node
        # order (grouped by leg). Predictions returned to PPO must use the
        # original Isaac Lab order so they align with ``faulty_joint_idx``.
        self.register_buffer("inverse_joint_permutation", torch.argsort(self.joint_permutation))

        self.mlp_joint = nn.Sequential(
            nn.LazyLinear(128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, tcn_out_dim)
        )

        self.mlp_base = nn.Sequential(
            nn.LazyLinear(128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, tcn_out_dim)
        )

        self.gcn1 = GCNLayer(tcn_out_dim, gcn_hidden_dim)
        self.gcn2 = GCNLayer(gcn_hidden_dim, gcn_out_dim)
        # self.gcn3 = GCNLayer(gcn_hidden_dim, gcn_out_dim)

    @staticmethod
    def _build_adj(num_nodes: int, edges: list[tuple[int, int]]) -> torch.Tensor:
        adj = torch.zeros(num_nodes, num_nodes)
        for i, j in edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        adj = adj + torch.eye(num_nodes)
        return adj

    @staticmethod
    def _normalize_adj(adj: torch.Tensor) -> torch.Tensor:
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0
        d_inv_sqrt = torch.diag(degree_inv_sqrt)
        return d_inv_sqrt @ adj @ d_inv_sqrt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, history_length, feature_dim = x.shape
        expected_dim = self.node_base_dim + self.num_joints * self.node_dim
        if feature_dim != expected_dim:
            raise ValueError(f"Expected input feature_dim={expected_dim}, got {feature_dim}")

        position = x[:, :, :self.num_joints]
        velocity = x[:, :, self.num_joints:2 * self.num_joints]
        previous_action = x[:, :, 2 * self.num_joints:3 * self.num_joints]
        x_base = x[:, :, 3 * self.num_joints:3 * self.num_joints + self.node_base_dim]
        x_joints = torch.stack(
            [
                position[:, :, self.joint_permutation],
                velocity[:, :, self.joint_permutation],
                previous_action[:, :, self.joint_permutation],
            ],
            dim=-1,
        )
        B, H, D = x.shape

        x_joints = x_joints.permute(0,2,1,3).flatten(2,3)
        x_joints = self.mlp_joint(x_joints)

        x_base = self.mlp_base(x_base.flatten(1,2)).unsqueeze(1)
        x_graphs = torch.concat([x_joints, x_base], dim = 1)

        # breakpoint()
        hid = F.elu(self.gcn1(x_graphs, self.adj_norm))
        hid = F.elu(self.gcn2(hid, self.adj_norm))
        # hid = F.elu(self.gcn3(hid, self.adj_norm))
        # breakpoint()
        return hid


class EquivGCNTemporalEncoder(nn.Module):
    """C2-equivariant temporal GCN with two mirrored seven-node halves.

    Node order:
        0: left base copy
        1..3: FL hip, thigh, calf
        4..6: RL hip, thigh, calf
        7: right base copy
        8..10: FR hip, thigh, calf
        11..13: RR hip, thigh, calf

    The right-side physical observations are mapped into the left-side
    canonical coordinates before shared temporal encoding. This follows the
    sign-aware encoder / equivariant GNN separation used by MS-PPO.
    """
    # Reorder Isaac joint features from
    # [FL/FR/RL/RR hip, FL/FR/RL/RR thigh, FL/FR/RL/RR calf]
    # directly into graph order:
    # [FL hip/thigh/calf, RL hip/thigh/calf, FR hip/thigh/calf,
    # RR hip/thigh/calf].
    _JOINT_PERMUTATION = [0, 4, 8, 2, 6, 10, 1, 5, 9, 3, 7, 11]

    def __init__(
        self,
        node_dim: int,
        node_base_dim: int,
        gcn_hidden_dim: int,
        gcn_out_dim: int,
        canonicalize_reflection: bool = True,
        num_gcn_layers: int = 2,
        fault_node_injection: bool = False,
    ) -> None:
        super().__init__()
        if node_dim != 3:
            raise ValueError(f"EquivGCNTemporalEncoder expects three joint features, got {node_dim}.")
        if node_base_dim != 9:
            raise ValueError(f"EquivGCNTemporalEncoder expects nine base features, got {node_base_dim}.")

        self.canonicalize_reflection = canonicalize_reflection
        self.fault_node_injection = fault_node_injection
        self.node_dim = node_dim
        self.node_base_dim = node_base_dim
        self.num_joints = 12

        self.register_buffer("joint_permutation", torch.tensor(self._JOINT_PERMUTATION, dtype=torch.long))
        joint_reflection_sign = torch.ones(self.num_joints)
        joint_reflection_sign[[6, 9]] = -1.0
        self.register_buffer(
            "joint_reflection_sign", joint_reflection_sign, persistent=False
        )
        # Sagittal reflection signs for [angular velocity, gravity, command].
        self.register_buffer(
            "base_reflection_sign",
            torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]),
        )

        adjacency = self._build_adjacency()
        self.register_buffer("adj_norm", self._normalize_adjacency(adjacency))

        temporal_dim = 31 if fault_node_injection else 32
        self.mlp_joint = nn.Sequential(
            nn.LazyLinear(128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, temporal_dim)
        )
        self.mlp_base = nn.Sequential(
            nn.LazyLinear(128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, temporal_dim)
        )
        # Shared node weights and a reflection-invariant adjacency make these
        # graph convolutions equivariant to the left/right node permutation.
        self.gcn1 = GCNLayer(32, gcn_hidden_dim)
        self.gcn2 = GCNLayer(gcn_hidden_dim, gcn_out_dim)
        if num_gcn_layers not in (2, 3):
            raise ValueError("num_gcn_layers must be 2 or 3.")
        self.gcn3 = GCNLayer(gcn_out_dim, gcn_out_dim) if num_gcn_layers == 3 else None

    @staticmethod
    def _build_adjacency() -> torch.Tensor:
        edges = [
            (0, 1), (1, 2), (2, 3),
            (0, 4), (4, 5), (5, 6),
            (0, 7),
            (7, 8), (8, 9), (9, 10),
            (7, 11), (11, 12), (12, 13),
        ]
        adjacency = torch.eye(14)
        for source, target in edges:
            adjacency[source, target] = 1.0
            adjacency[target, source] = 1.0
        return adjacency

    @staticmethod
    def _normalize_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
        degree_inv_sqrt = adjacency.sum(dim=1).pow(-0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0
        return degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]

    def _encode_temporal(self, joints: torch.Tensor, bases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        joints = joints.permute(0, 2, 1, 3).flatten(2, 3)
        joints = self.mlp_joint(joints)
        bases = bases.permute(0, 2, 1, 3).flatten(2, 3)
        bases = self.mlp_base(bases)
        return joints, bases

    def project_nodes(self, x: torch.Tensor, fault_probs: torch.Tensor | None = None) -> torch.Tensor:
        # Python shape validation is only meaningful outside tracing.
        if not torch.jit.is_tracing() and (x.ndim != 3 or x.shape[-1] != 45):
            raise ValueError("Expected history shape (batch, history, 45).")

        position = x[:, :, :12]
        velocity = x[:, :, 12:24]
        previous_action = x[:, :, 24:36]
        base = x[:, :, 36:45]

        joints = torch.stack(
            (
                position[:, :, self.joint_permutation],
                velocity[:, :, self.joint_permutation],
                previous_action[:, :, self.joint_permutation],
            ),
            dim=-1,
        )

        # Canonicalize right hips (FR and RR, at graph-joint indices 6 and 9);
        # thigh/calf coordinates already share the left-side convention for
        # the Go2 joint definitions.
        if self.canonicalize_reflection:
            joints = joints * self.joint_reflection_sign.view(1, 1, -1, 1)
            bases = torch.stack((base, base * self.base_reflection_sign), dim=2)
        else:
            # Matched ablation: same topology and weights, raw physical coordinates.
            bases = torch.stack((base, base), dim=2)
        joints, bases = self._encode_temporal(joints, bases)
        if self.fault_node_injection:
            if fault_probs is None or fault_probs.shape[-1] != 12:
                raise ValueError("Fault-node injection requires 12 joint probabilities.")
            joint_fault_probs = fault_probs.index_select(1, self.joint_permutation).unsqueeze(-1)
            joints = torch.cat((joints, joint_fault_probs), dim=-1)
            bases = torch.cat((bases, bases.new_zeros(bases.shape[0], 2, 1)), dim=-1)

        graph = torch.stack(
            (
                bases[:, 0], 
                joints[:, 0], joints[:, 1], joints[:, 2],
                joints[:, 3], joints[:, 4], joints[:, 5], 
                bases[:, 1],
                joints[:, 6], joints[:, 7], joints[:, 8], 
                joints[:, 9], joints[:, 10], joints[:, 11],
            ),
            dim=1,
        )
        return graph

    def forward(self, x: torch.Tensor, fault_probs: torch.Tensor | None = None) -> torch.Tensor:
        graph = self.project_nodes(x, fault_probs)
        hidden = F.elu(self.gcn1(graph, self.adj_norm))
        hidden = F.elu(self.gcn2(hidden, self.adj_norm))
        if self.gcn3 is not None:
            hidden = F.elu(self.gcn3(hidden, self.adj_norm))
        return hidden


class HistoryMLPEncoder(nn.Module):
    """Encode raw 45-D observation history without graph or symmetry operations."""

    def __init__(self, history_length: int, output_dim: int) -> None:
        super().__init__()
        self.history_length = history_length
        self.mlp = nn.Sequential(
            nn.Linear(history_length * 45, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, output_dim), nn.ELU(),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and (
            history.ndim != 3 or history.shape[1:] != (self.history_length, 45)
        ):
            raise ValueError(f"Expected history shape (batch, {self.history_length}, 45).")
        # A singleton feature axis keeps the actor's graph-mean interface intact.
        return self.mlp(history.flatten(start_dim=1)).unsqueeze(1)


class FaultResidualTCN(nn.Module):
    """Encode global history into joint-fault logits and FiLM parameters."""

    _LEFT_JOINT_IDS = [0, 2, 4, 6, 8, 10]
    _RIGHT_JOINT_IDS = [1, 3, 5, 7, 9, 11]
    _RIGHT_HIP_IDS = [1, 3]

    def __init__(
        self,
        hidden_dim: int,
        film_dim: int,
        film_scale: float = 0.5,
        num_fault_classes: int = 12,
    ) -> None:
        super().__init__()
        if num_fault_classes not in (12, 13):
            raise ValueError(
                f"num_fault_classes must be 12 or 13, got {num_fault_classes}."
            )
        self.film_scale = film_scale
        self.use_film = True
        self.film_dim = film_dim
        self.num_fault_classes = num_fault_classes
        self.register_buffer("left_joint_ids", torch.tensor(self._LEFT_JOINT_IDS, dtype=torch.long))
        self.register_buffer("right_joint_ids", torch.tensor(self._RIGHT_JOINT_IDS, dtype=torch.long))
        self.register_buffer("right_hip_ids", torch.tensor(self._RIGHT_HIP_IDS, dtype=torch.long))
        self.register_buffer("mirror_joint_ids", torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]))
        self.register_buffer("mirror_joint_sign", torch.tensor([-1.0] * 4 + [1.0] * 8))
        self.register_buffer("mirror_base_sign", torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]))

        self.tcn = nn.Sequential(
            TemporalConvBlock(45, 2*hidden_dim, kernel_size=3, dilation=1),
            TemporalConvBlock(2*hidden_dim, 2*hidden_dim, kernel_size=3, dilation=2),
            TemporalConvBlock(2*hidden_dim, 2*hidden_dim, kernel_size=3, dilation=4),
            TemporalConvBlock(2*hidden_dim, hidden_dim, kernel_size=3, dilation=8),
        )
        self.fault_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, num_fault_classes),
        )
        self.film_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, 2 * film_dim),
        )
        final_film_layer = self.film_head[-1]
        nn.init.zeros_(final_film_layer.weight)
        nn.init.zeros_(final_film_layer.bias)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # These fixed reflection maps were added after older EquivGCN checkpoints.
        # Supply the current constants so strict loading still validates every
        # learned parameter, while accepting checkpoints from either version.
        for name in ("mirror_joint_ids", "mirror_joint_sign", "mirror_base_sign"):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = getattr(self, name).detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _symmetry_features(self, history: torch.Tensor) -> torch.Tensor:
        """Return pair means/differences and base features with shape [B, H, 45]."""
        position = history[:, :, :12].clone()
        velocity = history[:, :, 12:24].clone()
        previous_action = history[:, :, 24:36].clone()
        base = history[:, :, 36:45]

        # Express right hip signals in the corresponding left-hip coordinates.
        position[:, :, self.right_hip_ids] *= -1.0
        velocity[:, :, self.right_hip_ids] *= -1.0
        previous_action[:, :, self.right_hip_ids] *= -1.0

        position_left = position.index_select(2, self.left_joint_ids)
        position_right = position.index_select(2, self.right_joint_ids)
        velocity_left = velocity.index_select(2, self.left_joint_ids)
        velocity_right = velocity.index_select(2, self.right_joint_ids)
        action_left = previous_action.index_select(2, self.left_joint_ids)
        action_right = previous_action.index_select(2, self.right_joint_ids)
        return torch.cat(
            (
                0.5 * (position_left + position_right),
                0.5 * (velocity_left + velocity_right),
                0.5 * (action_left + action_right),
                0.5 * (position_left - position_right),
                0.5 * (velocity_left - velocity_right),
                0.5 * (action_left - action_right),
                base,
            ),
            dim=-1,
        )

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing() and (history.ndim != 3 or history.shape[-1] != 45):
            raise ValueError("Expected history shape (batch, history, 45).")

        tcn_input = self._symmetry_features(history).permute(0, 2, 1)
        fault_features = self.tcn(tcn_input)[:, :, -1]
        fault_logits = self.fault_head(fault_features)
        if not self.use_film:
            zeros = fault_logits.new_zeros((fault_logits.shape[0], self.film_dim))
            return fault_logits, zeros, zeros
        raw_gamma, raw_beta = self.film_head(fault_features.detach()).chunk(2, dim=-1)
        gamma = self.film_scale * torch.tanh(raw_gamma)
        beta = self.film_scale * torch.tanh(raw_beta)
        return fault_logits, gamma, beta

    def forward_symmetric(self, history: torch.Tensor) -> torch.Tensor:
        """Fault logits that swap joint indices under left/right reflection."""
        if self.num_fault_classes != 12:
            raise ValueError("Symmetric fault logits require 12 joint classes.")
        mirrored_history = torch.cat(
            (
                history[:, :, 0:12].index_select(2, self.mirror_joint_ids) * self.mirror_joint_sign,
                history[:, :, 12:24].index_select(2, self.mirror_joint_ids) * self.mirror_joint_sign,
                history[:, :, 24:36].index_select(2, self.mirror_joint_ids) * self.mirror_joint_sign,
                history[:, :, 36:45] * self.mirror_base_sign,
            ),
            dim=-1,
        )
        logits, _, _ = self.forward(history)
        mirrored_logits, _, _ = self.forward(mirrored_history)
        return 0.5 * (logits + mirrored_logits.index_select(1, self.mirror_joint_ids))


class FaultResidualMLP(nn.Module):
    """MLP alternative to :class:`FaultResidualTCN`.

    The input symmetry transformation, classification head, detached FiLM
    branch, output scaling, and return interface intentionally match the TCN.
    Only the history feature extractor differs: the complete transformed
    history is flattened and processed by an MLP.
    """

    _LEFT_JOINT_IDS = [0, 2, 4, 6, 8, 10]
    _RIGHT_JOINT_IDS = [1, 3, 5, 7, 9, 11]
    _RIGHT_HIP_IDS = [1, 3]

    def __init__(
        self,
        history_length: int,
        hidden_dim: int,
        film_dim: int,
        mlp_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        film_scale: float = 0.5,
        num_fault_classes: int = 12,
    ) -> None:
        super().__init__()
        if history_length <= 0:
            raise ValueError(f"history_length must be positive, got {history_length}.")
        if not mlp_hidden_dims:
            raise ValueError("mlp_hidden_dims must contain at least one layer.")
        if num_fault_classes not in (12, 13):
            raise ValueError(
                f"num_fault_classes must be 12 or 13, got {num_fault_classes}."
            )

        self.history_length = history_length
        self.film_scale = film_scale
        self.use_film = True
        self.film_dim = film_dim
        self.num_fault_classes = num_fault_classes
        self.register_buffer("left_joint_ids", torch.tensor(self._LEFT_JOINT_IDS, dtype=torch.long))
        self.register_buffer("right_joint_ids", torch.tensor(self._RIGHT_JOINT_IDS, dtype=torch.long))
        self.register_buffer("right_hip_ids", torch.tensor(self._RIGHT_HIP_IDS, dtype=torch.long))

        feature_layers: list[nn.Module] = []
        input_dim = history_length * 45
        for output_dim in mlp_hidden_dims:
            feature_layers.extend((nn.Linear(input_dim, output_dim), nn.ELU()))
            input_dim = output_dim
        feature_layers.append(nn.Linear(input_dim, hidden_dim))
        feature_layers.append(nn.ELU())
        self.mlp = nn.Sequential(*feature_layers)

        self.fault_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, num_fault_classes),
        )
        self.film_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, 2 * film_dim),
        )
        final_film_layer = self.film_head[-1]
        nn.init.zeros_(final_film_layer.weight)
        nn.init.zeros_(final_film_layer.bias)

    def _symmetry_features(self, history: torch.Tensor) -> torch.Tensor:
        """Return pair means/differences and base features with shape [B, H, 45]."""
        position = history[:, :, :12].clone()
        velocity = history[:, :, 12:24].clone()
        previous_action = history[:, :, 24:36].clone()
        base = history[:, :, 36:45]

        position[:, :, self.right_hip_ids] *= -1.0
        velocity[:, :, self.right_hip_ids] *= -1.0
        previous_action[:, :, self.right_hip_ids] *= -1.0

        position_left = position.index_select(2, self.left_joint_ids)
        position_right = position.index_select(2, self.right_joint_ids)
        velocity_left = velocity.index_select(2, self.left_joint_ids)
        velocity_right = velocity.index_select(2, self.right_joint_ids)
        action_left = previous_action.index_select(2, self.left_joint_ids)
        action_right = previous_action.index_select(2, self.right_joint_ids)
        return torch.cat(
            (
                0.5 * (position_left + position_right),
                0.5 * (velocity_left + velocity_right),
                0.5 * (action_left + action_right),
                0.5 * (position_left - position_right),
                0.5 * (velocity_left - velocity_right),
                0.5 * (action_left - action_right),
                base,
            ),
            dim=-1,
        )

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing() and (
            history.ndim != 3
            or history.shape[1] != self.history_length
            or history.shape[2] != 45
        ):
            raise ValueError(
                f"Expected history shape (batch, {self.history_length}, 45)."
            )

        mlp_input = self._symmetry_features(history).flatten(start_dim=1)
        fault_features = self.mlp(mlp_input)
        fault_logits = self.fault_head(fault_features)
        if not self.use_film:
            zeros = fault_logits.new_zeros((fault_logits.shape[0], self.film_dim))
            return fault_logits, zeros, zeros
        raw_gamma, raw_beta = self.film_head(fault_features.detach()).chunk(2, dim=-1)
        gamma = self.film_scale * torch.tanh(raw_gamma)
        beta = self.film_scale * torch.tanh(raw_beta)
        return fault_logits, gamma, beta


class EquivGCNActor(nn.Module):
    """Actor with a symmetry-biased temporal GCN history encoder."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        output_dim: int = 12,
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        gcn_hidden_dim: int = 16,
        gcn_out_dim: int = 16,
        num_gcn_layers: int = 2,
        tcn_hidden_dim: int = 16,
        fault_encoder_type: str = "tcn",
        use_film: bool = True,
        use_fault_gate: bool = True,
        actor_latent_input: str = "both",
        supervise_fault: bool = True,
        graph_reflection_equivariant: bool = True,
        graph_encoder_type: str = "equivariant_14",
        healthy_encoder_type: str = "graph",
        fault_mlp_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        fault_node_injection: bool = False,
        setup: int = 1,
        **_: object,
    ) -> None:
        super().__init__()
        if setup != 1:
            raise ValueError("EquivGCNActor currently supports only setup=1.")

        self.obs_hist_length, self.obs_dim = obs["history"].shape[1:]
        self.action_dim = output_dim
        self.gcn_hidden_dim = gcn_hidden_dim
        self.gcn_out_dim = gcn_out_dim
        self.setup = setup
        self.use_film = use_film
        if actor_latent_input not in ("both", "fault", "gcn"):
            raise ValueError(f"Unknown actor_latent_input: {actor_latent_input!r}.")
        if not supervise_fault and actor_latent_input == "gcn":
            raise ValueError("Unsupervised fault latent must be an actor input.")
        self.use_fault_gate = use_fault_gate
        self.actor_latent_input = actor_latent_input
        self.supervise_fault = supervise_fault
        self.fault_node_injection = fault_node_injection
        if fault_node_injection and (
            graph_encoder_type != "equivariant_14"
            or healthy_encoder_type != "graph"
            or fault_encoder_type != "tcn"
            or actor_latent_input != "gcn"
            or use_film
            or not supervise_fault
        ):
            raise ValueError(
                "Fault-node injection requires the equivariant graph, TCN fault encoder, "
                "supervised fault logits, GCN-only actor latent, and no FiLM."
            )

        if obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
            self.obs_hist_normalizer = EmpiricalNormalization((self.obs_hist_length, self.obs_dim))
        else:
            self.obs_normalizer = nn.Identity()
            self.obs_hist_normalizer = nn.Identity()

        if distribution_cfg is not None:
            distribution_cfg = distribution_cfg.copy()
            dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
            mlp_output_dim = self.distribution.input_dim
        else:
            self.distribution = None
            mlp_output_dim = output_dim

        if healthy_encoder_type == "mlp":
            self.gcn_encoder = HistoryMLPEncoder(
                history_length=self.obs_hist_length,
                output_dim=gcn_out_dim,
            )
        elif healthy_encoder_type != "graph":
            raise ValueError(f"Unknown healthy_encoder_type: {healthy_encoder_type!r}.")
        elif graph_encoder_type == "equivariant_14":
            self.gcn_encoder = EquivGCNTemporalEncoder(
                node_dim=3,
                node_base_dim=9,
                gcn_hidden_dim=gcn_hidden_dim,
                gcn_out_dim=gcn_out_dim,
                canonicalize_reflection=graph_reflection_equivariant,
                num_gcn_layers=num_gcn_layers,
                fault_node_injection=fault_node_injection,
            )
        elif graph_encoder_type == "standard_13":
            # Match the standard GCN's single-base topology and raw joint
            # coordinates, while retaining this actor's TCN, FiLM, and PPO loss.
            self.gcn_encoder = GCNTemporalEncoder(
                num_nodes=13,
                node_dim=3,
                node_base_dim=9,
                projection_dim=8,
                gcn_hidden_dim=gcn_hidden_dim,
                tcn_hidden_dim=tcn_hidden_dim,
                tcn_out_dim=32,
                gcn_out_dim=gcn_out_dim,
                edges=[
                    (0, 1), (1, 2), (3, 4), (4, 5),
                    (6, 7), (7, 8), (9, 10), (10, 11),
                    (12, 0), (12, 3), (12, 6), (12, 9),
                ],
            )
        else:
            raise ValueError(f"Unknown graph_encoder_type: {graph_encoder_type!r}.")
        if fault_encoder_type == "tcn":
            self.fault_residual_encoder = FaultResidualTCN(
                hidden_dim=tcn_hidden_dim,
                film_dim=gcn_out_dim,
            )
        elif fault_encoder_type == "mlp":
            self.fault_residual_encoder = FaultResidualMLP(
                history_length=self.obs_hist_length,
                hidden_dim=tcn_hidden_dim,
                film_dim=gcn_out_dim,
                mlp_hidden_dims=fault_mlp_hidden_dims,
            )
        else:
            raise ValueError(
                "fault_encoder_type must be either 'tcn' or 'mlp', "
                f"got {fault_encoder_type!r}."
            )
        # tcn_path = "/home/dung-admin/quadloco_ws/quadlocofault/datasets/prop_fault/FTNet-Isaac-Velocity-Rough-Unitree-Go2-Play-v0/2026-07-27_11-45-57/fault_tcn_runs/2026-07-27_11-53-18/best.pt"
        # self.fault_residual_encoder.load_state_dict(
        #     torch.load(tcn_path, weights_only=False)['classifier_state_dict'], 
        #     strict=False
        #     )
        # # Freeze the temporal feature extractor.
        # self.fault_residual_encoder.tcn.requires_grad_(False)

        # # Explicitly keep both output heads trainable.
        # self.fault_residual_encoder.fault_head.requires_grad_(True)
        # self.fault_residual_encoder.film_head.requires_grad_(True)
        
        if not self.use_film:
            self.fault_residual_encoder.use_film = False
            self.fault_residual_encoder.film_head = nn.Identity()

        actor_input_dim = self.obs_dim
        if actor_latent_input in ("both", "fault"):
            actor_input_dim += self.action_dim
        if actor_latent_input in ("both", "gcn"):
            actor_input_dim += gcn_out_dim
        self.actor_mlp = MLP(actor_input_dim, mlp_output_dim, actor_hidden_dims, activation)
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.actor_mlp)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[int, torch.Tensor, tuple[torch.Tensor, torch.Tensor]],
    ]:
        obs_policy = self.obs_normalizer(obs["policy"])
        obs_history = self.obs_hist_normalizer(obs["history"])
        if self.fault_node_injection:
            fault_logits = self.fault_residual_encoder.forward_symmetric(obs_history)
            fault_probability = torch.sigmoid(fault_logits).detach()
            gcn_code = self.gcn_encoder(obs_history, fault_probability)
            gamma = fault_logits.new_zeros((fault_logits.shape[0], self.gcn_out_dim))
            beta = gamma
        else:
            gcn_code = self.gcn_encoder(obs_history)
            fault_logits, gamma, beta = self.fault_residual_encoder(obs_history)
        gcn_latent = gcn_code.mean(dim=1)
        # fault_probability = torch.sigmoid(fault_logits).detach()
        pos_weight = fault_logits.new_full(
                    (fault_logits.shape[-1],), 1.0
                ).to(fault_logits.device)
        calibrated_logits = fault_logits - torch.log(
            torch.as_tensor(pos_weight, device=fault_logits.device)
        )
        fault_probability = torch.sigmoid(calibrated_logits).detach()
        fault_vector = fault_probability if self.supervise_fault else fault_logits
        fault_gate = (
            fault_probability.amax(dim=1, keepdim=True)
            if self.use_fault_gate
            else torch.ones_like(fault_probability[:, :1])
        )
        fused_latent = gcn_latent
        if self.use_film:
            fused_latent = (1.0 + fault_gate * gamma) * gcn_latent + fault_gate * beta
        actor_parts = [obs_policy]
        if self.actor_latent_input in ("both", "fault"):
            actor_parts.append(fault_vector)
        if self.actor_latent_input in ("both", "gcn"):
            actor_parts.append(fused_latent)
        actor_input = torch.cat(actor_parts, dim=-1)
        mlp_output = self.actor_mlp(actor_input)

        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                action = self.distribution.sample()
            else:
                action = self.distribution.deterministic_output(mlp_output)
        else:
            action = mlp_output
        return action, (self.setup, fault_logits, (gamma, beta))

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def get_hidden_state(self) -> HiddenState:
        return None

    def detach_hidden_state(
        self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("EquivGCNActor has no output distribution.")
        return self.distribution.kl_divergence(old_params, new_params)

    def as_jit(self) -> nn.Module:
        """Return the complete deterministic actor path for TorchScript export."""
        return _TorchEquivGCNActor(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the complete deterministic actor path for ONNX export."""
        return _OnnxEquivGCNActor(self, verbose)

    def update_normalization(self, obs: TensorDict) -> None:
        if isinstance(self.obs_normalizer, EmpiricalNormalization):
            self.obs_normalizer.update(obs["policy"])
            self.obs_hist_normalizer.update(obs["history"])


class _TorchEquivGCNActor(nn.Module):
    """Deployable deterministic EquivGCN actor with explicit tensor inputs."""

    def __init__(self, model: EquivGCNActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.obs_hist_normalizer = copy.deepcopy(model.obs_hist_normalizer)
        self.gcn_encoder = copy.deepcopy(model.gcn_encoder)
        self.fault_residual_encoder = copy.deepcopy(model.fault_residual_encoder)
        self.actor_mlp = copy.deepcopy(model.actor_mlp)
        self.use_film = model.use_film
        self.use_fault_gate = model.use_fault_gate
        self.actor_latent_input = model.actor_latent_input
        self.supervise_fault = model.supervise_fault
        self.fault_node_injection = model.fault_node_injection
        self.obs_dim = model.obs_dim
        self.obs_hist_length = model.obs_hist_length
        if model.distribution is not None:
            self.deterministic_output = (
                model.distribution.as_deterministic_output_module()
            )
        else:
            self.deterministic_output = nn.Identity()

        # Loading weights into LazyLinear parameters does not necessarily
        # replace the LazyLinear module class. TorchScript then tries to
        # compile LazyModuleMixin's keyword-argument initialization hook,
        # which it does not support. One eager pass converts every copied lazy
        # layer to its concrete Linear form before scripting or ONNX tracing.
        export_device = model.gcn_encoder.adj_norm.device
        with torch.no_grad():
            self.forward(
                torch.zeros(1, self.obs_dim, device=export_device),
                torch.zeros(
                    1,
                    self.obs_hist_length,
                    self.obs_dim,
                    device=export_device,
                ),
            )

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        obs = self.obs_normalizer(obs)
        obs_history = self.obs_hist_normalizer(obs_history)

        if self.fault_node_injection:
            fault_logits = self.fault_residual_encoder.forward_symmetric(obs_history)
            fault_probability = torch.sigmoid(fault_logits)
            gcn_latent = self.gcn_encoder(obs_history, fault_probability).mean(dim=1)
            gamma = fault_logits.new_zeros((fault_logits.shape[0], 1))
            beta = gamma
        else:
            gcn_latent = self.gcn_encoder(obs_history).mean(dim=1)
            fault_logits, gamma, beta = self.fault_residual_encoder(obs_history)
        fault_probability = torch.sigmoid(fault_logits)
        fault_vector = fault_probability if self.supervise_fault else fault_logits
        fault_gate = (
            fault_probability.amax(dim=1, keepdim=True)
            if self.use_fault_gate
            else torch.ones_like(fault_probability[:, :1])
        )
        fused_latent = gcn_latent
        if self.use_film:
            fused_latent = (1.0 + fault_gate * gamma) * gcn_latent + fault_gate * beta
        actor_parts = [obs]
        if self.actor_latent_input in ("both", "fault"):
            actor_parts.append(fault_vector)
        if self.actor_latent_input in ("both", "gcn"):
            actor_parts.append(fused_latent)
        actor_input = torch.cat(actor_parts, dim=-1)
        return self.deterministic_output(self.actor_mlp(actor_input))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent export state (no-op for this feed-forward actor)."""
        pass


class _OnnxEquivGCNActor(_TorchEquivGCNActor):
    """ONNX wrapper supplying input metadata and representative tensors."""

    def __init__(self, model: EquivGCNActor, verbose: bool = False) -> None:
        super().__init__(model)
        self.verbose = verbose

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(1, self.obs_dim),
            torch.zeros(1, self.obs_hist_length, self.obs_dim),
        )

    @property
    def input_names(self) -> list[str]:
        return ["obs", "obs_history"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
