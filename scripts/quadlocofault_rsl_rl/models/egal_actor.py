"""One shared equivariant graph: fault classification, then three action layers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from models.equiv_gcn_actor import EquivGCNActor, EquivGCNTemporalEncoder
from modules import GCNLayer
from rsl_rl.modules import HiddenState, MLP
from rsl_rl.modules.distribution import GaussianDistribution


class IndependentJointHeads(nn.Module):
    """Twelve untied 32-128-64-1 action heads in physical joint order."""

    def __init__(self, activation: str) -> None:
        super().__init__()
        self.heads = nn.ModuleList(MLP(32, 1, (128, 64), activation) for _ in range(12))

    def forward(self, joint_features: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [head(joint_features[:, index]) for index, head in enumerate(self.heads)],
            dim=-1,
        )


class StagedFaultGraphEncoder(EquivGCNTemporalEncoder):
    """Classify faults after one graph layer and inject probabilities for three more."""

    _JOINT_NODES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13)

    def __init__(self) -> None:
        super().__init__(
            node_dim=3,
            node_base_dim=9,
            gcn_hidden_dim=32,
            gcn_out_dim=32,
            canonicalize_reflection=True,
            num_gcn_layers=3,
        )
        self.register_buffer("joint_nodes", torch.tensor(self._JOINT_NODES))
        self.register_buffer("inverse_joint_permutation", torch.argsort(self.joint_permutation))
        self.fault_head = nn.Linear(32, 1)
        # Reserve one channel for the scalar probability after classification.
        self.inject_projection = nn.Linear(32, 31)
        self.gcn4 = GCNLayer(32, 32)

    def _fault_features(self, nodes: torch.Tensor) -> torch.Tensor:
        return F.elu(self.gcn1(nodes, self.adj_norm))

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = self.project_nodes(history)
        first = self._fault_features(nodes)
        graph_logits = self.fault_head(first.index_select(1, self.joint_nodes)).squeeze(-1)
        fault_logits = graph_logits.index_select(1, self.inverse_joint_permutation)

        # Probabilities are scalars attached to graph nodes. Reflection permutes
        # their node positions; it never negates their values. Stop the PPO
        # action gradient here so the supervised fault head retains its meaning.
        probability = torch.sigmoid(graph_logits).detach()
        base_zero = probability.new_zeros((probability.shape[0], 1))
        node_probability = torch.cat(
            (base_zero, probability[:, :6], base_zero, probability[:, 6:]), dim=1
        ).unsqueeze(-1)
        conditioned = torch.cat((self.inject_projection(first), node_probability), dim=-1)

        second = F.elu(self.gcn2(conditioned, self.adj_norm))
        third = F.elu(self.gcn3(second, self.adj_norm)) if self.gcn3 is not None else second
        fourth = F.elu(self.gcn4(third, self.adj_norm))
        return fourth, fault_logits


class StagedFaultGraphActor(EquivGCNActor):
    """Predict joint faults and actions with one four-layer graph encoder."""

    def __init__(
        self,
        obs: TensorDict,
        output_dim: int = 12,
        activation: str = "elu",
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        actor_head_type: str = "joint",
        **kwargs: object,
    ) -> None:
        if output_dim != 12:
            raise ValueError("StagedFaultGraphActor requires 12 joint actions.")
        if kwargs.get("obs_normalization", False):
            raise ValueError("Per-coordinate observation normalization breaks reflection symmetry.")
        if actor_head_type not in ("joint", "pooled_sym", "pooled_direct", "side_pooled_sym", "flattened_sym", "independent_joint_sym"):
            raise ValueError(f"Unknown staged actor head: {actor_head_type!r}.")
        for name in (
            "gcn_hidden_dim", "gcn_out_dim", "num_gcn_layers", "fault_node_injection",
            "actor_latent_input", "use_film", "graph_reflection_equivariant",
            "fault_encoder_type", "graph_encoder_type", "healthy_encoder_type",
        ):
            kwargs.pop(name, None)
        super().__init__(
            obs,
            output_dim=output_dim,
            activation=activation,
            actor_hidden_dims=actor_hidden_dims,
            gcn_hidden_dim=32,
            gcn_out_dim=32,
            num_gcn_layers=2,
            fault_node_injection=False,
            actor_latent_input="gcn",
            use_film=False,
            graph_reflection_equivariant=True,
            fault_encoder_type="tcn",
            graph_encoder_type="equivariant_14",
            healthy_encoder_type="graph",
            **kwargs,
        )
        self.gcn_encoder = StagedFaultGraphEncoder()
        del self.fault_residual_encoder
        self.actor_head_type = actor_head_type
        if actor_head_type == "independent_joint_sym":
            self.actor_mlp = IndependentJointHeads(activation)
        else:
            head_input_dim = (
                32 if actor_head_type == "joint"
                else self.obs_dim + (64 if actor_head_type == "side_pooled_sym" else 56 if actor_head_type == "flattened_sym" else 32)
            )
            head_output_dim = 1 if actor_head_type == "joint" else 12
            self.actor_mlp = MLP(head_input_dim, head_output_dim, actor_hidden_dims, activation)
        if self.distribution is not None:
            if self.distribution.input_dim != 12:
                raise ValueError("The action distribution must accept 12 means.")
            self.distribution.init_mlp_weights(self.actor_mlp)

        self.register_buffer("joint_nodes", torch.tensor(StagedFaultGraphEncoder._JOINT_NODES))
        self.register_buffer("mirror_graph_nodes", torch.tensor(list(range(7, 14)) + list(range(7))), persistent=False)
        self.register_buffer(
            "inverse_joint_permutation", self.gcn_encoder.inverse_joint_permutation.clone()
        )
        physical_sign = torch.ones(12)
        physical_sign[[6, 9]] = -1.0
        self.register_buffer("physical_action_sign", physical_sign)
        self.register_buffer(
            "mirror_joint_ids", torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]),
            persistent=False,
        )
        self.register_buffer(
            "mirror_joint_sign", torch.tensor([-1.0] * 4 + [1.0] * 8),
            persistent=False,
        )
        self.register_buffer(
            "mirror_base_sign", torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]),
            persistent=False,
        )

    def _mirror_policy(self, policy: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                policy[:, :12].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                policy[:, 12:24].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                policy[:, 24:36].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                policy[:, 36:45] * self.mirror_base_sign,
            ),
            dim=-1,
        )

    def _physical_actions(self, graph: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
        if self.actor_head_type == "pooled_direct":
            return self.actor_mlp(torch.cat((policy, graph.mean(dim=1)), dim=-1))
        if self.actor_head_type == "independent_joint_sym":
            physical_graph = graph.index_select(1, self.joint_nodes).index_select(
                1, self.inverse_joint_permutation
            )
            direct = self.actor_mlp(physical_graph) * self.physical_action_sign
            reflected = self.actor_mlp(
                physical_graph.index_select(1, self.mirror_joint_ids)
            ) * self.physical_action_sign
            reflected_back = reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            return 0.5 * (direct + reflected_back)
        if self.actor_head_type == "pooled_sym":
            pooled = graph.mean(dim=1)
            direct = self.actor_mlp(torch.cat((policy, pooled), dim=-1))
            reflected = self.actor_mlp(torch.cat((self._mirror_policy(policy), pooled), dim=-1))
            reflected_back = reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            return 0.5 * (direct + reflected_back)
        if self.actor_head_type == "side_pooled_sym":
            left = graph[:, :7].mean(dim=1)
            right = graph[:, 7:].mean(dim=1)
            direct = self.actor_mlp(torch.cat((policy, left, right), dim=-1))
            reflected = self.actor_mlp(
                torch.cat((self._mirror_policy(policy), right, left), dim=-1)
            )
            reflected_back = reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            return 0.5 * (direct + reflected_back)
        if self.actor_head_type == "flattened_sym":
            direct = self.actor_mlp(torch.cat((policy, graph.flatten(1)), dim=-1))
            reflected_graph = graph.index_select(1, self.mirror_graph_nodes).flatten(1)
            reflected = self.actor_mlp(torch.cat((self._mirror_policy(policy), reflected_graph), dim=-1))
            reflected_back = reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            return 0.5 * (direct + reflected_back)
        canonical = self.actor_mlp(graph.index_select(1, self.joint_nodes)).squeeze(-1)
        return (canonical * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> tuple[torch.Tensor, tuple[int, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]]:
        history = self.obs_hist_normalizer(obs["history"])
        graph, fault_logits = self.gcn_encoder(history)
        mean = self._physical_actions(graph, self.obs_normalizer(obs["policy"]))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mean)
                action = self.distribution.sample()
            else:
                action = self.distribution.deterministic_output(mean)
        else:
            action = mean
        zero_film = mean.new_zeros((mean.shape[0], 32))
        return action, (self.setup, fault_logits, (zero_film, zero_film))

    def as_jit(self) -> nn.Module:
        return _TorchStagedFaultGraphActor(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return _OnnxStagedFaultGraphActor(self, verbose)


class StagedFaultGraphPooledActor(StagedFaultGraphActor):
    """Pooled 12-action head with explicit reflection symmetrization."""

    def __init__(self, obs: TensorDict, output_dim: int = 12, **kwargs: object) -> None:
        kwargs.pop("actor_head_type", None)
        super().__init__(obs, output_dim=output_dim, actor_head_type="pooled_sym", **kwargs)


class StagedFaultGraphSidePooledActor(StagedFaultGraphActor):
    """Pool seven nodes per side and swap the two contexts in the reflected branch."""

    def __init__(self, obs: TensorDict, output_dim: int = 12, **kwargs: object) -> None:
        kwargs.pop("actor_head_type", None)
        super().__init__(obs, output_dim=output_dim, actor_head_type="side_pooled_sym", **kwargs)


class _TorchStagedFaultGraphActor(nn.Module):
    def __init__(self, model: StagedFaultGraphActor) -> None:
        super().__init__()
        self.obs_hist_normalizer = copy.deepcopy(model.obs_hist_normalizer)
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.gcn_encoder = copy.deepcopy(model.gcn_encoder)
        self.actor_mlp = copy.deepcopy(model.actor_mlp)
        self.actor_head_type = model.actor_head_type
        self.register_buffer("joint_nodes", model.joint_nodes.clone())
        self.register_buffer("inverse_joint_permutation", model.inverse_joint_permutation.clone())
        self.register_buffer("physical_action_sign", model.physical_action_sign.clone())
        self.register_buffer("mirror_joint_ids", model.mirror_joint_ids.clone())
        self.register_buffer("mirror_joint_sign", model.mirror_joint_sign.clone())
        self.register_buffer("mirror_base_sign", model.mirror_base_sign.clone())
        self.register_buffer("mirror_graph_nodes", model.mirror_graph_nodes.clone())
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module()
            if model.distribution is not None else nn.Identity()
        )
        self.obs_dim = model.obs_dim
        self.obs_hist_length = model.obs_hist_length
        with torch.no_grad():
            device = model.joint_nodes.device
            self.forward(
                torch.zeros(1, self.obs_dim, device=device),
                torch.zeros(1, self.obs_hist_length, self.obs_dim, device=device),
            )

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        graph, _ = self.gcn_encoder(self.obs_hist_normalizer(obs_history))
        if self.actor_head_type == "pooled_direct":
            mean = self.actor_mlp(torch.cat((self.obs_normalizer(obs), graph.mean(dim=1)), dim=-1))
        elif self.actor_head_type == "independent_joint_sym":
            physical_graph = graph.index_select(1, self.joint_nodes).index_select(
                1, self.inverse_joint_permutation
            )
            direct = self.actor_mlp(physical_graph) * self.physical_action_sign
            reflected = self.actor_mlp(
                physical_graph.index_select(1, self.mirror_joint_ids)
            ) * self.physical_action_sign
            mean = 0.5 * (
                direct + reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            )
        elif self.actor_head_type in ("pooled_sym", "side_pooled_sym", "flattened_sym"):
            policy = self.obs_normalizer(obs)
            if self.actor_head_type == "flattened_sym":
                direct_context = graph.flatten(1)
                reflected_context = graph.index_select(1, self.mirror_graph_nodes).flatten(1)
            elif self.actor_head_type == "side_pooled_sym":
                left = graph[:, :7].mean(dim=1)
                right = graph[:, 7:].mean(dim=1)
                direct_context = torch.cat((left, right), dim=-1)
                reflected_context = torch.cat((right, left), dim=-1)
            else:
                pooled = graph.mean(dim=1)
                direct_context = pooled
                reflected_context = pooled
            mirrored_policy = torch.cat(
                (
                    policy[:, :12].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                    policy[:, 12:24].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                    policy[:, 24:36].index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign,
                    policy[:, 36:45] * self.mirror_base_sign,
                ),
                dim=-1,
            )
            direct = self.actor_mlp(torch.cat((policy, direct_context), dim=-1))
            reflected = self.actor_mlp(torch.cat((mirrored_policy, reflected_context), dim=-1))
            mean = 0.5 * (
                direct + reflected.index_select(1, self.mirror_joint_ids) * self.mirror_joint_sign
            )
        else:
            canonical = self.actor_mlp(graph.index_select(1, self.joint_nodes)).squeeze(-1)
            mean = (canonical * self.physical_action_sign).index_select(
                1, self.inverse_joint_permutation
            )
        return self.deterministic_output(mean)

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxStagedFaultGraphActor(_TorchStagedFaultGraphActor):
    def __init__(self, model: StagedFaultGraphActor, verbose: bool = False) -> None:
        super().__init__(model)
        self.verbose = verbose

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.joint_nodes.device
        return (
            torch.zeros(1, self.obs_dim, device=device),
            torch.zeros(1, self.obs_hist_length, self.obs_dim, device=device),
        )

    @property
    def input_names(self) -> list[str]:
        return ["obs", "obs_history"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


# Mirrored action distributions shared by EGAL and historical checkpoint configs.

class MirroredGaussianDistribution(GaussianDistribution):
    """State-independent Gaussian with tied left/right joint variances."""

    def __init__(self, output_dim: int, init_std: float = 1.0, std_type: str = "log") -> None:
        if output_dim != 12:
            raise ValueError("MirroredGaussianDistribution requires 12 actions.")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        if std_type == "log":
            self.log_std_param = nn.Parameter(self.log_std_param.detach()[::2].clone())
        else:
            self.std_param = nn.Parameter(self.std_param.detach()[::2].clone())

    def update(self, mlp_output: torch.Tensor) -> None:
        from torch.distributions import Normal

        if self.std_type == "log":
            pair_std = self.log_std_param.exp()
        else:
            pair_std = self.std_param
        std = pair_std.repeat_interleave(2).expand_as(mlp_output)
        self._distribution = Normal(mlp_output, std)


class BoundedMirroredGaussianDistribution(MirroredGaussianDistribution):
    """Mirrored Gaussian with smoothly bounded exploration variance."""

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_type: str = "log",
        min_std: float = 0.05,
        max_std: float = 1.5,
    ) -> None:
        if std_type != "log" or not 0.0 < min_std < init_std < max_std:
            raise ValueError("Expected log std and 0 < min_std < init_std < max_std.")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        del self.log_std_param
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        fraction = (init_std - min_std) / (max_std - min_std)
        initial_raw = torch.logit(torch.tensor(fraction))
        self.raw_std_param = nn.Parameter(initial_raw.repeat(6))

    def update(self, mlp_output: torch.Tensor) -> None:
        from torch.distributions import Normal

        pair_std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(self.raw_std_param)
        std = pair_std.repeat_interleave(2).expand_as(mlp_output)
        self._distribution = Normal(mlp_output, std)
