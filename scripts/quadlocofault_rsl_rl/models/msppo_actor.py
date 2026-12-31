"""Go2 MS-PPO-style graph actor and invariant graph value function.

The papers specify the symmetry construction, but not all layer widths. These
widths are local choices and should not be interpreted as the authors' code.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from models.equiv_gcn_actor import EquivGCNActor, EquivGCNTemporalEncoder
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_callable


class MSPPOActor(EquivGCNActor):
    """Signed-reflection-equivariant mean with one shared joint readout."""

    def __init__(self, obs: TensorDict, output_dim: int = 12,
                 activation: str = "elu", gcn_hidden_dim: int = 48,
                 num_gcn_layers: int = 3, distribution_cfg: dict | None = None,
                 obs_normalization: bool = False, **_: object) -> None:
        nn.Module.__init__(self)
        if output_dim != 12 or obs["history"].shape[-1] != 45:
            raise ValueError("MSPPOActor expects 12 actions and 45 history features.")
        if obs_normalization:
            raise ValueError("Independent coordinate normalization breaks reflection equivariance.")
        self.setup = 1
        self.obs_normalizer = nn.Identity()
        self.obs_hist_normalizer = nn.Identity()
        self.gcn_encoder = EquivGCNTemporalEncoder(
            node_dim=3, node_base_dim=9, gcn_hidden_dim=gcn_hidden_dim,
            gcn_out_dim=gcn_hidden_dim, canonicalize_reflection=True,
            num_gcn_layers=num_gcn_layers,
        )
        # Hip, thigh and calf have distinct node types. Each type's readout is
        # shared across all four legs; reflection-related joints share weights.
        self.actor_mlp = nn.ModuleList(
            MLP(gcn_hidden_dim, 1, (128, 64), activation) for _ in range(3)
        )
        cfg = dict(distribution_cfg or {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"})
        dist_class = resolve_callable(cfg.pop("class_name"))
        self.distribution = dist_class(output_dim, **cfg)
        for head in self.actor_mlp:
            self.distribution.init_mlp_weights(head)
        self.register_buffer("joint_nodes", torch.tensor([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]))
        self.register_buffer("inverse_joint_permutation", torch.argsort(self.gcn_encoder.joint_permutation))
        sign = torch.ones(12)
        sign[[6, 9]] = -1.0
        self.register_buffer("physical_action_sign", sign)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None,
                stochastic_output: bool = False):
        graph = self.gcn_encoder(obs["history"])
        nodes = graph.index_select(1, self.joint_nodes).reshape(-1, 4, 3, graph.shape[-1])
        canonical = torch.cat([head(nodes[:, :, index]).squeeze(-1).unsqueeze(-1)
                               for index, head in enumerate(self.actor_mlp)], dim=-1).flatten(1)
        mean = (canonical * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)
        if stochastic_output:
            self.distribution.update(mean)
            action = self.distribution.sample()
        else:
            action = self.distribution.deterministic_output(mean)
        return action, (self.setup, None, None)

    def as_jit(self):
        return _MSPPODeployment(self)

    def as_onnx(self, verbose: bool = False):
        return _MSPPODeployment(self)


class _MSPPODeployment(nn.Module):
    def __init__(self, model: MSPPOActor):
        super().__init__()
        self.gcn_encoder = copy.deepcopy(model.gcn_encoder)
        self.actor_mlp = copy.deepcopy(model.actor_mlp)
        self.register_buffer("joint_nodes", model.joint_nodes.clone())
        self.register_buffer("inverse_joint_permutation", model.inverse_joint_permutation.clone())
        self.register_buffer("physical_action_sign", model.physical_action_sign.clone())

    def forward(self, policy: torch.Tensor, history: torch.Tensor):
        graph = self.gcn_encoder(history)
        nodes = graph.index_select(1, self.joint_nodes).reshape(-1, 4, 3, graph.shape[-1])
        canonical = torch.cat([head(nodes[:, :, index]).squeeze(-1).unsqueeze(-1)
                               for index, head in enumerate(self.actor_mlp)], dim=-1).flatten(1)
        return (canonical * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)


class MSPPOInvariantCritic(MLPModel):
    """Graph value function with reflection-invariant orbit statistics.

    The first 45 critic coordinates use the documented policy ordering. The
    final 24 coordinates are joint motor strengths and fault labels. Remaining
    privileged coordinates are summarized symmetrically because the terrain
    scan reflection index is unspecified in this environment.
    """

    def __init__(self, obs: TensorDict, obs_groups: dict, obs_set: str,
                 output_dim: int = 1, hidden_dims=(352, 176), activation="elu",
                 obs_normalization: bool = False, distribution_cfg=None,
                 gcn_hidden_dim: int = 48, num_gcn_layers: int = 3, **_: object):
        nn.Module.__init__(self)
        if output_dim != 1 or obs_normalization or distribution_cfg is not None:
            raise ValueError("MSPPOInvariantCritic requires one deterministic, unnormalized value.")
        self.obs_groups = obs_groups[obs_set]
        self.obs_normalization = False
        self.is_recurrent = False
        self.graph = EquivGCNTemporalEncoder(
            node_dim=3, node_base_dim=9, gcn_hidden_dim=gcn_hidden_dim,
            gcn_out_dim=gcn_hidden_dim, canonicalize_reflection=True,
            num_gcn_layers=num_gcn_layers,
        )
        # Seven paired graph-node orbits. Sum, absolute difference and square
        # difference are invariant to swapping members of each orbit.
        self.mlp = MLP(7 * 3 * gcn_hidden_dim + 36 + 2, 1, hidden_dims, activation)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None,
                stochastic_output: bool = False):
        critic = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        graph = self.graph(critic[:, None, :45])
        left, right = graph[:, :7], graph[:, 7:]
        delta = left - right
        orbit = torch.cat((left + right, delta.abs(), delta.square()), dim=-1).flatten(1)
        joints = critic[:, -24:].reshape(critic.shape[0], 2, 12)
        # Physical order is [FL, FR, RL, RR] within each joint type.
        pair_delta = joints[:, :, ::2] - joints[:, :, 1::2]
        joint_orbits = torch.cat((
            joints[:, :, ::2] + joints[:, :, 1::2],
            pair_delta.abs(), pair_delta.square(),
        ), dim=-1).flatten(1)
        privileged = critic[:, 45:-24]
        if privileged.shape[-1]:
            summary = torch.stack((privileged.mean(-1), privileged.square().mean(-1)), dim=-1)
        else:
            summary = critic.new_zeros((critic.shape[0], 2))
        return self.mlp(torch.cat((orbit, joint_orbits, summary), dim=-1))


# ---------------------------------------------------------------------------
# Corrected MS-PPO (v2)
# ---------------------------------------------------------------------------
#
# MSPPOActor above shares one encoder over all twelve joints, one weight matrix
# over all nodes and its hip/thigh/calf heads across front and rear legs. The
# 14-node graph is front/rear symmetric, so that actor is exactly equivariant to
# swapping front and rear legs, a constraint the MS-PPO paper rejects for MI-PPO.
# The v2 classes share parameters only within sagittal-reflection orbits and
# give the critic the privileged signals through the same orbit construction.

# Graph node order (as in EquivGCNTemporalEncoder):
#   0 left base, 1-3 FL hip/thigh/calf, 4-6 RL hip/thigh/calf,
#   7 right base, 8-10 FR hip/thigh/calf, 11-13 RR hip/thigh/calf.
# Orbit types: 0 base, 1-3 front hip/thigh/calf, 4-6 rear hip/thigh/calf.
_MS_NUM_ORBITS = 7
_MS_JOINT_ORBITS = (1, 2, 3, 4, 5, 6)
# Isaac order [FL, FR, RL, RR] per joint type -> graph joint order
# [FL h/t/c, RL h/t/c, FR h/t/c, RR h/t/c].
_MS_JOINT_PERMUTATION = (0, 4, 8, 2, 6, 10, 1, 5, 9, 3, 7, 11)
# Right hips (graph joint indices 6, 9) are mirrored by a sign flip; the Go2
# thigh and calf axes already share one convention on both sides.
_MS_RIGHT_HIPS = (6, 9)
_MS_EDGES = (
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7),
    (7, 8), (8, 9), (9, 10), (7, 11), (11, 12), (12, 13),
)
# Sagittal reflection signs of base quantities.
_MS_POLICY_BASE_SIGN = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0)  # ang vel, gravity, command
_MS_PRIV_BASE_SIGN = (1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0)  # lin vel, mass, COM xyz, friction
# Height scanner: GridPattern size (1.6, 1.0), resolution 0.1, ordering "xy",
# yaw-aligned. Points are stored as [y (11), x (17)] row-major.
_MS_SCAN_SHAPE = (11, 17)


class MSSumGraphLayer(nn.Module):
    """Sum-aggregation message passing with weights shared across all nodes."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neighbors = torch.einsum("ij,bjd->bid", adjacency, nodes)
        return torch.nn.functional.elu(self.self_linear(nodes) + self.neighbor_linear(neighbors))


class MSOrbitGraph(nn.Module):
    """Orbit-typed node encoders followed by shared sum-aggregation layers.

    Left and right members of an orbit share their encoder; different orbits,
    including front and rear legs, do not. Node features must already be in
    reflection-canonical coordinates, so mirroring the robot swaps nodes i and
    i + 7 and the network output follows the same swap.
    """

    def __init__(self, joint_input_dim: int, base_input_dim: int, hidden_dim: int,
                 num_layers: int, joint_encoder_dims, base_encoder_dims, activation: str) -> None:
        super().__init__()
        self.base_encoder = MLP(base_input_dim, hidden_dim, base_encoder_dims, activation)
        self.joint_encoders = nn.ModuleList(
            MLP(joint_input_dim, hidden_dim, joint_encoder_dims, activation) for _ in _MS_JOINT_ORBITS
        )
        self.layers = nn.ModuleList(MSSumGraphLayer(hidden_dim, hidden_dim) for _ in range(num_layers))
        adjacency = torch.zeros(14, 14)
        for source, target in _MS_EDGES:
            adjacency[source, target] = adjacency[target, source] = 1.0
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.register_buffer("orbit_joints", _ms_orbit_joint_pairs(), persistent=False)
        # Encoder outputs are concatenated orbit by orbit as (left, right) pairs;
        # node_order places [left base, right base, pairs...] into graph order.
        slot = {}
        for orbit_index, (left, right) in enumerate(_ms_orbit_joint_pairs().tolist()):
            slot[left], slot[right] = 2 + 2 * orbit_index, 3 + 2 * orbit_index
        graph_joint_of_node = (None, 0, 1, 2, 3, 4, 5, None, 6, 7, 8, 9, 10, 11)
        node_order = [0 if node == 0 else 1 if node == 7 else slot[graph_joint_of_node[node]] for node in range(14)]
        self.register_buffer("node_order", torch.tensor(node_order), persistent=False)

    def forward(self, bases: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
        """``bases``: [B, 2, Fb] (left, right); ``joints``: [B, 12, Fj] in graph joint order."""
        encoded = [torch.nn.functional.elu(self.base_encoder(bases))]
        for orbit_index, encoder in enumerate(self.joint_encoders):
            encoded.append(torch.nn.functional.elu(encoder(joints.index_select(1, self.orbit_joints[orbit_index]))))
        nodes = torch.cat(encoded, dim=1).index_select(1, self.node_order)
        for layer in self.layers:
            nodes = layer(nodes, self.adjacency)
        return nodes


def _ms_orbit_joint_pairs() -> torch.Tensor:
    """Graph joint indices (left, right) of the six joint orbits.

    Graph joint order is [FL h/t/c, RL h/t/c, FR h/t/c, RR h/t/c]; orbits are
    front hip/thigh/calf then rear hip/thigh/calf.
    """
    return torch.tensor([[part, 6 + part] for part in range(6)])


class MSPPOV2Policy(nn.Module):
    """Deterministic MS-PPO action mean from a [B, T, 45] history (scriptable)."""

    def __init__(self, history_length: int, hidden_dim: int, num_layers: int, activation: str) -> None:
        super().__init__()
        self.history_length = history_length
        self.graph = MSOrbitGraph(
            joint_input_dim=3 * history_length, base_input_dim=9 * history_length,
            hidden_dim=hidden_dim, num_layers=num_layers,
            joint_encoder_dims=(128, 64), base_encoder_dims=(128, 64), activation=activation,
        )
        # One decoder per joint orbit, shared by its left and right members.
        self.decoders = nn.ModuleList(MLP(hidden_dim, 1, (128, 64), activation) for _ in _MS_JOINT_ORBITS)
        permutation = torch.tensor(_MS_JOINT_PERMUTATION)
        self.register_buffer("joint_permutation", permutation, persistent=False)
        self.register_buffer("inverse_joint_permutation", torch.argsort(permutation), persistent=False)
        hip_sign = torch.ones(12)
        hip_sign[list(_MS_RIGHT_HIPS)] = -1.0
        self.register_buffer("right_hip_sign", hip_sign, persistent=False)
        self.register_buffer("base_sign", torch.tensor(_MS_POLICY_BASE_SIGN), persistent=False)
        # Graph node of each orbit's (left, right) joints, and the inverse of the
        # orbit-major decoder output order back to graph joint order.
        pairs = _ms_orbit_joint_pairs()
        node_of_joint = torch.tensor([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13])
        self.register_buffer("orbit_nodes", node_of_joint[pairs], persistent=False)
        self.register_buffer("orbit_to_joint", torch.argsort(pairs.flatten()), persistent=False)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        batch = history.shape[0]
        joints = history[:, :, :36].reshape(batch, self.history_length, 3, 12)
        joints = joints.index_select(3, self.joint_permutation) * self.right_hip_sign
        joints = joints.permute(0, 3, 1, 2).reshape(batch, 12, self.history_length * 3)
        base = history[:, :, 36:45]
        bases = torch.stack((base, base * self.base_sign), dim=1).reshape(batch, 2, self.history_length * 9)
        nodes = self.graph(bases, joints)
        outputs = []
        for orbit_index, decoder in enumerate(self.decoders):
            outputs.append(decoder(nodes.index_select(1, self.orbit_nodes[orbit_index])).squeeze(-1))
        canonical = torch.cat(outputs, dim=1).index_select(1, self.orbit_to_joint)
        return (canonical * self.right_hip_sign).index_select(1, self.inverse_joint_permutation)


class MSPPOV2Actor(EquivGCNActor):
    """MS-PPO actor: orbit-typed encoders/decoders, exact sagittal equivariance."""

    def __init__(self, obs: TensorDict, output_dim: int = 12, activation: str = "elu",
                 gcn_hidden_dim: int = 64, num_gcn_layers: int = 3,
                 distribution_cfg: dict | None = None, obs_normalization: bool = False,
                 **_: object) -> None:
        nn.Module.__init__(self)
        history = obs["history"]
        if output_dim != 12 or history.ndim != 3 or history.shape[-1] != 45:
            raise ValueError("MSPPOV2Actor expects 12 actions and [B, T, 45] history.")
        if obs_normalization:
            raise ValueError("Independent coordinate normalization breaks reflection equivariance.")
        self.setup = 1
        self.obs_normalizer = nn.Identity()
        self.obs_hist_normalizer = nn.Identity()
        self.obs_dim = 45
        self.obs_hist_length = history.shape[1]
        self.policy = MSPPOV2Policy(history.shape[1], gcn_hidden_dim, num_gcn_layers, activation)
        cfg = dict(distribution_cfg or {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"})
        dist_class = resolve_callable(cfg.pop("class_name"))
        self.distribution = dist_class(output_dim, **cfg)
        for head in self.policy.decoders:
            self.distribution.init_mlp_weights(head)

    def compute_mean(self, history: torch.Tensor) -> torch.Tensor:
        return self.policy(history)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output: bool = False):
        mean = self.policy(obs["history"])
        if stochastic_output:
            self.distribution.update(mean)
            action = self.distribution.sample()
        else:
            action = self.distribution.deterministic_output(mean)
        return action, (self.setup, None, None)

    def as_jit(self):
        return _MSPPOV2Deployment(self)

    def as_onnx(self, verbose: bool = False):
        return _MSPPOV2Deployment(self, verbose)


class _MSPPOV2Deployment(nn.Module):
    """Exported deterministic actor with the project's (obs, obs_history) interface."""

    def __init__(self, model: MSPPOV2Actor, verbose: bool = False) -> None:
        super().__init__()
        self.policy = copy.deepcopy(model.policy)
        self.deterministic_output = model.distribution.as_deterministic_output_module()
        self.obs_dim = model.obs_dim
        self.obs_hist_length = model.obs_hist_length
        self.verbose = verbose

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        return self.deterministic_output(self.policy(obs_history))

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.policy.right_hip_sign.device
        return (torch.zeros(1, self.obs_dim, device=device),
                torch.zeros(1, self.obs_hist_length, self.obs_dim, device=device))

    @property
    def input_names(self) -> list[str]:
        return ["obs", "obs_history"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class MSPPOV2Critic(MLPModel):
    """MS-PPO invariant critic with privileged signals in the orbit graph.

    Critic layout (264): joint pos/vel/action (36), ang vel, gravity, command
    (9), lin vel (3), height scan (187), mass + COM (4), friction (1), motor
    strengths (12), fault labels (12). Joint nodes receive canonical joint
    readings plus their motor strength and fault label. The two base nodes
    receive the base vector and its reflection, including the y-flipped scan.
    The readout uses Z_i + Z_m(i), |Z_i - Z_m(i)| and (Z_i - Z_m(i))^2 per orbit.
    """

    CRITIC_DIM = 264

    def __init__(self, obs: TensorDict, obs_groups: dict, obs_set: str, output_dim: int = 1,
                 hidden_dims=(192, 96), activation: str = "elu", obs_normalization: bool = False,
                 distribution_cfg=None, gcn_hidden_dim: int = 48, num_gcn_layers: int = 3, **_: object) -> None:
        nn.Module.__init__(self)
        if output_dim != 1 or obs_normalization or distribution_cfg is not None:
            raise ValueError("MSPPOV2Critic requires one deterministic, unnormalized value.")
        self.obs_groups = obs_groups[obs_set]
        critic_dim = sum(obs[group].shape[-1] for group in self.obs_groups)
        if critic_dim != self.CRITIC_DIM:
            raise ValueError(f"MSPPOV2Critic expects the {self.CRITIC_DIM}-D V12 critic layout, got {critic_dim}.")
        self.obs_normalization = False
        self.is_recurrent = False
        self.graph = MSOrbitGraph(
            joint_input_dim=5, base_input_dim=9 + 8 + 187, hidden_dim=gcn_hidden_dim,
            num_layers=num_gcn_layers, joint_encoder_dims=(64,), base_encoder_dims=(128,),
            activation=activation,
        )
        self.mlp = MLP(_MS_NUM_ORBITS * 3 * gcn_hidden_dim, 1, hidden_dims, activation)
        permutation = torch.tensor(_MS_JOINT_PERMUTATION)
        self.register_buffer("joint_permutation", permutation, persistent=False)
        hip_sign = torch.ones(12)
        hip_sign[list(_MS_RIGHT_HIPS)] = -1.0
        self.register_buffer("right_hip_sign", hip_sign, persistent=False)
        self.register_buffer(
            "base_sign", torch.tensor(_MS_POLICY_BASE_SIGN + _MS_PRIV_BASE_SIGN), persistent=False
        )

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output: bool = False):
        critic = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        batch = critic.shape[0]
        signed = critic[:, :36].reshape(batch, 3, 12).index_select(2, self.joint_permutation) * self.right_hip_sign
        unsigned = critic[:, 240:264].reshape(batch, 2, 12).index_select(2, self.joint_permutation)
        joints = torch.cat((signed, unsigned), dim=1).transpose(1, 2)  # [B, 12, 5]
        lin_vel = critic[:, 45:48]
        scan = critic[:, 48:235]
        mass_com_friction = critic[:, 235:240]
        base = torch.cat((critic[:, 36:45], lin_vel, mass_com_friction), dim=-1)
        mirrored_scan = scan.reshape(batch, *_MS_SCAN_SHAPE).flip(1).reshape(batch, -1)
        bases = torch.stack(
            (torch.cat((base, scan), dim=-1), torch.cat((base * self.base_sign, mirrored_scan), dim=-1)), dim=1
        )
        nodes = self.graph(bases, joints)
        left, right = nodes[:, :7], nodes[:, 7:]
        delta = left - right
        readout = torch.cat((left + right, delta.abs(), delta.square()), dim=-1).flatten(1)
        return self.mlp(readout)


class MSSharedEncoderGraph(MSOrbitGraph):
    """MS-PPO graph with one joint encoder shared by all 12 joints (EGAL-style sharing).

    With a single joint encoder and node-shared graph layers, front and rear
    joint nodes are only distinguished by their input values, as in EGAL.
    """

    def __init__(self, joint_input_dim: int, base_input_dim: int, hidden_dim: int,
                 num_layers: int, joint_encoder_dims, base_encoder_dims, activation: str) -> None:
        super().__init__(joint_input_dim, base_input_dim, hidden_dim, num_layers,
                         joint_encoder_dims, base_encoder_dims, activation)
        del self.joint_encoders
        self.joint_encoder = MLP(joint_input_dim, hidden_dim, joint_encoder_dims, activation)
        # Concatenation order [left base, right base, joints 0..11] -> graph node order.
        self.register_buffer(
            "shared_node_order",
            torch.tensor([0, 2, 3, 4, 5, 6, 7, 1, 8, 9, 10, 11, 12, 13]),
            persistent=False,
        )

    def forward(self, bases: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
        encoded_bases = torch.nn.functional.elu(self.base_encoder(bases))
        encoded_joints = torch.nn.functional.elu(self.joint_encoder(joints))
        nodes = torch.cat((encoded_bases, encoded_joints), dim=1).index_select(1, self.shared_node_order)
        for layer in self.layers:
            nodes = layer(nodes, self.adjacency)
        return nodes


class MSPPOV4Actor(MSPPOV2Actor):
    """MS-PPO v2 actor whose joint encoder is shared across all 12 joints, as in EGAL."""

    def __init__(self, obs: TensorDict, output_dim: int = 12, activation: str = "elu",
                 gcn_hidden_dim: int = 64, num_gcn_layers: int = 3, **kwargs: object) -> None:
        super().__init__(obs, output_dim=output_dim, activation=activation,
                         gcn_hidden_dim=gcn_hidden_dim, num_gcn_layers=num_gcn_layers, **kwargs)
        history_length = self.obs_hist_length
        self.policy.graph = MSSharedEncoderGraph(
            joint_input_dim=3 * history_length, base_input_dim=9 * history_length,
            hidden_dim=gcn_hidden_dim, num_layers=num_gcn_layers,
            joint_encoder_dims=(128, 64), base_encoder_dims=(128, 64), activation=activation,
        )


class MSPPOV5Policy(MSPPOV2Policy):
    """MS-PPO v2 graph with an EGAL-style supervised fault stage (scriptable).

    Orbit encoders -> 2 sum layers -> per-orbit fault heads -> detached fault
    probability appended to each joint node (bases get 0) -> 2 sum layers ->
    per-orbit decoders. Probabilities are invariant node scalars, so the
    network stays exactly sagittally equivariant.
    """

    def __init__(self, history_length: int, hidden_dim: int, pre_fault_layers: int,
                 post_fault_layers: int, activation: str) -> None:
        super().__init__(history_length, hidden_dim, pre_fault_layers, activation)
        # One fault head per joint orbit, shared by its left and right members.
        self.fault_heads = nn.ModuleList(MLP(hidden_dim, 1, (64, 64), activation) for _ in _MS_JOINT_ORBITS)
        self.post_layers = nn.ModuleList(
            MSSumGraphLayer(hidden_dim + 1 if index == 0 else hidden_dim, hidden_dim)
            for index in range(post_fault_layers)
        )

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = history.shape[0]
        joints = history[:, :, :36].reshape(batch, self.history_length, 3, 12)
        joints = joints.index_select(3, self.joint_permutation) * self.right_hip_sign
        joints = joints.permute(0, 3, 1, 2).reshape(batch, 12, self.history_length * 3)
        base = history[:, :, 36:45]
        bases = torch.stack((base, base * self.base_sign), dim=1).reshape(batch, 2, self.history_length * 9)
        nodes = self.graph(bases, joints)

        # Fault logits in graph joint order; invariant, so never sign-flipped.
        fault_outputs = []
        for orbit_index, head in enumerate(self.fault_heads):
            fault_outputs.append(head(nodes.index_select(1, self.orbit_nodes[orbit_index])).squeeze(-1))
        graph_logits = torch.cat(fault_outputs, dim=1).index_select(1, self.orbit_to_joint)
        # Stop the PPO gradient so the supervised head keeps its meaning (as in EGAL).
        probability = torch.sigmoid(graph_logits).detach()
        zero = probability.new_zeros((batch, 1))
        node_probability = torch.cat((zero, probability[:, :6], zero, probability[:, 6:]), dim=1).unsqueeze(-1)
        nodes = torch.cat((nodes, node_probability), dim=-1)
        for layer in self.post_layers:
            nodes = layer(nodes, self.graph.adjacency)

        action_outputs = []
        for orbit_index, decoder in enumerate(self.decoders):
            action_outputs.append(decoder(nodes.index_select(1, self.orbit_nodes[orbit_index])).squeeze(-1))
        canonical = torch.cat(action_outputs, dim=1).index_select(1, self.orbit_to_joint)
        mean = (canonical * self.right_hip_sign).index_select(1, self.inverse_joint_permutation)
        return mean, graph_logits.index_select(1, self.inverse_joint_permutation)


class MSPPOV5Actor(MSPPOV2Actor):
    """MS-PPO v2 with a supervised fault module between two pairs of graph layers."""

    def __init__(self, obs: TensorDict, output_dim: int = 12, activation: str = "elu",
                 gcn_hidden_dim: int = 64, **kwargs: object) -> None:
        kwargs.pop("num_gcn_layers", None)
        super().__init__(obs, output_dim=output_dim, activation=activation, gcn_hidden_dim=gcn_hidden_dim, **kwargs)
        self.policy = MSPPOV5Policy(self.obs_hist_length, gcn_hidden_dim, 2, 2, activation)
        for head in self.policy.decoders:
            self.distribution.init_mlp_weights(head)
        self.supervise_fault = True

    def compute_mean(self, history: torch.Tensor) -> torch.Tensor:
        return self.policy(history)[0]

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output: bool = False):
        mean, fault_logits = self.policy(obs["history"])
        if stochastic_output:
            self.distribution.update(mean)
            action = self.distribution.sample()
        else:
            action = self.distribution.deterministic_output(mean)
        zero_film = mean.new_zeros((mean.shape[0], 32))
        return action, (self.setup, fault_logits, (zero_film, zero_film))

    def as_jit(self):
        return _MSPPOV5Deployment(self)

    def as_onnx(self, verbose: bool = False):
        return _MSPPOV5Deployment(self, verbose)


class _MSPPOV5Deployment(_MSPPOV2Deployment):
    """Exported deterministic v5 actor; returns actions only."""

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        return self.deterministic_output(self.policy(obs_history)[0])
