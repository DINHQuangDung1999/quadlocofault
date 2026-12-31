"""Controlled v11 EGAL actor variants."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.egal_actor import StagedFaultGraphActor, StagedFaultGraphEncoder, StagedFaultGraphPooledActor, StagedFaultGraphSidePooledActor
from modules import GCNLayer, TemporalConvBlock


class PairedFaultHead(nn.Module):
    """Classify each joint from its own and its mirrored joint's embedding."""

    def __init__(self) -> None:
        super().__init__()
        # Joint graph order: FL, RL, FR, RR, with hip/thigh/calf within each leg.
        self.register_buffer(
            "mirror_joint_indices",
            torch.tensor([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]),
            persistent=False,
        )
        self.linear = nn.Linear(64, 1)

    def forward(self, joint_embeddings: torch.Tensor) -> torch.Tensor:
        mirrored = joint_embeddings.index_select(1, self.mirror_joint_indices)
        return self.linear(torch.cat((joint_embeddings, mirrored), dim=-1))


class PairedFaultStagedGraphEncoder(StagedFaultGraphEncoder):
    def __init__(self) -> None:
        super().__init__()
        self.fault_head = PairedFaultHead()


class StagedFaultGraphPairedFaultActor(StagedFaultGraphPooledActor):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = PairedFaultStagedGraphEncoder()


class NoFaultStagedGraphEncoder(StagedFaultGraphEncoder):
    """Four graph layers without a fault head, probability channel, or loss."""

    def __init__(self) -> None:
        super().__init__()
        del self.fault_head
        del self.inject_projection

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = self.project_nodes(history)
        first = F.elu(self.gcn1(nodes, self.adj_norm))
        second = F.elu(self.gcn2(first, self.adj_norm))
        third = F.elu(self.gcn3(second, self.adj_norm))
        fourth = F.elu(self.gcn4(third, self.adj_norm))
        # Keep the existing actor/PPO auxiliary interface. The PPO fault loss
        # is disabled by supervise_fault=False in the actor below.
        return fourth, fourth.new_zeros((fourth.shape[0], 12))


class StagedFaultGraphNoFaultActor(StagedFaultGraphPooledActor):
    def __init__(self, *args, **kwargs) -> None:
        # The base constructor validates its original fault-latent choices.
        # Disable supervision only after replacing that entire graph module.
        kwargs["supervise_fault"] = True
        super().__init__(*args, **kwargs)
        self.gcn_encoder = NoFaultStagedGraphEncoder()
        self.supervise_fault = False


class NoFaultSixGCNEncoder(NoFaultStagedGraphEncoder):
    """Six policy GCN layers, without a fault head or probability injection."""

    def __init__(self) -> None:
        super().__init__()
        self.gcn5 = GCNLayer(32, 32)
        self.gcn6 = GCNLayer(32, 32)

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = self.project_nodes(history)
        first = F.elu(self.gcn1(nodes, self.adj_norm))
        second = F.elu(self.gcn2(first, self.adj_norm))
        third = F.elu(self.gcn3(second, self.adj_norm))
        fourth = F.elu(self.gcn4(third, self.adj_norm))
        fifth = F.elu(self.gcn5(fourth, self.adj_norm))
        sixth = F.elu(self.gcn6(fifth, self.adj_norm))
        return sixth, sixth.new_zeros((sixth.shape[0], 12))


class NoFaultSixGCNActor(StagedFaultGraphNoFaultActor):
    """V12 pooled actor with six GCNs and no fault supervision."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = NoFaultSixGCNEncoder()


class TCNStagedGraphEncoder(StagedFaultGraphEncoder):
    """Shared causal temporal convolution per canonicalized graph node."""

    def __init__(self) -> None:
        super().__init__()
        del self.mlp_joint
        del self.mlp_base
        self.tcn_joint = self._make_tcn(3)
        self.tcn_base = self._make_tcn(9)

    @staticmethod
    def _make_tcn(in_channels: int) -> nn.Sequential:
        return nn.Sequential(
            TemporalConvBlock(in_channels, 64, kernel_size=3, dilation=1),
            TemporalConvBlock(64, 64, kernel_size=3, dilation=2),
            TemporalConvBlock(64, 64, kernel_size=3, dilation=4),
            TemporalConvBlock(64, 32, kernel_size=3, dilation=8),
        )

    def _encode_temporal(self, joints: torch.Tensor, bases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, history, num_joints, _ = joints.shape
        joint_series = joints.permute(0, 2, 3, 1).reshape(batch * num_joints, 3, history)
        base_series = bases.permute(0, 2, 3, 1).reshape(batch * 2, 9, history)
        joint_code = self.tcn_joint(joint_series)[:, :, -1].reshape(batch, num_joints, 32)
        base_code = self.tcn_base(base_series)[:, :, -1].reshape(batch, 2, 32)
        return joint_code, base_code


class StagedFaultGraphTCNActor(StagedFaultGraphPooledActor):
    """Legacy per-node TCN variant used by the stopped November 6 run."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = TCNStagedGraphEncoder()


class EGALTinyTCNEncoder(StagedFaultGraphEncoder):
    """Shared 4-channel joint and 8-channel base temporal encoders."""

    def __init__(self) -> None:
        super().__init__()
        del self.mlp_joint
        del self.mlp_base
        self.joint_tcn = self._make_tcn(3, 4)
        self.base_tcn = self._make_tcn(9, 8)
        self.joint_projection = nn.Linear(4, 32)
        self.base_projection = nn.Linear(8, 32)

    @staticmethod
    def _make_tcn(in_channels: int, width: int) -> nn.Sequential:
        return nn.Sequential(
            TemporalConvBlock(in_channels, width, kernel_size=3, dilation=1),
            TemporalConvBlock(width, width, kernel_size=3, dilation=2),
            TemporalConvBlock(width, width, kernel_size=3, dilation=4),
            TemporalConvBlock(width, width, kernel_size=3, dilation=8),
        )

    def _encode_temporal(
        self, joints: torch.Tensor, bases: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, history, num_joints, _ = joints.shape
        joint_series = joints.permute(0, 2, 3, 1).reshape(batch * num_joints, 3, history)
        base_series = bases.permute(0, 2, 3, 1).reshape(batch * 2, 9, history)
        joint_code = self.joint_projection(self.joint_tcn(joint_series)[:, :, -1])
        base_code = self.base_projection(self.base_tcn(base_series)[:, :, -1])
        return joint_code.reshape(batch, num_joints, 32), base_code.reshape(batch, 2, 32)


class EGALTinyTCNActor(StagedFaultGraphPooledActor):
    """V11 EGAL with two small shared temporal encoders before GCN 1."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALTinyTCNEncoder()


class EGALFlattenedTCNEncoder(EGALTinyTCNEncoder):
    """Use all 30 TCN outputs in each node's 32D graph projection."""

    def __init__(self) -> None:
        super().__init__()
        self.joint_projection = nn.Linear(30 * 4, 32)
        self.base_projection = nn.Linear(30 * 8, 32)

    def _encode_temporal(
        self, joints: torch.Tensor, bases: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, history, num_joints, _ = joints.shape
        if history != 30:
            raise ValueError("EGALFlattenedTCNEncoder expects 30 history steps.")
        joint_series = joints.permute(0, 2, 3, 1).reshape(batch * num_joints, 3, history)
        base_series = bases.permute(0, 2, 3, 1).reshape(batch * 2, 9, history)
        joint_code = self.joint_tcn(joint_series).transpose(1, 2).reshape(batch * num_joints, 30 * 4)
        base_code = self.base_tcn(base_series).transpose(1, 2).reshape(batch * 2, 30 * 8)
        return (
            self.joint_projection(joint_code).reshape(batch, num_joints, 32),
            self.base_projection(base_code).reshape(batch, 2, 32),
        )


class EGALFlattenedTCNActor(StagedFaultGraphPooledActor):
    """V11 EGAL with flattened outputs from shared per-node TCNs."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALFlattenedTCNEncoder()


class EGALFlattenedTCNMLPFaultEncoder(EGALFlattenedTCNEncoder):
    """Keep the flattened TCN and one fault GCN; enlarge only its shared head."""

    def __init__(self) -> None:
        super().__init__()
        self.fault_head = nn.Sequential(
            nn.Linear(32, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, 1),
        )


class EGALFlattenedTCNMLPFaultActor(StagedFaultGraphPooledActor):
    """Flattened TCN EGAL with a 32-64-64-1 fault classifier."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALFlattenedTCNMLPFaultEncoder()


class EGALDeepFaultEncoder(StagedFaultGraphEncoder):
    """Three GCNs and a 32-64-64-1 head before fault injection."""

    def __init__(self) -> None:
        super().__init__()
        self.fault_gcn2 = GCNLayer(32, 32)
        self.fault_gcn3 = GCNLayer(32, 32)
        self.fault_head = nn.Sequential(
            nn.Linear(32, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

    def _fault_features(self, nodes: torch.Tensor) -> torch.Tensor:
        first = F.elu(self.gcn1(nodes, self.adj_norm))
        second = F.elu(self.fault_gcn2(first, self.adj_norm))
        return F.elu(self.fault_gcn3(second, self.adj_norm))


class EGALDeepFaultActor(StagedFaultGraphPooledActor):
    """V11 EGAL with a three-layer GCN fault detector and unchanged policy GCNs."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultEncoder()


class EGALJointFaultStrengthEncoder(EGALDeepFaultEncoder):
    """Predict fault presence and lost motor strength at each joint."""

    def __init__(self) -> None:
        super().__init__()
        self.strength_head = nn.Sequential(
            nn.Linear(32, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1)
        )
        # Two scalar channels: fault probability and probability-weighted deficit.
        self.inject_projection = nn.Linear(32, 30)

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first = self._fault_features(self.project_nodes(history))
        joint_features = first.index_select(1, self.joint_nodes)
        graph_fault_logits = self.fault_head(joint_features).squeeze(-1)
        graph_deficit_logits = self.strength_head(joint_features).squeeze(-1)
        fault_probability = torch.sigmoid(graph_fault_logits).detach()
        predicted_deficit = torch.sigmoid(graph_deficit_logits).detach()
        joint_condition = torch.stack((fault_probability, fault_probability * predicted_deficit), dim=-1)
        base_zero = joint_condition.new_zeros((joint_condition.shape[0], 1, 2))
        node_condition = torch.cat((base_zero, joint_condition[:, :6], base_zero, joint_condition[:, 6:]), dim=1)
        conditioned = torch.cat((self.inject_projection(first), node_condition), dim=-1)
        second = F.elu(self.gcn2(conditioned, self.adj_norm))
        third = F.elu(self.gcn3(second, self.adj_norm))
        fourth = F.elu(self.gcn4(third, self.adj_norm))
        physical_fault = graph_fault_logits.index_select(1, self.inverse_joint_permutation)
        physical_deficit = graph_deficit_logits.index_select(1, self.inverse_joint_permutation)
        return fourth, torch.cat((physical_fault, physical_deficit), dim=-1)


class EGALJointFaultStrengthActor(StagedFaultGraphSidePooledActor):
    """Side-pooled policy conditioned on predicted fault location and deficit."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALJointFaultStrengthEncoder()


class EGALDeepFaultFlatGCNEncoder(EGALDeepFaultEncoder):
    """Compress the post-fault graph to four channels per node."""

    def __init__(self) -> None:
        super().__init__()
        self.gcn2 = GCNLayer(32, 16)
        self.gcn3 = GCNLayer(16, 8)
        self.gcn4 = GCNLayer(8, 4)


class EGALDeepFaultFlatGCNActor(StagedFaultGraphActor):
    """Reflection-averaged actor with a flattened 14 by 4 graph readout."""

    def __init__(self, obs, output_dim: int = 12, **kwargs) -> None:
        kwargs.pop("actor_head_type", None)
        super().__init__(obs, output_dim=output_dim, actor_head_type="flattened_sym", **kwargs)
        self.gcn_encoder = EGALDeepFaultFlatGCNEncoder()


class EGALDeepFaultNoSymmetryEncoder(EGALDeepFaultEncoder):
    """Deep fault encoder using raw physical observations at every graph node."""

    def __init__(self) -> None:
        super().__init__()
        self.canonicalize_reflection = False


class EGALDeepFaultNoSymmetryActor(StagedFaultGraphActor):
    """Deep fault EGAL with direct pooled actions and no reflection masks."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs["actor_head_type"] = "pooled_direct"
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultNoSymmetryEncoder()


class EGALDeepFaultIndependentJointActor(StagedFaultGraphActor):
    """Three-GCN fault head plus 12 untied, reflection-averaged joint actors."""

    def __init__(self, obs, output_dim: int = 12, **kwargs) -> None:
        kwargs.pop("actor_head_type", None)
        super().__init__(obs, output_dim=output_dim, actor_head_type="independent_joint_sym", **kwargs)
        self.gcn_encoder = EGALDeepFaultEncoder()


class EGALDeepFaultSidePooledActor(StagedFaultGraphSidePooledActor):
    """Deep fault detector with separate left and right graph readouts."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultEncoder()


class EGALFaultLatent16Encoder(StagedFaultGraphEncoder):
    """Inject a supervised 16D fault latent instead of a scalar probability."""

    def __init__(self) -> None:
        super().__init__()
        self.inject_projection = nn.Linear(32, 16)
        self.fault_latent = nn.Sequential(nn.Linear(32, 64), nn.ELU(), nn.Linear(64, 16), nn.ELU())
        self.fault_head = nn.Linear(16, 1)

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first = self._fault_features(self.project_nodes(history))
        joint_latent = self.fault_latent(first.index_select(1, self.joint_nodes))
        graph_logits = self.fault_head(joint_latent).squeeze(-1)
        fault_logits = graph_logits.index_select(1, self.inverse_joint_permutation)

        # Keep the supervised fault branch separate from the policy gradient,
        # as in the scalar-probability baseline. Base nodes have no fault code.
        base_zero = joint_latent.new_zeros((joint_latent.shape[0], 1, 16))
        node_latent = torch.cat(
            (base_zero, joint_latent[:, :6], base_zero, joint_latent[:, 6:]), dim=1
        ).detach()
        conditioned = torch.cat((self.inject_projection(first), node_latent), dim=-1)
        second = F.elu(self.gcn2(conditioned, self.adj_norm))
        third = F.elu(self.gcn3(second, self.adj_norm))
        fourth = F.elu(self.gcn4(third, self.adj_norm))
        return fourth, fault_logits


class EGALFaultLatent16Actor(StagedFaultGraphPooledActor):
    """V12 EGAL with a 16+16 graph input after fault classification."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALFaultLatent16Encoder()


class EGALDeepFaultLatent16Encoder(EGALFaultLatent16Encoder):
    """Three GCNs before the supervised 16D fault code and policy injection."""

    def __init__(self) -> None:
        super().__init__()
        self.fault_gcn2 = GCNLayer(32, 32)
        self.fault_gcn3 = GCNLayer(32, 32)

    def _fault_features(self, nodes: torch.Tensor) -> torch.Tensor:
        first = F.elu(self.gcn1(nodes, self.adj_norm))
        second = F.elu(self.fault_gcn2(first, self.adj_norm))
        return F.elu(self.fault_gcn3(second, self.adj_norm))


class EGALDeepFaultLatent16Actor(StagedFaultGraphPooledActor):
    """V12 EGAL with three fault GCNs and a 16+16 latent policy input."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultLatent16Encoder()


class PreGraphTCNStagedGraphEncoder(StagedFaultGraphEncoder):
    """Shorten the global history to four steps before graph construction."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mirror_joint_ids", torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]))
        self.register_buffer("mirror_joint_sign", torch.tensor([-1.0] * 4 + [1.0] * 8))
        self.register_buffer("mirror_base_sign", torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]))
        self.history_tcn = nn.ModuleList(
            nn.Conv1d(45, 45, kernel_size=3, dilation=dilation, groups=45)
            for dilation in (1, 2, 4, 8)
        )

    def _mirror(self, history: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                history[..., start:start + 12].index_select(-1, self.mirror_joint_ids)
                * self.mirror_joint_sign
                for start in (0, 12, 24)
            ] + [history[..., 36:45] * self.mirror_base_sign],
            dim=-1,
        )

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def temporal_code(sequence: torch.Tensor) -> torch.Tensor:
            if sequence.shape[1] != 30:
                raise ValueError("Pre-graph TCN expects 30 history steps")
            # The two oldest zero-padded steps give 32 time positions. Four
            # causal blocks then retain 32, 16, 8, and 4 positions.
            code = F.pad(sequence.transpose(1, 2), (2, 0))
            for layer, dilation in zip(self.history_tcn, (1, 2, 4, 8)):
                code = F.elu(layer(F.pad(code, (2 * dilation, 0))))
                if dilation > 1:
                    code = F.avg_pool1d(code, kernel_size=2, stride=2)
            return code.transpose(1, 2)

        # A generic 45-channel TCN can mix reflected coordinates. Projecting
        # it onto the C2-equivariant function space keeps the graph input in
        # the same physical coordinate system as the original history.
        direct = temporal_code(history)
        mirrored_back = self._mirror(temporal_code(self._mirror(history)))
        encoded = 0.5 * (direct + mirrored_back)
        return super().forward(encoded)


class StagedFaultGraphPreGraphTCNActor(StagedFaultGraphPooledActor):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = PreGraphTCNStagedGraphEncoder()


class OrbitwiseMLP(nn.Module):
    """Per-node MLPs shared only within each sagittal joint orbit (MS-PPO weight sharing).

    Input and output use EGAL graph-joint order: indices 0-5 are the left legs
    (FL hip/thigh/calf, RL hip/thigh/calf) and 6-11 their right mirror images.
    Joint ``p`` and ``p + 6`` share weights; front and rear joints never do.
    """

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> None:
        super().__init__()
        dims = (input_dim, *hidden_dims)
        mlps = []
        for _ in range(6):
            layers: list[nn.Module] = []
            for in_dim, out_dim in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(in_dim, out_dim), nn.ELU()]
            layers.append(nn.Linear(dims[-1], output_dim))
            mlps.append(nn.Sequential(*layers))
        self.mlps = nn.ModuleList(mlps)
        self.register_buffer("orbit_pairs", torch.tensor([[p, p + 6] for p in range(6)]), persistent=False)
        # Concatenating [left_0..left_5, right_0..right_5] restores graph-joint order.
        self.register_buffer("restore_order", torch.tensor([2 * p for p in range(6)] + [2 * p + 1 for p in range(6)]), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for index, mlp in enumerate(self.mlps):
            outputs.append(mlp(x.index_select(1, self.orbit_pairs[index])))
        return torch.cat(outputs, dim=1).index_select(1, self.restore_order)


class EGALDeepFaultOrbitEncoder(EGALDeepFaultEncoder):
    """EGAL deep-fault encoder with front/rear-distinct joint encoders and fault heads."""

    def __init__(self, history_length: int) -> None:
        super().__init__()
        self.mlp_joint = OrbitwiseMLP(3 * history_length, (128, 64), 32)
        self.fault_head = OrbitwiseMLP(32, (64, 64), 1)


class EGALDeepFaultSidePooledOrbitActor(EGALDeepFaultSidePooledActor):
    """Side-pooled EGAL whose joint encoders and fault heads are shared only left/right."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultOrbitEncoder(int(self.obs_hist_length))


class FrontRearEdgeGCNLayer(nn.Module):
    """Kipf GCN layer with separate weights for base-front-hip and base-rear-hip edges.

    The normalized adjacency is split into three relations that sum to the
    original matrix: (0) self loops, base-base and leg-chain edges, (1)
    base<->front-hip edges and (2) base<->rear-hip edges. Each relation has its
    own weight. Left/right reflection maps front edges to front edges, so the
    layer stays reflection-equivariant, but front and rear legs are no longer
    interchangeable.
    """

    # Node layout: 0 base, 1-3 FL, 4-6 RL, 7 reflected base, 8-10 FR, 11-13 RR.
    _FRONT_EDGES = ((0, 1), (7, 8))
    _REAR_EDGES = ((0, 4), (7, 11))

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        masks = torch.zeros(3, 14, 14)
        masks[0] = 1.0
        for relation, edges in ((1, self._FRONT_EDGES), (2, self._REAR_EDGES)):
            for source, target in edges:
                for i, j in ((source, target), (target, source)):
                    masks[relation, i, j] = 1.0
                    masks[0, i, j] = 0.0
        self.register_buffer("relation_masks", masks)
        bound = in_dim ** -0.5
        self.weight = nn.Parameter(torch.empty(3, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(out_dim).uniform_(-bound, bound))

    def forward(self, x_nodes: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        relation_adj = self.relation_masks * adj_norm.unsqueeze(0)
        messages = torch.einsum("rij,bjd->rbid", relation_adj, x_nodes)
        return torch.einsum("rbid,rdo->bio", messages, self.weight) + self.bias


class EGALDeepFaultFrontRearEdgeEncoder(EGALDeepFaultEncoder):
    """EGAL deep-fault encoder whose six GCN layers type base-hip edges as front or rear."""

    def __init__(self) -> None:
        super().__init__()
        self.gcn1 = FrontRearEdgeGCNLayer(32, 32)
        self.fault_gcn2 = FrontRearEdgeGCNLayer(32, 32)
        self.fault_gcn3 = FrontRearEdgeGCNLayer(32, 32)
        self.gcn2 = FrontRearEdgeGCNLayer(32, 32)
        self.gcn3 = FrontRearEdgeGCNLayer(32, 32)
        self.gcn4 = FrontRearEdgeGCNLayer(32, 32)


class EGALDeepFaultSidePooledFrontRearEdgeActor(EGALDeepFaultSidePooledActor):
    """EGAL SP with front/rear-typed base-hip edges; everything else unchanged."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gcn_encoder = EGALDeepFaultFrontRearEdgeEncoder()
