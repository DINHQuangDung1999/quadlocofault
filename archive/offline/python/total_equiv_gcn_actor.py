"""Historical TotalEquivGCN actor retained for ablation reproducibility."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from models.equiv_gcn_actor import EquivGCNActor, EquivGCNTemporalEncoder
from models.egal_actor import MirroredGaussianDistribution, BoundedMirroredGaussianDistribution
from rsl_rl.modules import HiddenState, MLP
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable


class TotalEquivGCNActor(EquivGCNActor):
    """Separate equivariant dynamics and fault encoders with joint-wise actions."""

    _JOINT_NODES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13)
    _JOINT_TYPES = (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2)

    def __init__(
        self,
        obs: TensorDict,
        output_dim: int = 12,
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        actor_hidden_dims: tuple[int, ...] | list[int] = (64, 64),
        gcn_hidden_dim: int = 16,
        gcn_out_dim: int = 16,
        use_global_attention: bool = False,
        fault_selected_swap: bool = False,
        fault_swap_threshold: float = 0.5,
        setup: int = 1,
        **_: object,
    ) -> None:
        nn.Module.__init__(self)
        if setup != 1 or output_dim != 12:
            raise ValueError("TotalEquivGCNActor requires setup=1 and 12 actions.")
        if obs_normalization:
            raise ValueError("TotalEquivGCNActor requires symmetry-preserving observation normalization.")
        self.obs_hist_length, self.obs_dim = obs["history"].shape[1:]
        if self.obs_dim != 45:
            raise ValueError("TotalEquivGCNActor expects 45-D history frames.")
        self.action_dim = 12
        self.setup = setup
        self.supervise_fault = True
        self.use_global_attention = use_global_attention
        self.fault_selected_swap = fault_selected_swap
        self.fault_swap_threshold = float(fault_swap_threshold)
        if fault_selected_swap and use_global_attention:
            raise ValueError("The fault-swap experiment uses the plain shared joint MLP.")
        if not 0.0 < fault_swap_threshold < 1.0:
            raise ValueError("fault_swap_threshold must be between zero and one.")
        self.obs_normalizer = nn.Identity()
        self.obs_hist_normalizer = nn.Identity()

        def make_encoder() -> EquivGCNTemporalEncoder:
            return EquivGCNTemporalEncoder(
                node_dim=3,
                node_base_dim=9,
                gcn_hidden_dim=gcn_hidden_dim,
                gcn_out_dim=gcn_out_dim,
                canonicalize_reflection=True,
                num_gcn_layers=3,
            )

        self.gcn_encoder = make_encoder()
        self.fault_encoder = make_encoder()
        self.fault_head = nn.Linear(gcn_out_dim, 1)
        if fault_selected_swap:
            self.position_projection = None
            self.joint_attention = None
            head_input_dim = 2 * gcn_out_dim + 1
        elif use_global_attention:
            self.position_projection = nn.Linear(5, gcn_out_dim)
            self.joint_attention = nn.MultiheadAttention(gcn_out_dim, num_heads=4, batch_first=True)
            head_input_dim = 3 * gcn_out_dim + 5
        else:
            self.position_projection = None
            self.joint_attention = None
            head_input_dim = 2 * gcn_out_dim + 3
        self.actor_mlp = MLP(head_input_dim, 1, actor_hidden_dims, activation)

        self.register_buffer("joint_nodes", torch.tensor(self._JOINT_NODES, dtype=torch.long))
        self.register_buffer("graph_swap", torch.arange(14).reshape(2, 7).flip(0).flatten(), persistent=False)
        self.register_buffer("joint_types", torch.nn.functional.one_hot(
            torch.tensor(self._JOINT_TYPES), num_classes=3
        ).float())
        front_back = torch.tensor((0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1))
        self.register_buffer("front_back", torch.nn.functional.one_hot(front_back, num_classes=2).float(), persistent=False)
        graph_order = torch.tensor(EquivGCNTemporalEncoder._JOINT_PERMUTATION)
        self.register_buffer("joint_permutation", graph_order, persistent=False)
        self.register_buffer("inverse_joint_permutation", torch.argsort(graph_order))
        self.register_buffer("graph_joint_swap", torch.arange(12).reshape(2, 6).flip(0).flatten(), persistent=False)
        physical_sign = torch.ones(12)
        physical_sign[[6, 9]] = -1.0
        self.register_buffer("physical_action_sign", physical_sign)
        self.register_buffer("action_swap", torch.arange(12).reshape(6, 2).flip(-1).flatten(), persistent=False)
        self.register_buffer("action_reflection_sign", torch.tensor((-1., -1., -1., -1., 1., 1., 1., 1., 1., 1., 1., 1.)), persistent=False)

        if distribution_cfg is not None:
            cfg = distribution_cfg.copy()
            dist_class: type[Distribution] = resolve_callable(cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **cfg)
            if self.distribution.input_dim != output_dim:
                raise ValueError("TotalEquivGCNActor requires one mean parameter per action.")
            self.distribution.init_mlp_weights(self.actor_mlp)
        else:
            self.distribution = None

    def _swap_mask(self, fault_logits: torch.Tensor) -> torch.Tensor:
        strongest_logit, strongest_joint = fault_logits.max(dim=-1)
        return (strongest_logit.sigmoid() >= self.fault_swap_threshold) & (strongest_joint % 2 == 0)

    def _policy_mean(self, history: torch.Tensor, fault_logits: torch.Tensor | None = None) -> torch.Tensor:
        graph = self.gcn_encoder(history)
        if self.fault_selected_swap:
            if fault_logits is None:
                raise ValueError("Fault logits are required for fault-selected latent reflection.")
            canonical = torch.where(
                self._swap_mask(fault_logits)[:, None, None],
                graph.index_select(1, self.graph_swap),
                graph,
            )
            reflected_graph = graph.index_select(1, self.graph_swap)
            reflected_logits = fault_logits.index_select(1, self.action_swap)
            reflected_canonical = torch.where(
                self._swap_mask(reflected_logits)[:, None, None],
                graph,
                reflected_graph,
            )
            graph_fault_score = fault_logits.index_select(1, self.joint_permutation).unsqueeze(-1)
            reflected_fault_score = graph_fault_score.index_select(1, self.graph_joint_swap)
            features = torch.cat((graph.index_select(1, self.joint_nodes), canonical.index_select(1, self.joint_nodes), graph_fault_score), dim=-1)
            reflected_features = torch.cat((reflected_graph.index_select(1, self.joint_nodes), reflected_canonical.index_select(1, self.joint_nodes), reflected_fault_score), dim=-1)
            direct = self._physical_actions(self.actor_mlp(features).squeeze(-1))
            reflected = self._physical_actions(self.actor_mlp(reflected_features).squeeze(-1))
            return 0.5 * (direct + self._reflect_actions(reflected))
        joints = graph.index_select(1, self.joint_nodes)
        global_context = graph.mean(dim=1, keepdim=True).expand(-1, 12, -1)
        joint_type = self.joint_types.unsqueeze(0).expand(history.shape[0], -1, -1)
        features = torch.cat((joints, global_context, joint_type), dim=-1)
        if self.position_projection is not None and self.joint_attention is not None:
            front_back = self.front_back.unsqueeze(0).expand(history.shape[0], -1, -1)
            node_identity = torch.cat((joint_type, front_back), dim=-1)
            attention_input = joints + self.position_projection(node_identity)
            attended, _ = self.joint_attention(attention_input, attention_input, attention_input, need_weights=False)
            attention_context = graph.mean(dim=1, keepdim=True).expand(-1, 12, -1)
            features = torch.cat((joints, attended, attention_context, node_identity), dim=-1)
        canonical_actions = self.actor_mlp(features).squeeze(-1)
        return self._physical_actions(canonical_actions)

    def _physical_actions(self, canonical_actions: torch.Tensor) -> torch.Tensor:
        return (canonical_actions * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)

    def _reflect_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.index_select(1, self.action_swap) * self.action_reflection_sign

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> tuple[torch.Tensor, tuple[int, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]]:
        history = self.obs_hist_normalizer(obs["history"])
        fault_graph = self.fault_encoder(history)
        canonical_logits = self.fault_head(
            fault_graph.index_select(1, self.joint_nodes)
        ).squeeze(-1)
        fault_logits = canonical_logits.index_select(1, self.inverse_joint_permutation)
        mean = self._policy_mean(history, fault_logits)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mean)
                action = self.distribution.sample()
            else:
                action = self.distribution.deterministic_output(mean)
        else:
            action = mean
        # PPOEquivGCN expects this tuple; zero FiLM terms leave only focal loss.
        zero_film = mean.new_zeros((mean.shape[0], self.gcn_encoder.gcn2.linear.out_features))
        return action, (self.setup, fault_logits, (zero_film, zero_film))

    def as_jit(self) -> nn.Module:
        return _TorchTotalEquivGCNActor(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return _OnnxTotalEquivGCNActor(self, verbose)

    def update_normalization(self, obs: TensorDict) -> None:
        pass


class _TorchTotalEquivGCNActor(nn.Module):
    def __init__(self, model: TotalEquivGCNActor) -> None:
        super().__init__()
        self.gcn_encoder = copy.deepcopy(model.gcn_encoder)
        self.fault_encoder = copy.deepcopy(model.fault_encoder) if model.fault_selected_swap else None
        self.fault_head = copy.deepcopy(model.fault_head) if model.fault_selected_swap else None
        self.actor_mlp = copy.deepcopy(model.actor_mlp)
        self.use_global_attention = model.use_global_attention
        self.fault_selected_swap = model.fault_selected_swap
        self.fault_swap_threshold = model.fault_swap_threshold
        self.position_projection = copy.deepcopy(model.position_projection)
        self.joint_attention = copy.deepcopy(model.joint_attention)
        self.register_buffer("joint_nodes", model.joint_nodes.clone())
        self.register_buffer("graph_swap", model.graph_swap.clone())
        self.register_buffer("joint_types", model.joint_types.clone())
        self.register_buffer("front_back", model.front_back.clone())
        self.register_buffer("inverse_joint_permutation", model.inverse_joint_permutation.clone())
        self.register_buffer("joint_permutation", model.joint_permutation.clone())
        self.register_buffer("graph_joint_swap", model.graph_joint_swap.clone())
        self.register_buffer("physical_action_sign", model.physical_action_sign.clone())
        self.register_buffer("action_swap", model.action_swap.clone())
        self.register_buffer("action_reflection_sign", model.action_reflection_sign.clone())
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module()
            if model.distribution is not None else nn.Identity()
        )
        self.obs_dim = model.obs_dim
        self.obs_hist_length = model.obs_hist_length
        # Materialize copied LazyLinear layers before TorchScript compilation.
        with torch.no_grad():
            self.forward(torch.zeros(1, model.obs_dim, device=model.joint_nodes.device),
                         torch.zeros(1, model.obs_hist_length, model.obs_dim, device=model.joint_nodes.device))

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        graph = self.gcn_encoder(obs_history)
        if self.fault_encoder is not None and self.fault_head is not None:
            fault_graph = self.fault_encoder(obs_history)
            fault_logits = self.fault_head(fault_graph.index_select(1, self.joint_nodes)).squeeze(-1)
            fault_logits = fault_logits.index_select(1, self.inverse_joint_permutation)
            strongest_logit, strongest_joint = fault_logits.max(dim=-1)
            swap_mask = (strongest_logit.sigmoid() >= self.fault_swap_threshold) & (strongest_joint % 2 == 0)
            canonical = torch.where(swap_mask[:, None, None], graph.index_select(1, self.graph_swap), graph)
            reflected_graph = graph.index_select(1, self.graph_swap)
            reflected_logits = fault_logits.index_select(1, self.action_swap)
            reflected_logit, reflected_joint = reflected_logits.max(dim=-1)
            reflected_mask = (reflected_logit.sigmoid() >= self.fault_swap_threshold) & (reflected_joint % 2 == 0)
            reflected_canonical = torch.where(reflected_mask[:, None, None], graph, reflected_graph)
            graph_fault_score = fault_logits.index_select(1, self.joint_permutation).unsqueeze(-1)
            reflected_fault_score = graph_fault_score.index_select(1, self.graph_joint_swap)
            features = torch.cat((graph.index_select(1, self.joint_nodes), canonical.index_select(1, self.joint_nodes), graph_fault_score), dim=-1)
            reflected_features = torch.cat((reflected_graph.index_select(1, self.joint_nodes), reflected_canonical.index_select(1, self.joint_nodes), reflected_fault_score), dim=-1)
            direct = (self.actor_mlp(features).squeeze(-1) * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)
            reflected = (self.actor_mlp(reflected_features).squeeze(-1) * self.physical_action_sign).index_select(1, self.inverse_joint_permutation)
            mean = 0.5 * (direct + reflected.index_select(1, self.action_swap) * self.action_reflection_sign)
            return self.deterministic_output(mean)
        joints = graph.index_select(1, self.joint_nodes)
        global_context = graph.mean(dim=1, keepdim=True).expand(-1, 12, -1)
        joint_type = self.joint_types.unsqueeze(0).expand(obs_history.shape[0], -1, -1)
        features = torch.cat((joints, global_context, joint_type), dim=-1)
        if self.position_projection is not None and self.joint_attention is not None:
            front_back = self.front_back.unsqueeze(0).expand(obs_history.shape[0], -1, -1)
            attention_joint_type = self.joint_types.unsqueeze(0).expand(obs_history.shape[0], -1, -1)
            node_identity = torch.cat((attention_joint_type, front_back), dim=-1)
            attention_input = joints + self.position_projection(node_identity)
            attended, _ = self.joint_attention(attention_input, attention_input, attention_input, need_weights=False)
            attention_context = graph.mean(dim=1, keepdim=True).expand(-1, 12, -1)
            features = torch.cat((joints, attended, attention_context, node_identity), dim=-1)
        canonical_actions = self.actor_mlp(features).squeeze(-1)
        physical_graph_actions = canonical_actions * self.physical_action_sign
        mean = physical_graph_actions.index_select(1, self.inverse_joint_permutation)
        return self.deterministic_output(mean)

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxTotalEquivGCNActor(_TorchTotalEquivGCNActor):
    def __init__(self, model: TotalEquivGCNActor, verbose: bool = False) -> None:
        super().__init__(model)
        self.verbose = verbose

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.joint_nodes.device
        return (torch.zeros(1, self.obs_dim, device=device),
                torch.zeros(1, self.obs_hist_length, self.obs_dim, device=device))

    @property
    def input_names(self) -> list[str]:
        return ["obs", "obs_history"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]

