"""Reflection checks for the TotalEquivGCN experiment (no simulator needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import pytest
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/quadlocofault_rsl_rl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.egal_actor import BoundedMirroredGaussianDistribution  # noqa: E402
from archive.offline.python.total_equiv_gcn_actor import TotalEquivGCNActor  # noqa: E402
from modules import GCNLayer  # noqa: E402
from models.equiv_gcn_actor import EquivGCNTemporalEncoder  # noqa: E402


JOINT_SWAP = torch.arange(12).reshape(6, 2).flip(-1).flatten()
JOINT_SIGN = torch.tensor([-1., -1., -1., -1., 1., 1., 1., 1., 1., 1., 1., 1.])
BASE_SIGN = torch.tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.])


def reflect_history(history: torch.Tensor) -> torch.Tensor:
    reflected = history.clone()
    for start in (0, 12, 24):
        reflected[..., start:start + 12] = (
            history[..., start:start + 12].index_select(-1, JOINT_SWAP) * JOINT_SIGN
        )
    reflected[..., 36:45] = history[..., 36:45] * BASE_SIGN
    return reflected


@pytest.mark.parametrize("use_global_attention", [False, True])
def test_total_equivariance_and_export(use_global_attention: bool) -> None:
    torch.manual_seed(17)
    history = torch.randn(4, 10, 45)

    def observation(value: torch.Tensor) -> TensorDict:
        return TensorDict({"history": value, "policy": value[:, -1]}, batch_size=[value.shape[0]])

    model = TotalEquivGCNActor(
        observation(history),
        use_global_attention=use_global_attention,
        distribution_cfg={
            "class_name": "models.total_equiv_gcn_actor.MirroredGaussianDistribution",
            "init_std": 1.0,
            "std_type": "log",
        },
    )
    reflected = reflect_history(history)
    graph_swap = torch.arange(14).reshape(2, 7).flip(0).flatten()
    for encoder in (model.gcn_encoder, model.fault_encoder):
        torch.testing.assert_close(
            encoder(reflected), encoder(history).index_select(1, graph_swap),
            atol=1e-6, rtol=1e-6,
        )
    action, (_, fault_logits, _) = model(observation(history))
    reflected_action, (_, reflected_fault_logits, _) = model(observation(reflected))

    torch.testing.assert_close(
        reflected_action, action.index_select(-1, JOINT_SWAP) * JOINT_SIGN,
        atol=1e-6, rtol=1e-6,
    )
    torch.testing.assert_close(
        reflected_fault_logits, fault_logits.index_select(-1, JOINT_SWAP),
        atol=1e-6, rtol=1e-6,
    )

    with torch.no_grad():
        model.distribution.log_std_param.copy_(torch.linspace(-0.5, 0.5, 6))
    model(observation(history), stochastic_output=True)
    std = model.output_std
    torch.testing.assert_close(std, std.index_select(-1, JOINT_SWAP))

    scripted = torch.jit.script(model.as_jit())
    torch.testing.assert_close(scripted(history[:, -1], history), action)


def test_bounded_mirrored_exploration() -> None:
    distribution = BoundedMirroredGaussianDistribution(12)
    with torch.no_grad():
        distribution.raw_std_param.copy_(torch.tensor([-100., -10., -1., 1., 10., 100.]))
    distribution.update(torch.zeros(2, 12))
    std = distribution.std
    assert torch.all(std >= 0.05)
    assert torch.all(std <= 1.5)
    torch.testing.assert_close(std, std.index_select(-1, JOINT_SWAP))


def test_time_preserving_joint_history_reflection() -> None:
    """Prototype the proposed per-frame graph path before flattening time."""
    torch.manual_seed(23)
    history = torch.randn(3, 30, 45)
    encoder = EquivGCNTemporalEncoder(3, 9, 16, 16, num_gcn_layers=3)
    joint_projection = torch.nn.Linear(3, 16)
    base_projection = torch.nn.Linear(9, 16)
    graph_layer = GCNLayer(16, 16)
    temporal_head = torch.nn.Linear(30 * 16, 1)
    graph_swap = torch.arange(14).reshape(2, 7).flip(0).flatten()
    joint_nodes = torch.tensor((1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13))

    def process(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, _ = value.shape
        # [B, H, 12, 3], with right hips expressed in left coordinates.
        joints = torch.stack(
            tuple(value[:, :, start:start + 12].index_select(-1, encoder.joint_permutation)
                  for start in (0, 12, 24)),
            dim=-1,
        ) * encoder.joint_reflection_sign.view(1, 1, 12, 1)
        base = value[:, :, 36:45]
        base_nodes = torch.stack((base, base * encoder.base_reflection_sign), dim=2)
        projected_joints = joint_projection(joints)
        projected_bases = base_projection(base_nodes)
        nodes = torch.cat((
            projected_bases[:, :, :1], projected_joints[:, :, :6],
            projected_bases[:, :, 1:], projected_joints[:, :, 6:],
        ), dim=2)
        graph = graph_layer(nodes.reshape(batch * steps, 14, 16), encoder.adj_norm)
        graph = graph.reshape(batch, steps, 14, 16)
        joint_history = graph.index_select(2, joint_nodes).transpose(1, 2)
        actions = temporal_head(joint_history.flatten(start_dim=2)).squeeze(-1)
        return graph, actions

    graph, actions = process(history)
    reflected_graph, reflected_actions = process(reflect_history(history))
    assert graph.shape == (3, 30, 14, 16)
    assert graph.index_select(2, joint_nodes).transpose(1, 2).shape == (3, 12, 30, 16)
    torch.testing.assert_close(reflected_graph, graph.index_select(2, graph_swap), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(reflected_actions, actions.index_select(1, torch.tensor((6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5))), atol=1e-6, rtol=1e-6)


def test_fault_selected_latent_swap_and_export() -> None:
    torch.manual_seed(29)
    history = torch.randn(3, 30, 45)
    observation = TensorDict({"history": history, "policy": history[:, -1]}, batch_size=[3])
    actor = TotalEquivGCNActor(observation, fault_selected_swap=True)
    assert actor.actor_mlp[0].in_features == 33
    left_logits = torch.full((3, 12), -10.0)
    left_logits[:, 0] = 10.0
    right_logits = torch.full((3, 12), -10.0)
    right_logits[:, 1] = 10.0
    healthy_logits = torch.full((3, 12), -10.0)
    assert actor._swap_mask(left_logits).all()
    assert not actor._swap_mask(right_logits).any()
    assert not actor._swap_mask(healthy_logits).any()

    swapped_action = actor._policy_mean(history, left_logits)
    unswapped_action = actor._policy_mean(history, right_logits)
    assert not torch.allclose(swapped_action, unswapped_action)
    for logits in (left_logits, right_logits, healthy_logits):
        action = actor._policy_mean(history, logits)
        reflected_action = actor._policy_mean(reflect_history(history), logits.index_select(1, JOINT_SWAP))
        torch.testing.assert_close(reflected_action, action.index_select(1, JOINT_SWAP) * JOINT_SIGN, atol=1e-6, rtol=1e-6)

    eager_action, _ = actor(observation)
    reflected_observation = TensorDict({"history": reflect_history(history), "policy": reflect_history(history)[:, -1]}, batch_size=[3])
    reflected_eager_action, _ = actor(reflected_observation)
    torch.testing.assert_close(reflected_eager_action, eager_action.index_select(1, JOINT_SWAP) * JOINT_SIGN, atol=1e-6, rtol=1e-6)
    scripted = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(scripted(history[:, -1], history), eager_action)
