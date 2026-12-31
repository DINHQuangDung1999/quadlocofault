"""CPU checks for the MS-PPO v2/v4/v5 baselines and the EGAL SP variants
(A: MS critic, B: orbit encoders, front/rear-typed edges).

Run from the repository root:
    python -m pytest archive/offline/python/test_v12_msppo_and_front_rear.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/quadlocofault_rsl_rl"))
from models.egal_ablations import (  # noqa: E402
    EGALDeepFaultEncoder,
    EGALDeepFaultSidePooledActor,
    EGALDeepFaultSidePooledFrontRearEdgeActor,
    EGALDeepFaultSidePooledOrbitActor,
    FrontRearEdgeGCNLayer,
)
from models.msppo_actor import MSPPOV2Actor, MSPPOV2Critic, MSPPOV4Actor, MSPPOV5Actor  # noqa: E402
from modules import GCNLayer  # noqa: E402

# Isaac joint order per type is [FL, FR, RL, RR]; blocks are joint pos, vel, last action.
MIRROR = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
MIRROR_SIGN = torch.tensor([-1.0] * 4 + [1.0] * 8)
BASE_SIGN = torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0])  # ang vel, gravity, command
FRONT_REAR = torch.tensor([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9])
# EGAL graph nodes: 0 base, 1-3 FL, 4-6 RL, 7 reflected base, 8-10 FR, 11-13 RR.
NODE_FRONT_REAR = torch.tensor([0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10])
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"}
TOL = {"atol": 2e-5, "rtol": 2e-5}


def reflect(history: torch.Tensor) -> torch.Tensor:
    joints = [history[..., s:s + 12][..., MIRROR] * MIRROR_SIGN for s in (0, 12, 24)]
    return torch.cat(joints + [history[..., 36:45] * BASE_SIGN], -1)


def swap_front_rear(history: torch.Tensor) -> torch.Tensor:
    joints = [history[..., s:s + 12][..., FRONT_REAR] for s in (0, 12, 24)]
    return torch.cat(joints + [history[..., 36:45]], -1)


def observation(history: torch.Tensor, critic: torch.Tensor | None = None) -> TensorDict:
    data = {"history": history, "policy": history[:, -1]}
    if critic is not None:
        data["critic"] = critic
    return TensorDict(data, batch_size=[history.shape[0]])


def history(batch: int = 32) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, 30, 45) * 0.5


def mirror_critic(critic: torch.Tensor) -> torch.Tensor:
    """Reflect the 264-D privileged critic observation (see MSPPOV2Critic)."""
    # Height scan: isaaclab grid_pattern, ordering "xy", size (1.6, 1.0), resolution 0.1.
    xs = torch.arange(start=-0.8, end=0.8 + 1.0e-9, step=0.1)
    ys = torch.arange(start=-0.5, end=0.5 + 1.0e-9, step=0.1)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    points = torch.stack((grid_x.flatten(), grid_y.flatten()), -1)
    scan_mirror = torch.tensor([int((points - torch.stack((p[0], -p[1]))).norm(dim=1).argmin()) for p in points])
    return torch.cat([
        reflect(critic[:, :45]),
        critic[:, 45:48] * torch.tensor([1.0, -1.0, 1.0]),
        critic[:, 48:235][:, scan_mirror],
        critic[:, 235:239] * torch.tensor([1.0, 1.0, -1.0, 1.0]),
        critic[:, 239:240],
        critic[:, 240:252][:, MIRROR],
        critic[:, 252:264][:, MIRROR],
    ], -1)


def test_msppo_actors_are_mirror_equivariant_and_export():
    h = history()
    for cls in (MSPPOV2Actor, MSPPOV4Actor, MSPPOV5Actor):
        actor = cls(observation(h)).eval()
        with torch.no_grad():
            action = actor(observation(h))[0]
            mirrored = actor(observation(reflect(h)))[0]
            torch.testing.assert_close(mirrored, action[:, MIRROR] * MIRROR_SIGN, **TOL)
            scripted = torch.jit.script(actor.as_jit())
            torch.testing.assert_close(scripted(h[:, -1], h), action, **TOL)


def test_msppo_v5_fault_head_is_mirror_equivariant_and_detached():
    h = history()
    actor = MSPPOV5Actor(observation(h)).eval()
    with torch.no_grad():
        _, (_, logits, _) = actor(observation(h))
        _, (_, mirrored_logits, _) = actor(observation(reflect(h)))
    torch.testing.assert_close(mirrored_logits, logits[:, MIRROR], **TOL)
    actor.train()
    action, _ = actor(observation(h))
    grads = torch.autograd.grad(action.sum(), list(actor.policy.fault_heads.parameters()), allow_unused=True)
    assert all(g is None or torch.count_nonzero(g) == 0 for g in grads), "actions must not train the fault heads"


def test_msppo_v2_critic_is_mirror_invariant():
    h = history()
    torch.manual_seed(1)
    critic_obs = torch.randn(h.shape[0], MSPPOV2Critic.CRITIC_DIM)
    critic = MSPPOV2Critic(observation(h, critic_obs), {"critic": ["critic"]}, "critic").eval()
    with torch.no_grad():
        value = critic(observation(h, critic_obs))
        mirrored = critic(observation(h, mirror_critic(critic_obs)))
    torch.testing.assert_close(mirrored, value, **TOL)


def test_egal_side_pooled_variants_are_mirror_equivariant_and_export():
    h = history()
    torch.manual_seed(1)
    critic = torch.randn(h.shape[0], 264)
    for cls in (EGALDeepFaultSidePooledActor, EGALDeepFaultSidePooledOrbitActor,
                EGALDeepFaultSidePooledFrontRearEdgeActor):
        actor = cls(observation(h, critic), distribution_cfg=DIST).eval()
        with torch.no_grad():
            action, (_, logits, _) = actor(observation(h, critic))
            mirrored, (_, mirrored_logits, _) = actor(observation(reflect(h), critic))
            torch.testing.assert_close(mirrored, action[:, MIRROR] * MIRROR_SIGN, **TOL)
            torch.testing.assert_close(mirrored_logits, logits[:, MIRROR], **TOL)
            scripted = torch.jit.script(actor.as_jit())
            torch.testing.assert_close(scripted(h[:, -1], h), action, **TOL)


def test_front_rear_edge_layer_reduces_to_gcn_layer_with_tied_weights():
    torch.manual_seed(2)
    adjacency = EGALDeepFaultEncoder().adj_norm
    layer = FrontRearEdgeGCNLayer(32, 32)
    assert torch.equal(layer.relation_masks.sum(0), torch.ones(14, 14))
    reference = GCNLayer(32, 32)
    with torch.no_grad():
        layer.weight.copy_(reference.linear.weight.T.expand(3, -1, -1))
        layer.bias.copy_(reference.linear.bias)
    nodes = torch.randn(4, 14, 32)
    torch.testing.assert_close(layer(nodes, adjacency), reference(nodes, adjacency), **TOL)


def test_front_rear_edges_break_the_front_rear_symmetry_of_egal_sp():
    """EGAL SP's encoder is front/rear swap equivariant; the typed-edge encoder is not."""
    h = history()
    for cls, symmetric in ((EGALDeepFaultSidePooledActor, True), (EGALDeepFaultSidePooledFrontRearEdgeActor, False)):
        encoder = cls(observation(h), distribution_cfg=DIST).gcn_encoder.eval()
        with torch.no_grad():
            nodes, logits = encoder(h)
            swapped_nodes, swapped_logits = encoder(swap_front_rear(h))
        node_error = (swapped_nodes - nodes[:, NODE_FRONT_REAR]).abs().max().item()
        logit_error = (swapped_logits[:, :12] - logits[:, :12][:, FRONT_REAR]).abs().max().item()
        if symmetric:
            assert node_error < 1e-4 and logit_error < 1e-4, (node_error, logit_error)
        else:
            scale = nodes.abs().mean().item()
            assert node_error > 1e-2 * scale and logit_error > 1e-3, (node_error, logit_error, scale)
