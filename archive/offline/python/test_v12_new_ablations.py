"""CPU checks for the two V12 architecture ablations."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/quadlocofault_rsl_rl"))
from models.egal_ablations import EGALDeepFaultIndependentJointActor, NoFaultSixGCNActor  # noqa: E402

SWAP = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
SIGN = torch.tensor([-1.] * 4 + [1.] * 8)
BASE = torch.tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.])
DIST = {'class_name': 'models.total_equiv_gcn_actor.MirroredGaussianDistribution',
        'init_std': 1.0, 'std_type': 'log'}


def reflect(history):
    y = history.clone()
    for start in (0, 12, 24):
        y[..., start:start+12] = history[..., start:start+12].index_select(-1, SWAP) * SIGN
    y[..., 36:45] = history[..., 36:45] * BASE
    return y


def observation(history):
    return TensorDict({'history': history, 'policy': history[:, -1]}, batch_size=[history.shape[0]])


def test_v12_new_ablations_equivariance_and_export():
    torch.manual_seed(13)
    history = torch.randn(2, 30, 45)
    for cls in (EGALDeepFaultIndependentJointActor, NoFaultSixGCNActor):
        model = cls(observation(history), distribution_cfg=DIST)
        action, (_, logits, _) = model(observation(history))
        mirrored, (_, mirrored_logits, _) = model(observation(reflect(history)))
        torch.testing.assert_close(mirrored, action.index_select(-1, SWAP) * SIGN, atol=2e-5, rtol=2e-5)
        if cls is NoFaultSixGCNActor:
            assert not model.supervise_fault
            assert torch.count_nonzero(logits) == 0
            assert torch.count_nonzero(mirrored_logits) == 0
            assert all(hasattr(model.gcn_encoder, f'gcn{i}') for i in range(1, 7))
        else:
            assert len(model.actor_mlp.heads) == 12
            assert len({id(head) for head in model.actor_mlp.heads}) == 12
            for head in model.actor_mlp.heads:
                layers = [layer for layer in head.modules() if isinstance(layer, torch.nn.Linear)]
                assert [(layer.in_features, layer.out_features) for layer in layers] == [(32,128),(128,64),(64,1)]
            torch.testing.assert_close(mirrored_logits, logits.index_select(-1, SWAP), atol=2e-5, rtol=2e-5)
        scripted = torch.jit.script(model.as_jit())
        torch.testing.assert_close(scripted(history[:, -1], history), action, atol=2e-5, rtol=2e-5)
