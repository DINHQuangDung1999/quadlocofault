# EGAL SP with front/rear-typed edges: checkpoints and evaluation

This folder holds the final checkpoints of the EGAL side-pooled (SP) policy with front/rear-typed graph edges, for training seeds 1, 2 and 3. It also holds their reference evaluation results, plus the scripts to re-run the evaluation and check it against those references. It is written so that someone, or an agent, on another machine can reproduce the numbers without further context.

## What the model is

EGAL SP is the Unitree Go2 fault-tolerant locomotion policy used in this repo's V12 experiments. Its actor has a few key parts:

- **Graph.** A 14-node graph: two base nodes, plus a hip, thigh and calf node for each of the four legs.
- **Layers.** Six GCN layers. A supervised fault head predicts which joint has failed.
- **Pooling.** The left-side node features are averaged into one vector and the right-side ones into another. Those two vectors go to a mirrored action MLP, which makes the policy exactly left/right symmetric.

**The problem with the original.** Every joint shares one encoder MLP and each GCN layer has a single weight. The front and rear leg chains are wired identically, so the encoder treats a front leg exactly like a rear leg. The side averaging then throws away which node carried the signal. As a result, the policy can only tell a front-leg fault from a rear-leg fault through the raw observation. This showed up as poor results on front-calf faults when climbing stairs: 5–6% success with the calf fully failed.

**The front/rear edge variant.** Each GCN layer gets 3 weight matrices instead of 1, one per edge type:

0. self-loops, leg-chain edges and the base–base edge;
1. base↔front-hip edges;
2. base↔rear-hip edges.

This keeps the exact left/right symmetry and breaks the front/rear symmetry. Everything else is unchanged from EGAL SP: rewards, PPO settings, the critic and the 4000-iteration training. The encoder grows from 34.4k to 54.6k parameters.

| Item | Value |
| --- | --- |
| Task | `EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0` |
| Actor class | `EGALDeepFaultSidePooledFrontRearEdgeActor` in `scripts/quadlocofault_rsl_rl/models/egal_ablations.py` (layer: `FrontRearEdgeGCNLayer`) |
| Runner config | `UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledFrontRearEdgeRunnerCfg` in `source/quadlocofault/isaaclab_quadlocofault_tasks/tasks/manager_based/quadlocofault/agents/rsl_rl_ppo_cfg.py` |
| Environment config | `UnitreeGo2RoughEGALV12BaselineEnvCfg` (same as EGAL SP) |
| Training | 4096 envs, 4000 iterations, seeds 1/2/3; `train_seed<S>/params/` has the exact agent and env configs |

## Files

```
train_seed{1,2,3}/model_3999.pt      final checkpoints (Git LFS, 7.2 MB each)
train_seed{1,2,3}/params/*.yaml      agent and env configs dumped at training time
reference_eval/train_seed<S>_eval_seed0.csv     reference results for this model
reference_eval/egal_sp_train_seed*_*.csv        reference results for plain EGAL SP (the comparison)
evaluate.sh                          runs the evaluation, then compare.py
compare.py                           compares reproduced results with reference_eval/
```

## Setup

The setup used for the reference results was:

- Isaac Sim 5.1.0 and Isaac Lab 0.54.3;
- rsl-rl-lib 5.0.1 and torch 2.15 (CUDA build);
- an NVIDIA RTX 6000 Ada (48 GB) on Linux.

Other recent versions probably work, but are untested.

1. **Fetch the checkpoints.** The `.pt` files are stored with Git LFS:
   ```bash
   git lfs install && git lfs pull
   ls -l checkpoints/v12_egal_sp_front_rear_edges/train_seed1/model_3999.pt   # ~7.2 MB, not ~130 bytes
   ```
   A file of about 130 bytes is an LFS pointer, which means the pull did not happen.
2. **Install the task package** into the Python environment that has Isaac Lab:
   ```bash
   python -m pip install -e source/quadlocofault
   ```
3. **Run the CPU sanity check.** It takes a few seconds and needs no simulator:
   ```bash
   python -m pytest -q archive/offline/python/test_v12_msppo_and_front_rear.py
   ```
   All tests should pass. Among other things, they check that the front/rear actor is exactly left/right symmetric, that it is not front/rear symmetric, and that it exports to TorchScript.

## Run the evaluation

From the repository root:

```bash
PYTHON_BIN=/path/to/isaaclab/python bash checkpoints/v12_egal_sp_front_rear_edges/evaluate.sh        # train seeds 1 2 3
PYTHON_BIN=/path/to/isaaclab/python bash checkpoints/v12_egal_sp_front_rear_edges/evaluate.sh 1      # one seed
```

- **Time and memory.** Each training seed's evaluation is one `eval.py` run. It uses about 7.5 GB of GPU memory and takes roughly 1 to 1.5 hours on the reference GPU. By default the seeds run in parallel; set `PARALLEL=0` to run them one after another on a smaller GPU.
- **Long runs.** The evaluation runs headless and can take a while, so start it in the background (`nohup`, `tmux`) and follow the log, for example `logs/evaluation/egal_frontrear_reproduce_train_seed1_eval_seed0.log`.
- **Interruptions.** If a run is interrupted, re-run the same command. `--resume-eval` skips the cells that are already done.
- **Output.** Results go to `logs/evaluation/egal_frontrear_reproduce_train_seed<S>_eval_seed0/rough_locomotion_lifetime.csv`. That file has one row per (fault joint, terrain, alpha); a finished run has 72 rows for each alpha.
- **Comparison.** At the end, `compare.py` prints the reference and reproduced success rates and their difference. Run it on its own with `python checkpoints/v12_egal_sp_front_rear_edges/compare.py 1 2 3`.

### The evaluation protocol

The settings are fixed in `evaluate.sh` and match every V12 result in the paper tables.

**Faults.** One joint fails at the start of the episode, and each of the 12 joints is evaluated in turn. The fault strength alpha scales the joint's torque:

- alpha 0.0 is a complete failure, with no torque;
- alpha 0.1 is a severe partial failure, with 10% torque.

**Terrains.** There are six terrain types, all at maximum difficulty: rough, grid, slope up, slope down, stairs up and stairs down. Stair steps are capped at 0.1 m.

- **Name mapping.** In the CSV, `terrain_cfg` names ending in `_inv` mean going *up*. So `pyramid_stairs_inv` is stairs up and `hf_pyramid_slope_inv` is slope up.

**Robots.** Each (joint, terrain, alpha) cell runs 300 robots. Each robot gets a 20 s episode with a forward command of 0.5 m/s and starts with a random heading. Evaluation seed 0 is used; on the same checkpoint, a different eval seed changes the overall rate by less than 1 point.

**Success.** A robot succeeds if it gets 3.75 m forward from its start and stays up for 0.5 s after that. Only a base collision or a bad orientation ends an episode early; head contacts do not.

**Success rate.** Successes divided by robots, pooled over whichever cells are being summarized: `num_distance_successes.sum() / num_envs.sum()`.

**Joint names.** In `fault_joint`, joints are named like `FL_calf_joint`, where FL means front left and RR means rear right.

## Reference results (eval seed 0)

Success rate in %. Mean is over the three training seeds.

| | Train seed 1 | Train seed 2 | Train seed 3 | **Mean** | EGAL SP mean (reference) |
| --- | --- | --- | --- | --- | --- |
| All, complete (alpha 0.0) | 88.4 | 89.4 | 90.1 | **89.3 ± 0.9** | 82.2 ± 6.5 |
| All, partial (alpha 0.1) | 98.7 | 98.1 | 98.8 | **98.6 ± 0.4** | 96.0 ± 1.6 |
| Stairs up, complete | 73.1 | 67.8 | 69.5 | **70.1** | 48.5 |
| Stairs up, FL calf, complete | 65.3 | 22.7 | 59.3 | **49.1** | 5.9 |
| Stairs up, FL calf, partial | 96.7 | 92.7 | 95.3 | **94.9** | 60.6 |
| Front calves, complete | 89.6 | 76.9 | 85.9 | **84.2** | 69.1 |
| Rear calves, complete | 89.5 | 95.5 | 84.4 | **89.8** | 93.6 |

Rear calves are the one place the front/rear variant does worse than EGAL SP. `compare.py` prints the full per-terrain and per-joint breakdown.

### How close a reproduction should be

This exact script was tested on the reference machine for training seed 1, using the packaged checkpoint. Every number in `compare.py` matched the reference exactly (difference +0.0), so on the same software stack the evaluation is deterministic.

Across different machines, drivers or versions, Isaac Sim / PhysX on GPU is not guaranteed to give bit-identical results, so expect small differences:

- **Overall rate:** within about ±1.5 points.
- **Per-terrain and per-joint rates:** within a few points.
- **Single stairs-up × joint cells:** only 300 robots each, so they can move further.

`compare.py` marks differences beyond 1.5 points overall or 6 points per row with `*`. Treat marked rows as worth a look, not as proof of a mismatch, unless they are large and consistent. For example, if the overall rate is off by more than 3 points, or several rows are off in the same direction, check that the checkpoint is not an LFS pointer and that the task and `eval.py` match this commit.

## Troubleshooting

- **`gymnasium.error.NameNotFound` / task not found:** the package isn't installed in the Python `PYTHON_BIN` points to. Repeat step 2 of the setup.
- **`KeyError` or class not found for `EGALDeepFaultSidePooledFrontRearEdgeActor`:** the code is older than this commit. The class must be registered in `scripts/quadlocofault_rsl_rl/algorithms/ppo.py` (`network_classes`).
- **Unpickling error or a tiny checkpoint:** an LFS pointer. Run `git lfs pull`.
- **Out of GPU memory:** run with `PARALLEL=0`.

## Retraining (optional, about 10 hours per seed on the reference GPU)

```bash
PYTHON_BIN=/path/to/isaaclab/python bash archive/ablations/bash/run_v12_train_eval_seeds.sh \
    EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0 \
    egal_sp_front_rear_edges egal_sp_front_rear_edges 1 2 3
```

This trains into `logs/rsl_rl/v12/egal_sp_front_rear_edges/` and then runs the same evaluation into `logs/evaluation/v12_egal_sp_front_rear_edges_train_seed<S>_all_joint_terrain_strata_seed0/`. Retrained policies won't match these checkpoints exactly, because training is not deterministic either.
