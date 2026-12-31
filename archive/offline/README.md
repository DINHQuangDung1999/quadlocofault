# Offline Python utilities

These scripts support historical analysis, evaluation, dataset collection, tests, and simulator smoke checks. They are not imported by the active EGAL policy, training, or playback code. Run them from the repository root with `python archive/offline/python/<name>.py`; scripts that launch Isaac Sim need the Isaac Lab environment.

| Script | Purpose |
| --- | --- |
| [`analyze_joint_compare.py`](python/analyze_joint_compare.py) | Summarize matched V9.2/V9.3 joint traces. |
| [`analyze_v12_stairs_up_stall.py`](python/analyze_v12_stairs_up_stall.py) | Compare fault probabilities, touchdown rate and action rate on stuck vs moving steps from `eval.py --rollout_trace` files. |
| [`compose_v11_v12_right_leg_rough_videos.py`](python/compose_v11_v12_right_leg_rough_videos.py) | Combine synchronized right-leg fault videos into comparison panels. |
| [`list_envs.py`](python/list_envs.py) | List registered simulator environments. |
| [`make_v12_paper_tables.py`](python/make_v12_paper_tables.py) | Write the paper's per-terrain and per-joint LaTeX success tables (`--msppo` picks the MS-PPO folder, `--front-rear` adds the EGAL-FrontRear row). |
| [`play_eval.py`](python/play_eval.py) | Run the older fixed terrain/fault grid evaluator. The active comparison evaluator remains `scripts/quadlocofault_rsl_rl/eval.py`. |
| [`random_agent.py`](python/random_agent.py) | Run the template random-action environment smoke check. |
| [`rsl_rl_random_agent.py`](python/rsl_rl_random_agent.py) | Run the RSL-RL-specific random-action environment smoke check. |
| [`run_collect_prop_data.py`](python/run_collect_prop_data.py) | Collect offline proprioception histories and oracle fault labels. |
| [`summarize_v11_fault_logits.py`](python/summarize_v11_fault_logits.py) | Summarize V11 joint-fault classification from latent snapshots. |
| [`summarize_v12_egal_motor_deficit.py`](python/summarize_v12_egal_motor_deficit.py) | Summarize fixed-strength motor-deficit estimates. |
| [`summarize_v12_egal_motor_deficit_response.py`](python/summarize_v12_egal_motor_deficit_response.py) | Summarize motor-deficit response time from flat traces. |
| [`summarize_v12_joint_fault_strength.py`](python/summarize_v12_joint_fault_strength.py) | Compute per-joint AP, mAP, and affected-joint deficit error from fixed-strength latent evaluations. |
| [`summarize_v12_training_seeds.py`](python/summarize_v12_training_seeds.py) | Print overall, per-terrain, per-joint and stairs-up front-calf success for EGAL SP, EGAL front/rear, MS-PPO v4 and MS-PPO v2 over training seeds 1-3 (eval seed 0). |
| [`total_equiv_gcn_actor.py`](python/total_equiv_gcn_actor.py) | Historical separate-encoder TotalEquivGCN actor, retained for ablation reproduction. Its mirrored action distributions remain in the active `egal_actor.py`. |
| [`test_total_equiv_gcn.py`](python/test_total_equiv_gcn.py) | Check reflection behavior of the TotalEquivGCN experiment on CPU. |
| [`test_v12_msppo_and_front_rear.py`](python/test_v12_msppo_and_front_rear.py) | Check MS-PPO v2/v4/v5 and EGAL SP variants (A, B, front/rear edges) on CPU: mirror equivariance, critic invariance, TorchScript export, and that typed edges break the front/rear symmetry. Run with `python -m pytest`. |
| [`test_v12_new_ablations.py`](python/test_v12_new_ablations.py) | Check V12 ablation equivariance and export on CPU. |
| [`zero_agent.py`](python/zero_agent.py) | Run the template zero-action environment smoke check. |

The joint fault/strength diagnostic job has finished; its summary script is archived here.

## Historical models

| Module | Purpose |
| --- | --- |
| [`gcn_actor.py`](models/gcn_actor.py) | Original GCN policy and its temporal encoder. The active equivariant models still use the encoder, now defined in `scripts/quadlocofault_rsl_rl/models/equiv_gcn_actor.py`. |
| [`pinn_actor.py`](models/pinn_actor.py) | Historical physics-informed actor and its latent ODE helpers. |
| [`cnn1d_model.py`](models/cnn1d_model.py) | Historical standalone CNN1D model. The active `modules/cnn1d.py` component remains available to other policies. |
