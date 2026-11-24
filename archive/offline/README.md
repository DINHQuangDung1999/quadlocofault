# Offline Python utilities

These scripts support historical analysis, evaluation, dataset collection, tests, and simulator smoke checks. They are not imported by the active EGAL policy, training, or playback code. Run them from the repository root with `python archive/offline/python/<name>.py`; scripts that launch Isaac Sim need the Isaac Lab environment.

| Script | Purpose |
| --- | --- |
| [`analyze_joint_compare.py`](python/analyze_joint_compare.py) | Summarize matched V9.2/V9.3 joint traces. |
| [`compose_v11_v12_right_leg_rough_videos.py`](python/compose_v11_v12_right_leg_rough_videos.py) | Combine synchronized right-leg fault videos into comparison panels. |
| [`list_envs.py`](python/list_envs.py) | List registered simulator environments. |
| [`play_eval.py`](python/play_eval.py) | Run the older fixed terrain/fault grid evaluator. The active comparison evaluator remains `scripts/quadlocofault_rsl_rl/eval.py`. |
| [`random_agent.py`](python/random_agent.py) | Run the template random-action environment smoke check. |
| [`rsl_rl_random_agent.py`](python/rsl_rl_random_agent.py) | Run the RSL-RL-specific random-action environment smoke check. |
| [`run_collect_prop_data.py`](python/run_collect_prop_data.py) | Collect offline proprioception histories and oracle fault labels. |
| [`summarize_v11_fault_logits.py`](python/summarize_v11_fault_logits.py) | Summarize V11 joint-fault classification from latent snapshots. |
| [`summarize_v12_egal_motor_deficit.py`](python/summarize_v12_egal_motor_deficit.py) | Summarize fixed-strength motor-deficit estimates. |
| [`summarize_v12_egal_motor_deficit_response.py`](python/summarize_v12_egal_motor_deficit_response.py) | Summarize motor-deficit response time from flat traces. |
| [`total_equiv_gcn_actor.py`](python/total_equiv_gcn_actor.py) | Historical separate-encoder TotalEquivGCN actor, retained for ablation reproduction. Its mirrored action distributions remain in the active `egal_actor.py`. |
| [`test_total_equiv_gcn.py`](python/test_total_equiv_gcn.py) | Check reflection behavior of the TotalEquivGCN experiment on CPU. |
| [`test_v12_new_ablations.py`](python/test_v12_new_ablations.py) | Check V12 ablation equivariance and export on CPU. |
| [`zero_agent.py`](python/zero_agent.py) | Run the template zero-action environment smoke check. |

`summarize_v12_joint_fault_strength.py` is still used by the currently running joint fault/strength diagnostic job. It will move here once that job finishes.

## Historical models

| Module | Purpose |
| --- | --- |
| [`gcn_actor.py`](models/gcn_actor.py) | Original GCN policy and its temporal encoder. The active equivariant models still use the encoder, now defined in `scripts/quadlocofault_rsl_rl/models/equiv_gcn_actor.py`. |
| [`pinn_actor.py`](models/pinn_actor.py) | Historical physics-informed actor and its latent ODE helpers. |
| [`cnn1d_model.py`](models/cnn1d_model.py) | Historical standalone CNN1D model. The active `modules/cnn1d.py` component remains available to other policies. |
