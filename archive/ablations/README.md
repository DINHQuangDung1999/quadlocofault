# Ablation scripts

Historical experiment launchers and plotting scripts live here. The active baseline launcher is [`scripts/run_v12_egal_deep_fault_side_pooled_train_eval.sh`](../../scripts/run_v12_egal_deep_fault_side_pooled_train_eval.sh). Its task is `EGAL-V12-DeepFault-SidePooled-MixedTerrain-Unitree-Go2-v0`. The earlier shallow side-pooled run is archived below.

Offline Python analysis, summary, test, and video utilities are listed in [`archive/offline`](../offline/README.md).

Run archived launchers from the repository root, for example `bash archive/ablations/bash/run_v12_egal_ablations_train_eval.sh`. They still use the original `scripts/quadlocofault_rsl_rl/train.py` and `eval.py` entry points and write checkpoints/evaluations under `logs/`. Their relative paths were updated for this archive location. Some scripts launch long GPU jobs.

## Bash launchers

| Script | Purpose |
| --- | --- |
| [`record_v11_v12_right_leg_rough_videos.sh`](bash/record_v11_v12_right_leg_rough_videos.sh) | Record matched right-leg rough-terrain videos for V11 flattened TCN and V12 deep-fault side pooling. |
| [`run_v11_egal_deep_fault_service.sh`](bash/run_v11_egal_deep_fault_service.sh) | Train the V11 deep fault-head variant. |
| [`run_v11_egal_deep_fault_tsne.sh`](bash/run_v11_egal_deep_fault_tsne.sh) | Collect V11 deep-fault latent snapshots and draw pooled/node t-SNE. |
| [`run_v11_egal_diagnostics.sh`](bash/run_v11_egal_diagnostics.sh) | Collect V11 baseline latent and flat recovery diagnostics. |
| [`run_v11_egal_flattened_tcn_actor_input_tsne.sh`](bash/run_v11_egal_flattened_tcn_actor_input_tsne.sh) | Collect and plot V11 flattened-TCN actor inputs. |
| [`run_v11_egal_flattened_tcn_mlp_fault_service.sh`](bash/run_v11_egal_flattened_tcn_mlp_fault_service.sh) | Train V11 flattened TCN with MLP fault head. |
| [`run_v11_egal_flattened_tcn_service.sh`](bash/run_v11_egal_flattened_tcn_service.sh) | Train the V11 flattened-TCN variant. |
| [`run_v11_egal_flattened_tcn_tsne.sh`](bash/run_v11_egal_flattened_tcn_tsne.sh) | Collect and plot V11 flattened-TCN latents. |
| [`run_v11_egal_no_fault_service.sh`](bash/run_v11_egal_no_fault_service.sh) | Train V11 EGAL without fault supervision. |
| [`run_v11_egal_paired_fault_eval.sh`](bash/run_v11_egal_paired_fault_eval.sh) | Evaluate the V11 paired-fault-head model by joint and terrain. |
| [`run_v11_egal_paired_fault_service.sh`](bash/run_v11_egal_paired_fault_service.sh) | Train V11 paired fault-head variant. |
| [`run_v11_egal_paired_fault_tsne.sh`](bash/run_v11_egal_paired_fault_tsne.sh) | Collect and plot V11 paired-fault latents. |
| [`run_v11_egal_shared_actor_service.sh`](bash/run_v11_egal_shared_actor_service.sh) | Train V11 shared actor-head variant. |
| [`run_v11_egal_tcn_joint4_base8_service.sh`](bash/run_v11_egal_tcn_joint4_base8_service.sh) | Train V11 per-joint four-layer TCN with base width eight. |
| [`run_v11_egal_tcn_pregraph_service.sh`](bash/run_v11_egal_tcn_pregraph_service.sh) | Train V11 TCN before the graph encoder. |
| [`run_v11_egal_tiny_tcn_dryrun.sh`](bash/run_v11_egal_tiny_tcn_dryrun.sh) | Run a short V11 tiny-TCN training smoke check. |
| [`run_v11_egal_tiny_tcn_profile.sh`](bash/run_v11_egal_tiny_tcn_profile.sh) | Profile V11 tiny-TCN training. |
| [`run_v11_v12_partial_fault_traces.sh`](bash/run_v11_v12_partial_fault_traces.sh) | Collect matched V11/V12 partial-fault flat traces and plot them. |
| [`run_v12_deep_fault_no_sym_precision_recall.sh`](bash/run_v12_deep_fault_no_sym_precision_recall.sh) | Collect fault classification diagnostics for symmetric and no-symmetry deep-fault models. |
| [`run_v12_deep_fault_no_symmetry_both.sh`](bash/run_v12_deep_fault_no_symmetry_both.sh) | Train and evaluate the V12 no-symmetry model with faults on both sides. |
| [`run_v12_deep_fault_no_symmetry_pair.sh`](bash/run_v12_deep_fault_no_symmetry_pair.sh) | Coordinate the V12 no-symmetry left-only and both-side runs. |
| [`run_v12_deep_independent_and_no_fault_six_gcn_train_eval.sh`](bash/run_v12_deep_independent_and_no_fault_six_gcn_train_eval.sh) | Train and evaluate independent-joint-head and six-GCN no-fault variants. |
| [`run_v12_dreamflex_baseline_eval.sh`](bash/run_v12_dreamflex_baseline_eval.sh) | Evaluate DreamFLEX V12 baseline across fault, terrain, and seed strata. |
| [`run_v12_egal_ablations_train_eval.sh`](bash/run_v12_egal_ablations_train_eval.sh) | Train and evaluate V12 deep fault-head and flattened-TCN MLP-fault variants. |
| [`run_v12_egal_baseline_eval.sh`](bash/run_v12_egal_baseline_eval.sh) | Evaluate the original V12 EGAL baseline by joint and terrain. |
| [`run_v12_egal_baseline_plots.sh`](bash/run_v12_egal_baseline_plots.sh) | Collect original V12 EGAL baseline latent and recovery plots. |
| [`run_v12_egal_deep_fault_plots.sh`](bash/run_v12_egal_deep_fault_plots.sh) | Collect V12 deep-fault latent and velocity plots. |
| [`run_v12_egal_deep_motor_deficit_train_eval.sh`](bash/run_v12_egal_deep_motor_deficit_train_eval.sh) | Train, evaluate, and diagnose the deep motor-deficit regression variant. |
| [`run_v12_egal_fault_latent16_train_eval.sh`](bash/run_v12_egal_fault_latent16_train_eval.sh) | Train and evaluate the 16-dimensional fault-latent variant. |
| [`run_v12_egal_motor_deficit_response.sh`](bash/run_v12_egal_motor_deficit_response.sh) | Collect flat-ground motor-deficit response traces. |
| [`run_v12_egal_side_pooled_train_eval.sh`](bash/run_v12_egal_side_pooled_train_eval.sh) | Train and evaluate the earlier shallow side-pooled V12 variant. |
| [`run_v12_motor_deficit_ftnet_train_eval.sh`](bash/run_v12_motor_deficit_ftnet_train_eval.sh) | Train and evaluate motor-deficit EGAL and FT-Net variants. |
| [`run_v12_no_fault_six_gcn_fresh_train_eval.sh`](bash/run_v12_no_fault_six_gcn_fresh_train_eval.sh) | Train and evaluate fresh V12 six-GCN policy without fault supervision. |
| [`run_v12_stairs_up_calf_probes.sh`](bash/run_v12_stairs_up_calf_probes.sh) | Stairs-up calf-fault probes for seed-1 models: follow-camera videos (`video`), head/thigh/calf contact and touchdown rates (`contacts`), or per-step fault-probability and action traces with a stuck-vs-moving summary (`trace`). |
| [`run_v12_train_eval_seeds.sh`](bash/run_v12_train_eval_seeds.sh) | Train one task on several training seeds in parallel, then run the standard V12 evaluation on each. Used for the 3-training-seed EGAL SP, EGAL front/rear-edge, MS-PPO v2 and MS-PPO v4 comparison; the header lists the exact arguments. |
| [`run_v84_equivgcn_fault_latent_compare.sh`](bash/run_v84_equivgcn_fault_latent_compare.sh) | Collect V8.4 fault-latent comparison data. |
| [`schedule_v11_egal_ablation_eval.sh`](bash/schedule_v11_egal_ablation_eval.sh) | Schedule V11 ablation evaluations across fault and terrain strata. |
| [`schedule_v11_egal_flattened_tcn_deep_fault_eval.sh`](bash/schedule_v11_egal_flattened_tcn_deep_fault_eval.sh) | Schedule matched flattened-TCN and deep-fault V11 evaluations. |
| [`schedule_v11_egal_flattened_tcn_mlp_fault_eval.sh`](bash/schedule_v11_egal_flattened_tcn_mlp_fault_eval.sh) | Schedule V11 flattened-TCN MLP-fault evaluation and latent plots. |
| [`schedule_v11_egal_parallel_ablations.sh`](bash/schedule_v11_egal_parallel_ablations.sh) | Launch V11 no-fault and shared-actor ablation training in parallel. |
| [`schedule_v11_strata_eval.sh`](bash/schedule_v11_strata_eval.sh) | Schedule V11 stratified joint and terrain evaluation. |
| [`schedule_v12_baselines_train_eval.sh`](bash/schedule_v12_baselines_train_eval.sh) | Coordinate V12 EGAL and DreamFLEX baseline training and evaluation. |
| [`train_v11_egal_ablation.sh`](bash/train_v11_egal_ablation.sh) | Parameterized trainer for V11 no-fault, shared-actor, TCN, paired-fault, and deep-fault variants. |
| [`train_v12_dreamflex_baseline.sh`](bash/train_v12_dreamflex_baseline.sh) | Train V12 DreamFLEX baseline. |
| [`train_v12_egal_baseline.sh`](bash/train_v12_egal_baseline.sh) | Train original V12 EGAL baseline. |

## Python plots

Run with `python archive/ablations/plots/<script>.py`, supplying the script’s required arguments. Plots read the existing evaluation data and generally write figures under `presentation/figs/` or the requested output directory.

| Script | Purpose |
| --- | --- |
| [`plot_v11_egal_actor_input_tsne.py`](plots/plot_v11_egal_actor_input_tsne.py) | Plot the 77D direct-branch input to EGAL's pooled action MLP. |
| [`plot_v11_egal_deep_fault_layers_tsne.py`](plots/plot_v11_egal_deep_fault_layers_tsne.py) | Plot the three fault-detection GCN stages for the deep-fault EGAL run. |
| [`plot_v11_egal_diagnostics.py`](plots/plot_v11_egal_diagnostics.py) | Plot v11 EGAL latent t-SNE and flat recovery traces from eval.py NPZ files. |
| [`plot_v11_egal_prepool_tsne.py`](plots/plot_v11_egal_prepool_tsne.py) | Compare pooled and node-preserving v11 EGAL graph representations. |
| [`plot_v11_flattened_vs_baseline_tsne.py`](plots/plot_v11_flattened_vs_baseline_tsne.py) | Matched pooled-graph t-SNE for V11 EGAL baseline and flattened TCN. |
| [`plot_v11_flattened_vs_v12_side_pooled_traces.py`](plots/plot_v11_flattened_vs_v12_side_pooled_traces.py) | Plot matched V11 flattened-TCN and V12 side-pooled flat fault rollouts. |
| [`plot_v11_joint_strata.py`](plots/plot_v11_joint_strata.py) | Plot v11 distance success by fault joint and terrain for each fault strength. |
| [`plot_v11_overall_success_bars.py`](plots/plot_v11_overall_success_bars.py) | Overall v11 distance success, pooled over terrain and faulty-joint strata. |
| [`plot_v11_terrain_errorbars.py`](plots/plot_v11_terrain_errorbars.py) | Plot the v11 rough-terrain success table as mean ± sample-SD dot plots. |
| [`plot_v11_v12_partial_fault_traces.py`](plots/plot_v11_v12_partial_fault_traces.py) | Compare v11 EGAL and v12 deep-fault flat recovery at two partial strengths. |
| [`plot_v12_deep_fault_side_pooled_precision_recall.py`](plots/plot_v12_deep_fault_side_pooled_precision_recall.py) | Compare matched V12 deep-fault fault-detection precision and recall. |
| [`plot_v12_deep_fault_side_pooled_traces.py`](plots/plot_v12_deep_fault_side_pooled_traces.py) | Plot matched deep-fault EGAL traces and side-pooled diagnostics. |
| [`plot_v12_egal_ablation_average_success.py`](plots/plot_v12_egal_ablation_average_success.py) | Average V12 Success across matched fault, terrain, and seed strata. |
| [`plot_v12_egal_deep_fault_velocity.py`](plots/plot_v12_egal_deep_fault_velocity.py) | Plot flat-ground velocity and fault predictions from a v12 EGAL trace. |
| [`plot_v12_five_model_strata_slide.py`](plots/plot_v12_five_model_strata_slide.py) | Plot matched V12 distance-success strata for the five comparison models. |
| [`plot_v12_flat_gcn4_tsne.py`](plots/plot_v12_flat_gcn4_tsne.py) | Plot FlatGCN4 faulted-node, flattened-graph, and actor-input t-SNE at complete and partial failure. |
| [`plot_v12_side_pooled_3stage_tsne.py`](plots/plot_v12_side_pooled_3stage_tsne.py) | Show three successive side-pooled graph representations, ending at 64D. |
| [`plot_v12_side_pooled_pipeline_tsne.py`](plots/plot_v12_side_pooled_pipeline_tsne.py) | Show the side-pooled actor representation at four successive stages. |
| [`plot_v12_sp_ms_critic_tsne.py`](plots/plot_v12_sp_ms_critic_tsne.py) | Compare the final 64D side-pooled latent of EGAL SP, ablation A (MS critic) and ablation B (orbit encoders + MS critic), with 5-NN joint accuracy and front/rear confusion. |

## Current comparison runs

The joint fault/strength and flattened-GCN jobs were already running when this archive was created. Their launchers are archived here; the running shell sessions and child jobs continue using the paths resolved at launch. The joint predictor diagnostic summary will be under `logs/evaluation/v12_egal_joint_fault_strength_diagnostics/`.

| Script | Purpose |
| --- | --- |
| [`run_v12_joint_strength_and_flat_gcn_train_eval.sh`](bash/run_v12_joint_strength_and_flat_gcn_train_eval.sh) | Train and evaluate joint fault/strength and flattened-GCN variants in parallel. |
| [`run_v12_joint_fault_strength_diagnostics.sh`](bash/run_v12_joint_fault_strength_diagnostics.sh) | Collect fixed-strength latent snapshots and summarize AP and deficit error after the joint fault/strength evaluation. |
