#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
checkpoint="$repo_dir/logs/rsl_rl/v12/egal_baseline/2026-11-10_04-04-41_v12_egal_baseline_4000_seed1/model_3999.pt"
task=EGAL-V12-Baseline-MixedTerrain-Unitree-Go2-v0
output_dir="$repo_dir/logs/evaluation/v12_egal_baseline_fault_diagnostics"
export MPLCONFIGDIR="$output_dir/matplotlib_cache"

"$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol flat --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
    --fault_joint FL_calf_joint --fault_coefficients 0.0 --eval_seeds 0 \
    --num_envs 32 --plot_env_id 0 --flat_duration 10.0 --fault_time 3.0 \
    --output_dir "$output_dir"

"$python_bin" archive/ablations/plots/plot_v11_egal_prepool_tsne.py \
    --output_dir "$output_dir" --prefix v12_egal_baseline
"$python_bin" archive/ablations/plots/plot_v11_egal_prepool_tsne.py \
    --output_dir "$output_dir" --prefix v12_egal_baseline --pooled-only
"$python_bin" archive/ablations/plots/plot_v12_egal_deep_fault_velocity.py \
    --output_dir "$output_dir" --prefix v12_egal_baseline \
    --checkpoint-fragment /v12/egal_baseline/
