#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
checkpoint="$repo_dir/logs/rsl_rl/v11/egal_paired_fault_head/2026-11-07_13-26-19_v11_egal_paired_fault_4000_seed1/model_3999.pt"
output_dir="$repo_dir/logs/evaluation/v11_egal_paired_fault_tsne"
mkdir -p "$output_dir" logs/scheduled
export MPLCONFIGDIR="$output_dir/matplotlib_cache"

"$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol latent --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" \
    --equivgcn_eval_task EGAL-V11-PairedFault-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 --eval_seeds 0 \
    --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
    --output_dir "$output_dir"

"$python_bin" archive/ablations/plots/plot_v11_egal_prepool_tsne.py \
    --output_dir "$output_dir" --prefix v11_egal_paired_fault
