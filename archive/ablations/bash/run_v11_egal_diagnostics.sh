#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
checkpoint="$repo_dir/logs/rsl_rl/v11/bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive/2026-11-03_00-39-01_v11_bilateral_vhip_complete_left_l2_height2_link1_positive_4000_seed1/model_3999.pt"
task=EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0
output_dir="$repo_dir/logs/evaluation/v11_egal_diagnostics"
mkdir -p "$output_dir"
export MPLCONFIGDIR="$output_dir/matplotlib_cache"

"$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol latent --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 --eval_seeds 0 \
    --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
    --output_dir "$output_dir"

"$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol flat --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
    --fault_joint FL_calf_joint --fault_coefficients 0.0 --eval_seeds 0 \
    --num_envs 32 --plot_env_id 0 --flat_duration 10.0 --fault_time 3.0 \
    --output_dir "$output_dir"

"$python_bin" archive/ablations/plots/plot_v11_egal_diagnostics.py --output_dir "$output_dir"
