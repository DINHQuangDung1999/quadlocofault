#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled

status_file="$repo_dir/logs/scheduled/v12_dreamflex_baseline_eval.status"
runs_root="$repo_dir/logs/rsl_rl/v12/dreamflex_baseline"
if [[ ! -d "$runs_root" ]]; then
    echo "missing training run directory: $runs_root" > "$status_file"
    exit 1
fi
run_dir="$(find "$runs_root" -maxdepth 1 -type d -name '*_v12_dreamflex_baseline_4000_seed1' | sort | tail -1)"
checkpoint="$run_dir/model_3999.pt"
if [[ ! -s "$checkpoint" ]]; then
    echo "missing final checkpoint: $checkpoint" > "$status_file"
    exit 1
fi

output_dir="$repo_dir/logs/evaluation/v12_dreamflex_baseline_all_joint_terrain_strata_seeds0to4"
log_file="$repo_dir/logs/scheduled/v12_dreamflex_baseline_eval.log"
echo "running" > "$status_file"
if /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol rough --models FLEX \
    --flex_checkpoint "$checkpoint" \
    --flex_eval_task DreamFLEX-V12-Baseline-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 0.1 \
    --eval_seeds 0 1 2 3 4 --num_envs 300 \
    --rough_duration 20.0 --rough_command_vx 0.5 \
    --success_distance 3.75 --success_confirmation_time 0.5 \
    --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 \
    --stair_step_height_max 0.1 --flex_history_length 30 \
    --output_dir "$output_dir" --resume-eval > "$log_file" 2>&1; then
    echo "complete" > "$status_file"
else
    code=$?
    echo "failed (exit $code); see $log_file" > "$status_file"
    exit "$code"
fi
