#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"

equiv_run="$repo_dir/logs/rsl_rl/v11/bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive/2026-11-03_00-39-01_v11_bilateral_vhip_complete_left_l2_height2_link1_positive_4000_seed1"
output_dir="$repo_dir/logs/evaluation/v11_all_joint_terrain_strata_seeds0to4"
status_file="$repo_dir/logs/scheduled/v11_strata_eval.status"
eval_log="$repo_dir/logs/scheduled/v11_strata_eval_run.log"

mkdir -p "$repo_dir/logs/scheduled"
exec 9>"$repo_dir/logs/scheduled/v11_strata_eval.lock"
flock -n 9 || { echo "Another v11 evaluation scheduler is active."; exit 1; }

echo "waiting for training" > "$status_file"
while :; do
    ftnet_state="$(systemctl --user show -p ActiveState --value quadlocofault-v11-ftnet-fresh.service)"
    flex_state="$(systemctl --user show -p ActiveState --value quadlocofault-v11-dreamflex-fresh.service)"
    if [[ "$ftnet_state" != active && "$ftnet_state" != activating && "$flex_state" != active && "$flex_state" != activating ]]; then
        break
    fi
    sleep 30
done

ftnet_run="$(find "$repo_dir/logs/rsl_rl/v11/ftnet_bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive" -maxdepth 1 -type d -name '*_v11_ftnet_all_joint_faults_fresh_seed1' | sort | tail -1)"
flex_run="$(find "$repo_dir/logs/rsl_rl/v11/dreamflex_bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive" -maxdepth 1 -type d -name '*_v11_dreamflex_all_joint_faults_fresh_seed1' | sort | tail -1)"
if [[ -z "$ftnet_run" || -z "$flex_run" ]]; then
    echo "missing fresh training run directory" | tee "$status_file"
    exit 1
fi

for checkpoint in "$ftnet_run/model_3999.pt" "$flex_run/model_3999.pt" "$equiv_run/model_3999.pt"; do
    if [[ ! -s "$checkpoint" ]]; then
        printf 'missing final checkpoint: %s\n' "$checkpoint" | tee "$status_file"
        exit 1
    fi
done

echo "running evaluation" > "$status_file"
if /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless \
    --protocol rough \
    --models EquivGCN FTNet FLEX \
    --equivgcn_checkpoint "$equiv_run/model_3999.pt" \
    --ftnet_checkpoint "$ftnet_run/model_3999.pt" \
    --flex_checkpoint "$flex_run/model_3999.pt" \
    --equivgcn_eval_task EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0 \
    --ftnet_eval_task FTNet-V11-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0 \
    --flex_eval_task DreamFLEX-V11-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints \
    --fault_coefficients 0.0 0.1 \
    --eval_seeds 0 1 2 3 4 \
    --num_envs 300 \
    --rough_duration 20.0 \
    --rough_command_vx 0.5 \
    --success_distance 3.75 \
    --success_confirmation_time 0.5 \
    --terrain_difficulty_min 1.0 \
    --terrain_difficulty_max 1.0 \
    --stair_step_height_max 0.1 \
    --flex_history_length 30 \
    --output_dir "$output_dir" \
    --resume-eval \
    > "$eval_log" 2>&1; then
    echo "complete" > "$status_file"
else
    code=$?
    echo "evaluation failed (exit $code); see $eval_log" > "$status_file"
    exit "$code"
fi
