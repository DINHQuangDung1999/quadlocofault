#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
status="logs/scheduled/v12_egal_fault_latent16.status"
exec 9>logs/scheduled/v12_egal_fault_latent16.lock
flock -n 9 || { echo "Fault latent run already active"; exit 1; }

echo "waiting for current v12 ablation evaluations" > "$status"
for previous in egal_deep_fault_gcn3_mlp64 egal_tcn_joint4_base8_flatten_mlp_fault; do
    previous_status="logs/scheduled/v12_${previous}.status"
    while [[ "$(cat "$previous_status" 2>/dev/null || true)" != complete ]]; do
        if [[ "$(cat "$previous_status" 2>/dev/null || true)" == *failed* ]]; then
            echo "previous evaluation failed: $previous" > "$status"
            exit 1
        fi
        if ! systemctl --user is-active --quiet quadlocofault-v12-egal-ablations-train-eval.service; then
            echo "previous evaluation stopped: $previous" > "$status"
            exit 1
        fi
        sleep 30
    done
done

task="EGAL-V12-FaultLatent16-MixedTerrain-Unitree-Go2-v0"
label="egal_fault_latent16"
train_log="logs/training/v12_${label}_4000_seed1.log"
eval_log="logs/scheduled/v12_${label}_eval.log"
output_dir="$repo_dir/logs/evaluation/v12_${label}_all_joint_terrain_strata_seeds0to4"
echo training > "$status"
if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/train.py \
    --headless --task "$task" --num_envs 4096 --seed 1 --max_iterations 4000 \
    --run_name "v12_${label}_4000_seed1" > "$train_log" 2>&1; then
    echo "training failed; see $train_log" > "$status"
    exit 1
fi

run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_v12_${label}_4000_seed1" | sort | tail -1)"
checkpoint="$repo_dir/$run_dir/model_3999.pt"
if [[ ! -s "$checkpoint" ]]; then
    echo "missing final checkpoint: $checkpoint" > "$status"
    exit 1
fi

echo evaluating > "$status"
if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol rough --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 0.1 \
    --eval_seeds 0 1 2 3 4 --num_envs 300 \
    --rough_duration 20.0 --rough_command_vx 0.5 \
    --success_distance 3.75 --success_confirmation_time 0.5 \
    --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 \
    --stair_step_height_max 0.1 \
    --output_dir "$output_dir" --resume-eval > "$eval_log" 2>&1; then
    echo "evaluation failed; see $eval_log" > "$status"
    exit 1
fi
echo complete > "$status"
