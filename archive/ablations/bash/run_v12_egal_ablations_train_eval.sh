#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
exec 9>logs/scheduled/v12_egal_ablations.lock
flock -n 9 || { echo "V12 EGAL ablations already running"; exit 1; }

run_variant() {
    local label="$1" task="$2"
    local status="logs/scheduled/v12_${label}.status"
    local train_log="logs/training/v12_${label}_4000_seed1.log"
    local eval_log="logs/scheduled/v12_${label}_eval.log"
    local output_dir="logs/evaluation/v12_${label}_all_joint_terrain_strata_seeds0to4"
    echo "training" > "$status"
    if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/train.py \
        --headless --task "$task" --num_envs 4096 --seed 1 --max_iterations 4000 \
        --run_name "v12_${label}_4000_seed1" > "$train_log" 2>&1; then
        echo "training failed; see $train_log" > "$status"
        return 1
    fi
    local run_dir checkpoint
    run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_v12_${label}_4000_seed1" | sort | tail -1)"
    checkpoint="$run_dir/model_3999.pt"
    if [[ ! -s "$checkpoint" ]]; then
        echo "missing final checkpoint: $checkpoint" > "$status"
        return 1
    fi
    echo "evaluating" > "$status"
    if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol rough --models EquivGCN \
        --equivgcn_checkpoint "$repo_dir/$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
            FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
            FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients 0.0 0.1 \
        --eval_seeds 0 1 2 3 4 --num_envs 300 \
        --rough_duration 20.0 --rough_command_vx 0.5 \
        --success_distance 3.75 --success_confirmation_time 0.5 \
        --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 \
        --stair_step_height_max 0.1 \
        --output_dir "$repo_dir/$output_dir" --resume-eval > "$eval_log" 2>&1; then
        echo "evaluation failed; see $eval_log" > "$status"
        return 1
    fi
    echo "complete" > "$status"
}

echo "running" > logs/scheduled/v12_egal_ablations.status
run_variant egal_deep_fault_gcn3_mlp64 EGAL-V12-DeepFault-MixedTerrain-Unitree-Go2-v0 &
deep_pid=$!
run_variant egal_tcn_joint4_base8_flatten_mlp_fault EGAL-V12-FlattenedTCNMLPFault-MixedTerrain-Unitree-Go2-v0 &
tcn_pid=$!
deep_result=0
tcn_result=0
wait "$deep_pid" || deep_result=1
wait "$tcn_pid" || tcn_result=1
if (( deep_result || tcn_result )); then
    echo "failed; see per-model status files" > logs/scheduled/v12_egal_ablations.status
    exit 1
fi
echo "complete" > logs/scheduled/v12_egal_ablations.status
