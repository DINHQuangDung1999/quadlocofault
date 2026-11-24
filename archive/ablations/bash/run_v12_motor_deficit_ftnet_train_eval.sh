#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
exec 9>logs/scheduled/v12_motor_deficit_ftnet.lock
flock -n 9 || { echo "V12 motor-deficit/FT-Net pipeline already active"; exit 1; }
status=logs/scheduled/v12_motor_deficit_ftnet.status
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python

train_variant() {
    local label="$1" task="$2"
    local run_name="v12_${label}_4000_seed1"
    local train_log="logs/training/${run_name}.log"
    local variant_status="logs/scheduled/v12_${label}.status"
    echo training > "$variant_status"
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
        --headless --task "$task" --num_envs 4096 --seed 1 --max_iterations 4000 \
        --run_name "$run_name" > "$train_log" 2>&1; then
        echo "training failed; see $train_log" > "$variant_status"
        return 1
    fi
    echo trained > "$variant_status"
}

eval_variant() {
    local label="$1" task="$2" model="$3"
    local variant_status="logs/scheduled/v12_${label}.status"
    local run_dir checkpoint output_dir eval_log model_arg task_arg
    run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_v12_${label}_4000_seed1" | sort | tail -1)"
    checkpoint="$repo_dir/$run_dir/model_3999.pt"
    if [[ ! -s "$checkpoint" ]]; then
        echo "missing final checkpoint: $checkpoint" > "$variant_status"
        return 1
    fi
    output_dir="$repo_dir/logs/evaluation/v12_${label}_all_joint_terrain_strata_seeds0to4"
    eval_log="logs/scheduled/v12_${label}_eval.log"
    if [[ "$model" == EquivGCN ]]; then
        model_arg=--equivgcn_checkpoint
        task_arg=--equivgcn_eval_task
    else
        model_arg=--ftnet_checkpoint
        task_arg=--ftnet_eval_task
    fi
    echo evaluating > "$variant_status"
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol rough --models "$model" \
        "$model_arg" "$checkpoint" "$task_arg" "$task" \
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
        echo "evaluation failed; see $eval_log" > "$variant_status"
        return 1
    fi
    echo evaluated > "$variant_status"
}

diagnose_deficit() {
    local label=egal_motor_deficit
    local task=EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0
    local variant_status="logs/scheduled/v12_${label}.status"
    local output_dir="$repo_dir/logs/evaluation/v12_${label}_diagnostics"
    local diag_log="logs/scheduled/v12_${label}_diagnostics.log"
    local run_dir checkpoint
    run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_v12_${label}_4000_seed1" | sort | tail -1)"
    checkpoint="$repo_dir/$run_dir/model_3999.pt"
    echo diagnosing > "$variant_status"
    mkdir -p "$output_dir"
    for coefficient in 0.0 0.1 0.3 0.9; do
        if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
            --headless --protocol latent --models EquivGCN \
            --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
            --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
                FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
                FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
            --batch_fault_joints --fault_coefficients "$coefficient" --eval_seeds 0 \
            --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
            --output_dir "$output_dir" >> "$diag_log" 2>&1; then
            echo "diagnostics failed; see $diag_log" > "$variant_status"
            return 1
        fi
    done
    if ! "$python_bin" archive/offline/python/summarize_v12_egal_motor_deficit.py \
        --output_dir "$output_dir" >> "$diag_log" 2>&1; then
        echo "diagnostics summary failed; see $diag_log" > "$variant_status"
        return 1
    fi
    echo complete > "$variant_status"
}

echo "preflight" > "$status"
for entry in \
    "egal_motor_deficit EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0" \
    "ftnet_baseline FTNet-V12-Baseline-MixedTerrain-Unitree-Go2-v0"; do
    read -r label task <<< "$entry"
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
        --headless --task "$task" --num_envs 32 --seed 1 --max_iterations 1 \
        --run_name "v12_${label}_preflight" > "logs/training/v12_${label}_preflight.log" 2>&1; then
        echo "preflight failed for $label; see logs/training/v12_${label}_preflight.log" > "$status"
        exit 1
    fi
done

echo training > "$status"
train_variant egal_motor_deficit EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0 &
egal_pid=$!
train_variant ftnet_baseline FTNet-V12-Baseline-MixedTerrain-Unitree-Go2-v0 &
ftnet_pid=$!
egal_result=0
ftnet_result=0
wait "$egal_pid" || egal_result=1
wait "$ftnet_pid" || ftnet_result=1
if (( egal_result || ftnet_result )); then
    echo "training failed; see per-model status" > "$status"
    exit 1
fi

echo evaluating > "$status"
eval_variant egal_motor_deficit EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0 EquivGCN &
egal_pid=$!
eval_variant ftnet_baseline FTNet-V12-Baseline-MixedTerrain-Unitree-Go2-v0 FTNet &
ftnet_pid=$!
egal_result=0
ftnet_result=0
wait "$egal_pid" || egal_result=1
wait "$ftnet_pid" || ftnet_result=1
if (( egal_result || ftnet_result )); then
    echo "evaluation failed; see per-model status" > "$status"
    exit 1
fi

echo diagnosing > "$status"
if ! diagnose_deficit; then
    echo "deficit diagnostics failed" > "$status"
    exit 1
fi
echo complete > "$status"
echo complete > logs/scheduled/v12_ftnet_baseline.status
