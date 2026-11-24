#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
exec 9>logs/scheduled/v12_egal_deep_motor_deficit.lock
flock -n 9 || { echo "V12 deep motor-deficit run already active"; exit 1; }

python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
task=EGAL-V12-DeepMotorDeficit-MixedTerrain-Unitree-Go2-v0
label=egal_deep_motor_deficit
status="logs/scheduled/v12_${label}.status"
run_name="v12_${label}_4000_seed1"
train_log="logs/training/${run_name}.log"
eval_log="logs/scheduled/v12_${label}_eval.log"
diagnostic_log="logs/scheduled/v12_${label}_diagnostics.log"
eval_dir="$repo_dir/logs/evaluation/v12_${label}_all_joint_terrain_strata_seeds0to4"
diagnostic_dir="$repo_dir/logs/evaluation/v12_${label}_diagnostics"

echo preflight > "$status"
if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
    --headless --task "$task" --num_envs 32 --seed 1 --max_iterations 1 \
    --run_name "v12_${label}_preflight" > "logs/training/v12_${label}_preflight.log" 2>&1; then
    echo "preflight failed; see logs/training/v12_${label}_preflight.log" > "$status"
    exit 1
fi

echo training > "$status"
if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
    --headless --task "$task" --num_envs 4096 --seed 1 --max_iterations 4000 \
    --run_name "$run_name" > "$train_log" 2>&1; then
    echo "training failed; see $train_log" > "$status"
    exit 1
fi
run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_${run_name}" | sort | tail -1)"
checkpoint="$repo_dir/$run_dir/model_3999.pt"
if [[ ! -s "$checkpoint" ]]; then
    echo "missing final checkpoint: $checkpoint" > "$status"
    exit 1
fi

echo evaluating > "$status"
if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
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
    --output_dir "$eval_dir" --resume-eval > "$eval_log" 2>&1; then
    echo "evaluation failed; see $eval_log" > "$status"
    exit 1
fi

echo diagnosing > "$status"
mkdir -p "$diagnostic_dir"
for coefficient in 0.0 0.1 0.3 0.9; do
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol latent --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
            FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
            FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients "$coefficient" --eval_seeds 0 \
        --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
        --output_dir "$diagnostic_dir" >> "$diagnostic_log" 2>&1; then
        echo "latent diagnostics failed; see $diagnostic_log" > "$status"
        exit 1
    fi
done
"$python_bin" archive/offline/python/summarize_v12_egal_motor_deficit.py \
    --output_dir "$diagnostic_dir" \
    --checkpoint-fragment /v12/egal_deep_motor_deficit/ >> "$diagnostic_log" 2>&1

for coefficient in 0.0 0.1 0.3; do
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol flat --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joint FL_calf_joint --fault_coefficients "$coefficient" --eval_seeds 0 \
        --num_envs 32 --plot_env_id 0 --flat_duration 10.0 --fault_time 3.0 \
        --output_dir "$diagnostic_dir" >> "$diagnostic_log" 2>&1; then
        echo "response diagnostics failed; see $diagnostic_log" > "$status"
        exit 1
    fi
done
"$python_bin" archive/offline/python/summarize_v12_egal_motor_deficit_response.py \
    --output_dir "$diagnostic_dir" >> "$diagnostic_log" 2>&1
echo complete > "$status"
