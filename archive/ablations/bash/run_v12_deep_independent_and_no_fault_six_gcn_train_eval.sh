#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
exec 9>logs/scheduled/v12_deep_independent_and_no_fault_six_gcn.lock
flock -n 9 || { echo 'These V12 experiments are already active'; exit 1; }
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python

run_variant() {
  local label="$1" task="$2"
  local status="logs/scheduled/v12_${label}.status"
  local run_name="v12_${label}_4000_seed1"
  local train_log="logs/training/${run_name}.log"
  local eval_log="logs/scheduled/v12_${label}_eval.log"
  local eval_dir="$repo_dir/logs/evaluation/v12_${label}_all_joint_terrain_strata_seeds0to4"
  local run_dir checkpoint

  echo preflight > "$status"
  if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
      --headless --task "$task" --num_envs 32 --seed 1 --max_iterations 1 \
      --run_name "v12_${label}_preflight" > "logs/training/v12_${label}_preflight.log" 2>&1; then
    echo "preflight failed; see logs/training/v12_${label}_preflight.log" > "$status"
    return 1
  fi

  run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_${run_name}" 2>/dev/null | sort | tail -1 || true)"
  checkpoint="${run_dir:+$repo_dir/$run_dir/model_3999.pt}"
  if [[ ! -s "$checkpoint" ]]; then
    echo training > "$status"
    if ! "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
        --headless --task "$task" --num_envs 4096 --seed 1 --max_iterations 4000 \
        --run_name "$run_name" > "$train_log" 2>&1; then
      echo "training failed; see $train_log" > "$status"
      return 1
    fi
    run_dir="$(find "logs/rsl_rl/v12/$label" -maxdepth 1 -type d -name "*_${run_name}" | sort | tail -1)"
    checkpoint="$repo_dir/$run_dir/model_3999.pt"
  fi
  if [[ ! -s "$checkpoint" ]]; then
    echo "missing final checkpoint: $checkpoint" > "$status"
    return 1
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
    return 1
  fi
  echo complete > "$status"
}

run_variant egal_deep_fault_independent_joint_actor EGAL-V12-DeepFault-IndependentJoint-MixedTerrain-Unitree-Go2-v0
run_variant egal_no_fault_six_gcn EGAL-V12-NoFault-SixGCN-MixedTerrain-Unitree-Go2-v0
