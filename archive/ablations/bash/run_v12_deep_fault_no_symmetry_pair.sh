#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training
exec 9>logs/scheduled/v12_deep_fault_no_symmetry_pair.lock
flock -n 9 || { echo "No-symmetry pair already active"; exit 1; }

python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
status=logs/scheduled/v12_deep_fault_no_symmetry_pair.status

for split in left both; do
    if [[ "$split" == left ]]; then
        task=EGAL-V12-NoSym-LeftFaults-MixedTerrain-Unitree-Go2-v0
    else
        task=EGAL-V12-NoSym-BothFaults-MixedTerrain-Unitree-Go2-v0
    fi
    name="v12_egal_deep_fault_no_sym_${split}_4000_seed1"
    echo "training $split" > "$status"
    "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py \
        --headless --task "$task" --num_envs 4096 --seed 1 \
        --max_iterations 4000 --run_name "$name" \
        > "logs/training/${name}.log" 2>&1 || {
            echo "training $split failed; see logs/training/${name}.log" > "$status"
            exit 1
        }
    run_dir="$(find "logs/rsl_rl/v12/egal_deep_fault_no_sym_${split}_faults" -maxdepth 1 -type d -name "*_${name}" | sort | tail -1)"
    checkpoint="$repo_dir/$run_dir/model_3999.pt"
    [[ -s "$checkpoint" ]] || { echo "missing $checkpoint" > "$status"; exit 1; }

    echo "evaluating $split" > "$status"
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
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
        --output_dir "$repo_dir/logs/evaluation/v12_egal_deep_fault_no_sym_${split}_all_joint_terrain_strata_seeds0to4" \
        --resume-eval > "logs/scheduled/v12_deep_fault_no_sym_${split}_eval.log" 2>&1 || {
            echo "evaluation $split failed; see logs/scheduled/v12_deep_fault_no_sym_${split}_eval.log" > "$status"
            exit 1
        }
done

echo complete > "$status"
