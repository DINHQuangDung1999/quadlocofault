#!/usr/bin/env bash
# Train one V12 task on several training seeds in parallel, then run the
# standard V12 rough evaluation (12 joints x 6 terrains, alpha 0.0 and 0.1,
# 300 envs) on each final checkpoint.
#
# Usage (from anywhere):
#   bash archive/ablations/bash/run_v12_train_eval_seeds.sh TASK EXPERIMENT NAME SEED [SEED ...]
#
#   TASK        gym task id, e.g. MSPPO-V2-V12-MixedTerrain-Unitree-Go2-v0
#   EXPERIMENT  runner experiment folder under logs/rsl_rl/v12/, e.g. msppo_v2
#   NAME        short model name; run name is v12_<NAME>_4000_seed<S> and the
#               evaluation goes to logs/evaluation/v12_<NAME>_train_seed<S>_all_joint_terrain_strata_seed<E>
#   SEED        training seeds
#
# Environment overrides:
#   EVAL_SEED=0        evaluation seed (one seed varies results by <1%)
#   SKIP_TRAIN=1       only evaluate existing logs/rsl_rl/v12/<EXPERIMENT>/*_v12_<NAME>_4000_seed<S>/model_3999.pt
#   STAGGER_S=45       delay between parallel launches
#   PYTHON_BIN=...     Isaac Lab python
#
# Runs used for the 3-training-seed comparison (seed 1 of each model was
# trained by its original launcher; its eval-seed-0 rows come from the
# *_seeds0to4 or *_seed0 evaluation folders):
#   EGAL SP          EGAL-V12-DeepFault-SidePooled-MixedTerrain-Unitree-Go2-v0               egal_deep_fault_side_pooled  egal_deep_fault_side_pooled  2 3
#   EGAL front/rear  EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0 egal_sp_front_rear_edges     egal_sp_front_rear_edges     1 2 3
#   MS-PPO v2        MSPPO-V2-V12-MixedTerrain-Unitree-Go2-v0                                msppo_v2                     msppo_v2                     2 3
#   MS-PPO v4        MSPPO-V4-V12-MixedTerrain-Unitree-Go2-v0                                msppo_v4                     msppo_v4                     2 3
# The original EGAL SP seed 2/3 evaluations were written to v12_egal_sp_train_seed<S>_...;
# rerunning with NAME=egal_deep_fault_side_pooled writes v12_egal_deep_fault_side_pooled_train_seed<S>_...
# The front/rear seed 1 evaluation was written to v12_egal_sp_front_rear_edges_all_joint_terrain_strata_seed0.
set -uo pipefail

if (( $# < 4 )); then
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
task=$1 experiment=$2 name=$3
shift 3

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=${PYTHON_BIN:-/home/qdinh/miniconda3/envs/env_isaaclab/bin/python}
eval_seed=${EVAL_SEED:-0}
mkdir -p logs/training logs/scheduled

run_seed() {
    local seed=$1
    local run_name="v12_${name}_4000_seed${seed}"
    local eval_log="logs/scheduled/${run_name}_eval.log"
    if [[ -z "${SKIP_TRAIN:-}" ]]; then
        "$python_bin" -u scripts/quadlocofault_rsl_rl/train.py --headless --task "$task" \
            --num_envs 4096 --seed "$seed" --max_iterations 4000 --run_name "$run_name" \
            > "logs/training/${run_name}.log" 2>&1
    fi
    local checkpoint
    checkpoint=$(ls "$repo_dir"/logs/rsl_rl/v12/"$experiment"/*_"${run_name}"/model_3999.pt 2>/dev/null | tail -1)
    if [[ ! -s "$checkpoint" ]]; then
        echo "$run_name: missing model_3999.pt; see logs/training/${run_name}.log" | tee "$eval_log"
        return 1
    fi
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py --headless --protocol rough --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
                       FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
                       FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients 0.0 0.1 --eval_seeds "$eval_seed" --num_envs 300 \
        --rough_duration 20.0 --rough_command_vx 0.5 --success_distance 3.75 --success_confirmation_time 0.5 \
        --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 --stair_step_height_max 0.1 \
        --output_dir "$repo_dir/logs/evaluation/v12_${name}_train_seed${seed}_all_joint_terrain_strata_seed${eval_seed}" \
        --resume-eval > "$eval_log" 2>&1
}

pids=()
for seed in "$@"; do
    run_seed "$seed" &
    pids+=($!)
    [[ "$seed" != "${*: -1}" ]] && sleep "${STAGGER_S:-45}"
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
