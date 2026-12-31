#!/usr/bin/env bash
# Evaluate the EGAL SP front/rear-edge checkpoints with the standard V12 rough
# protocol (12 faulted joints x 6 terrains, alpha 0.0 and 0.1, 300 robots per
# cell, eval seed 0), then compare against reference_eval/.
#
# Usage, from anywhere:
#   bash checkpoints/v12_egal_sp_front_rear_edges/evaluate.sh [TRAIN_SEED ...]   # default: 1 2 3
#
# Environment overrides:
#   PYTHON_BIN   python with Isaac Lab installed (default: python on PATH)
#   EVAL_SEED    evaluation seed (default 0, the seed of reference_eval/)
#   PARALLEL=0   run the seeds one after another instead of in parallel
#
# Writes logs/evaluation/egal_frontrear_reproduce_train_seed<S>_eval_seed<E>/ and
# logs/evaluation/egal_frontrear_reproduce_train_seed<S>_eval_seed<E>.log.
# Re-running resumes an interrupted evaluation (--resume-eval).
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$here/../.." && pwd)"
cd "$repo_dir"
python_bin=${PYTHON_BIN:-python}
eval_seed=${EVAL_SEED:-0}
task=EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0
seeds=("${@:-1 2 3}")
read -r -a seeds <<< "${seeds[*]}"
mkdir -p logs/evaluation

evaluate() {
    local seed=$1
    local checkpoint="$here/train_seed${seed}/model_3999.pt"
    local out="$repo_dir/logs/evaluation/egal_frontrear_reproduce_train_seed${seed}_eval_seed${eval_seed}"
    if [[ ! -s "$checkpoint" ]] || head -c 200 "$checkpoint" | grep -q "git-lfs"; then
        echo "train_seed$seed: $checkpoint is missing or an LFS pointer; run 'git lfs pull'." >&2
        return 1
    fi
    echo "train_seed$seed -> $out"
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py --headless --protocol rough --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
                       FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
                       FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients 0.0 0.1 --eval_seeds "$eval_seed" --num_envs 300 \
        --rough_duration 20.0 --rough_command_vx 0.5 --success_distance 3.75 --success_confirmation_time 0.5 \
        --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 --stair_step_height_max 0.1 \
        --output_dir "$out" --resume-eval > "$out.log" 2>&1
}

status=0
if [[ "${PARALLEL:-1}" == 0 ]]; then
    for seed in "${seeds[@]}"; do evaluate "$seed" || status=1; done
else
    pids=()
    for seed in "${seeds[@]}"; do
        evaluate "$seed" &
        pids+=($!)
        sleep 30  # stagger Isaac Sim start-up
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
fi

"$python_bin" "$here/compare.py" --eval-seed "$eval_seed" "${seeds[@]}" || status=1
exit $status
