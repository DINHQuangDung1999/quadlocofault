#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled
status_file="$repo_dir/logs/scheduled/v11_egal_ablation_eval.status"
exec 9>"$repo_dir/logs/scheduled/v11_egal_ablation_eval.lock"
flock -n 9 || { echo "Another v11 EGAL ablation evaluator is active."; exit 1; }

echo "waiting for NoFault and Shared Actor training services" > "$status_file"
while systemctl --user is-active --quiet quadlocofault-v11-egal-no-fault.service ||
      systemctl --user is-active --quiet quadlocofault-v11-egal-shared-actor.service; do
    sleep 30
done

tcn_checkpoint="$repo_dir/logs/rsl_rl/v11/egal_tcn_pregraph/2026-11-06_08-47-43_v11_egal_tcn_pregraph_4000_seed1/model_3999.pt"
nofault_run="$(find "$repo_dir/logs/rsl_rl/v11/egal_no_fault" -maxdepth 1 -type d -name '*_v11_egal_no_fault_4000_seed1' | sort | tail -1)"
nofault_checkpoint="$nofault_run/model_3999.pt"
for checkpoint in "$tcn_checkpoint" "$nofault_checkpoint"; do
    if [[ ! -s "$checkpoint" ]]; then
        echo "missing final checkpoint: $checkpoint" > "$status_file"
        exit 1
    fi
done

evaluate_variant() {
    local label="$1"
    local task="$2"
    local checkpoint="$3"
    local output_dir="$repo_dir/logs/evaluation/v11_egal_${label}_all_joint_terrain_strata_seeds0to4"
    local log_file="$repo_dir/logs/scheduled/v11_egal_${label}_eval.log"
    local variant_status="$repo_dir/logs/scheduled/v11_egal_${label}_eval.status"
    echo "running" > "$variant_status"
    if /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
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
        --output_dir "$output_dir" --resume-eval > "$log_file" 2>&1; then
        echo "complete" > "$variant_status"
    else
        local code=$?
        echo "failed (exit $code); see $log_file" > "$variant_status"
        exit "$code"
    fi
}

echo "running TCN pre-graph and NoFault evaluations in parallel" > "$status_file"
evaluate_variant tcn_pregraph \
    EGAL-V11-TCNPreGraph-MixedTerrain-Unitree-Go2-v0 "$tcn_checkpoint" &
tcn_pid=$!
evaluate_variant no_fault \
    EGAL-V11-NoFault-MixedTerrain-Unitree-Go2-v0 "$nofault_checkpoint" &
nofault_pid=$!
result=0
wait "$tcn_pid" || result=1
wait "$nofault_pid" || result=1
if [[ "$result" -ne 0 ]]; then
    echo "one or both evaluations failed; see variant status files" > "$status_file"
    exit 1
fi
echo "complete: TCN pre-graph and NoFault" > "$status_file"
