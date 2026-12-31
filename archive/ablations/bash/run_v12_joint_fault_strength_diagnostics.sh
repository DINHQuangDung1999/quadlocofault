#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
status=logs/scheduled/v12_egal_joint_fault_strength.status
run_dir="$(find logs/rsl_rl/v12/egal_joint_fault_strength -maxdepth 1 -type d -name '*_v12_egal_joint_fault_strength_4000_seed1' | sort | tail -1)"
checkpoint="$repo_dir/$run_dir/model_3999.pt"
diagnostic_dir="$repo_dir/logs/evaluation/v12_egal_joint_fault_strength_diagnostics"
log=logs/scheduled/v12_egal_joint_fault_strength_diagnostics.log

while [[ "$(cat "$status")" == training || "$(cat "$status")" == evaluating ]]; do
    sleep 60
done
[[ "$(cat "$status")" == complete && -s "$checkpoint" ]] || {
    echo "Joint fault/strength training or evaluation did not complete" >&2
    exit 1
}

mkdir -p "$diagnostic_dir"
for coefficient in 0.0 0.1 0.3 0.9; do
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol latent --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" \
        --equivgcn_eval_task EGAL-V12-JointFaultStrength-MixedTerrain-Unitree-Go2-v0 \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
            FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
            FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients "$coefficient" --eval_seeds 0 \
        --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
        --output_dir "$diagnostic_dir" >> "$log" 2>&1
done
"$python_bin" archive/offline/python/summarize_v12_joint_fault_strength.py \
    --output_dir "$diagnostic_dir" >> "$log" 2>&1
