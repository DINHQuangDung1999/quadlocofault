#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
status=logs/scheduled/v12_egal_motor_deficit_response.status
echo waiting > "$status"
while [[ "$(cat logs/scheduled/v12_egal_motor_deficit.status 2>/dev/null || true)" != complete ]]; do
    state="$(cat logs/scheduled/v12_egal_motor_deficit.status 2>/dev/null || true)"
    if [[ "$state" == *failed* ]]; then
        echo "upstream failed: $state" > "$status"
        exit 1
    fi
    if ! systemctl --user is-active --quiet quadlocofault-v12-motor-deficit-ftnet-train-eval.service; then
        echo "upstream pipeline stopped before completion" > "$status"
        exit 1
    fi
    sleep 30
done

python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
output_dir="$repo_dir/logs/evaluation/v12_egal_motor_deficit_diagnostics"
run_dir="$(find logs/rsl_rl/v12/egal_motor_deficit -maxdepth 1 -type d -name '*_v12_egal_motor_deficit_4000_seed1' | sort | tail -1)"
checkpoint="$repo_dir/$run_dir/model_3999.pt"
echo running > "$status"
for coefficient in 0.0 0.1 0.3; do
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol flat --models EquivGCN \
        --equivgcn_checkpoint "$checkpoint" \
        --equivgcn_eval_task EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0 \
        --fault_joint FL_calf_joint --fault_coefficients "$coefficient" --eval_seeds 0 \
        --num_envs 32 --plot_env_id 0 --flat_duration 10.0 --fault_time 3.0 \
        --output_dir "$output_dir"
done
"$python_bin" archive/offline/python/summarize_v12_egal_motor_deficit_response.py --output_dir "$output_dir"
echo complete > "$status"
