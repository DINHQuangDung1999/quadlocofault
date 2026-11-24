#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/training
training_log="$repo_dir/logs/training/v11_egal_tcn_joint4_base8_20iter.log"
memory_log="$repo_dir/logs/training/v11_egal_tcn_joint4_base8_20iter_gpu_mib.csv"
printf 'unix_time,gpu_memory_used_mib\n' > "$memory_log"
(
    while true; do
        printf '%s,' "$(date +%s)" >> "$memory_log"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 >> "$memory_log"
        sleep 1
    done
) &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

/home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u \
    scripts/quadlocofault_rsl_rl/train.py \
    --headless --task EGAL-V11-TinyTCN-MixedTerrain-Unitree-Go2-v0 \
    --num_envs 4096 --seed 1 --max_iterations 20 \
    --run_name v11_egal_tcn_joint4_base8_20iter_seed1 \
    > "$training_log" 2>&1
