#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
exec /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u \
    scripts/quadlocofault_rsl_rl/train.py \
    --headless --task DreamFLEX-V12-Baseline-MixedTerrain-Unitree-Go2-v0 \
    --num_envs 4096 --seed 1 --max_iterations 4000 \
    --run_name v12_dreamflex_baseline_4000_seed1
