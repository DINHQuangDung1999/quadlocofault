#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/training
exec bash archive/ablations/bash/train_v11_egal_ablation.sh shared_actor > logs/training/v11_egal_shared_actor_4000_seed1.log 2>&1
