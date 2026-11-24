#!/usr/bin/env bash
# Prepared v11 ablation launcher. Run one named variant after reviewing its architecture.
set -euo pipefail

variant="${1:?Usage: bash archive/ablations/bash/train_v11_egal_ablation.sh no_fault|shared_actor|tcn_pregraph|paired_fault|tcn_joint4_base8|tcn_joint4_base8_flatten|tcn_joint4_base8_flatten_mlp_fault|deep_fault}"
case "$variant" in
    no_fault) task=EGAL-V11-NoFault-MixedTerrain-Unitree-Go2-v0 ;;
    shared_actor) task=EGAL-V11-SharedActor-MixedTerrain-Unitree-Go2-v0 ;;
    tcn_pregraph) task=EGAL-V11-TCNPreGraph-MixedTerrain-Unitree-Go2-v0 ;;
    paired_fault) task=EGAL-V11-PairedFault-MixedTerrain-Unitree-Go2-v0 ;;
    tcn_joint4_base8) task=EGAL-V11-TinyTCN-MixedTerrain-Unitree-Go2-v0 ;;
    tcn_joint4_base8_flatten) task=EGAL-V11-FlattenedTCN-MixedTerrain-Unitree-Go2-v0 ;;
    tcn_joint4_base8_flatten_mlp_fault) task=EGAL-V11-FlattenedTCNMLPFault-MixedTerrain-Unitree-Go2-v0 ;;
    deep_fault) task=EGAL-V11-DeepFault-MixedTerrain-Unitree-Go2-v0 ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
exec /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u \
    scripts/quadlocofault_rsl_rl/train.py \
    --headless --task "$task" --num_envs 4096 --seed 1 \
    --max_iterations 4000 --run_name "v11_egal_${variant}_4000_seed1"
