#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
checkpoint="$repo_dir/logs/rsl_rl/unitree_go2_rough_equiv_gcn/2026-10-01_07-31-48_benchmark_v8.4_complete_fault_mixed_terrain_4000epochs_equivgcn_hist30_seed1/model_3999.pt"
output_dir="$repo_dir/logs/evaluation/v84_equivgcn_fault_latent_compare"
mkdir -p "$output_dir"
exec /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u \
    scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol latent --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" \
    --equivgcn_eval_task EquivGCN-V84-CompleteFault-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 --eval_seeds 0 \
    --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
    --output_dir "$output_dir"
