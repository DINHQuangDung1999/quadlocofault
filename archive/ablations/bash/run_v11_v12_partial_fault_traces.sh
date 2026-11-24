#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
output_dir="$repo_dir/logs/evaluation/v11_v12_egal_partial_fault_traces"
mkdir -p "$output_dir"
export MPLCONFIGDIR="$output_dir/matplotlib_cache"
if (( $# )); then
    coefficients=("$@")
else
    coefficients=(0.1 0.3)
fi

for model in v11_baseline v12_deep; do
    if [[ "$model" == v11_baseline ]]; then
        checkpoint="$repo_dir/logs/rsl_rl/v11/bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive/2026-11-03_00-39-01_v11_bilateral_vhip_complete_left_l2_height2_link1_positive_4000_seed1/model_3999.pt"
        task=EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0
    else
        checkpoint="$repo_dir/logs/rsl_rl/v12/egal_deep_fault_gcn3_mlp64/2026-11-10_20-45-29_v12_egal_deep_fault_gcn3_mlp64_4000_seed1/model_3999.pt"
        task=EGAL-V12-DeepFault-MixedTerrain-Unitree-Go2-v0
    fi
    for coefficient in "${coefficients[@]}"; do
        "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
            --headless --protocol flat --models EquivGCN \
            --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "$task" \
            --fault_joint FL_calf_joint --fault_coefficients "$coefficient" --eval_seeds 0 \
            --num_envs 32 --plot_env_id 0 --flat_duration 10.0 --fault_time 3.0 \
            --joint_trace --output_dir "$output_dir/$model"
    done
done

"$python_bin" archive/ablations/plots/plot_v11_v12_partial_fault_traces.py \
    --output_dir "$output_dir" --coefficients 0.0 0.1 0.3
