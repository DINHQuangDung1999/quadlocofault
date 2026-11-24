#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
status=logs/scheduled/v12_deep_fault_no_sym_precision_recall.status

for model in symmetric left both; do
    case "$model" in
        symmetric)
            task=EGAL-V12-DeepFault-MixedTerrain-Unitree-Go2-v0
            pattern='logs/rsl_rl/v12/egal_deep_fault_gcn3_mlp64/*_v12_egal_deep_fault_gcn3_mlp64_4000_seed1/model_3999.pt'
            ;;
        left)
            task=EGAL-V12-NoSym-LeftFaults-MixedTerrain-Unitree-Go2-v0
            pattern='logs/rsl_rl/v12/egal_deep_fault_no_sym_left_faults/*_v12_egal_deep_fault_no_sym_left_4000_seed1/model_3999.pt'
            ;;
        both)
            task=EGAL-V12-NoSym-BothFaults-MixedTerrain-Unitree-Go2-v0
            pattern='logs/rsl_rl/v12/egal_deep_fault_no_sym_both_faults/*_v12_egal_deep_fault_no_sym_both_4000_seed1/model_3999.pt'
            ;;
    esac
    checkpoint="$(find ${pattern%/model_3999.pt} -maxdepth 0 -type d 2>/dev/null | sort | tail -1)/model_3999.pt"
    [[ -s "$checkpoint" ]] || { echo "missing checkpoint for $model" > "$status"; exit 1; }
    output_dir="$repo_dir/logs/evaluation/v12_deep_fault_no_sym_precision_recall/$model"
    echo "evaluating $model" > "$status"
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py \
        --headless --protocol latent --models EquivGCN \
        --equivgcn_checkpoint "$repo_dir/$checkpoint" --equivgcn_eval_task "$task" \
        --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
            FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
            FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
        --batch_fault_joints --fault_coefficients 0.0 0.1 0.3 0.5 \
        --eval_seeds 0 --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
        --output_dir "$output_dir" \
        > "logs/scheduled/v12_deep_fault_no_sym_precision_recall_${model}.log" 2>&1 || {
            echo "evaluation $model failed" > "$status"; exit 1;
        }
done
echo complete > "$status"
