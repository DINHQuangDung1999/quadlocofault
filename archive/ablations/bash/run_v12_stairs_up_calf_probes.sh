#!/usr/bin/env bash
# Stairs-up calf-fault probes behind the "EGAL stalls on stairs up with a front
# calf fault" analysis. Three modes, each run for the seed-1 models below:
#
#   video     4 robots x eval seeds 0-2, FL calf, alpha 0.0/0.1, camera follows robot 0
#             -> logs/videos/v12_<model>_stairs_up_FL_calf/videos/*.mp4
#   contacts  300 robots, all four calves, alpha 0.0/0.1, adds head/thigh/calf contact
#             fractions and front/rear touchdown rates to each CSV row
#             -> logs/videos/v12_stairs_up_calf_contact_counts/<model>/
#   trace     300 robots, FL calf, alpha 0.0/0.1, saves per-step fault probabilities,
#             progress, actions and touchdowns, then summarizes stuck vs moving steps
#             -> logs/diagnostics/v12_stairs_up_FL_calf_stuck/<model>/
#
# Usage: bash archive/ablations/bash/run_v12_stairs_up_calf_probes.sh MODE [MODEL ...]
#   MODEL is any of: egal_sp egal_fullpool egal_nofault egal_frontrear msppo_v2 msppo_v4 (default: egal_sp msppo_v4 msppo_v2)
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=${PYTHON_BIN:-/home/qdinh/miniconda3/envs/env_isaaclab/bin/python}
mode=${1:?usage: $0 video|contacts|trace [MODEL ...]}
shift
models=("${@:-egal_sp msppo_v4 msppo_v2}")
read -r -a models <<< "${models[*]}"

declare -A run task
run[egal_sp]=egal_deep_fault_side_pooled/2026-11-13_23-19-56_v12_egal_deep_fault_side_pooled_4000_seed1
task[egal_sp]=EGAL-V12-DeepFault-SidePooled-MixedTerrain-Unitree-Go2-v0
run[egal_fullpool]=egal_deep_fault_gcn3_mlp64/2026-11-10_20-45-29_v12_egal_deep_fault_gcn3_mlp64_4000_seed1
task[egal_fullpool]=EGAL-V12-DeepFault-MixedTerrain-Unitree-Go2-v0
run[egal_nofault]=egal_no_fault_six_gcn/2026-11-16_14-10-42_v12_egal_no_fault_six_gcn_fresh_4000_seed1
task[egal_nofault]=EGAL-V12-NoFault-SixGCN-MixedTerrain-Unitree-Go2-v0
run[egal_frontrear]=egal_sp_front_rear_edges/2026-12-19_12-00-27_v12_egal_sp_front_rear_edges_4000_seed1
task[egal_frontrear]=EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0
run[msppo_v2]=msppo_v2/2026-12-16_16-03-36_v12_msppo_v2_4000_seed1
task[msppo_v2]=MSPPO-V2-V12-MixedTerrain-Unitree-Go2-v0
run[msppo_v4]=msppo_v4/2026-12-17_21-16-36_v12_msppo_v4_4000_seed1
task[msppo_v4]=MSPPO-V4-V12-MixedTerrain-Unitree-Go2-v0

protocol=(--headless --protocol rough --terrains stairs_up --fault_coefficients 0.0 0.1
          --rough_duration 20.0 --rough_command_vx 0.5 --success_distance 3.75 --success_confirmation_time 0.5
          --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 --stair_step_height_max 0.1)

traces=()
for model in "${models[@]}"; do
    [[ -n "${run[$model]:-}" ]] || { echo "unknown model: $model" >&2; exit 2; }
    checkpoint="$repo_dir/logs/rsl_rl/v12/${run[$model]}/model_3999.pt"
    common=(--models EquivGCN --equivgcn_checkpoint "$checkpoint" --equivgcn_eval_task "${task[$model]}" "${protocol[@]}")
    case $mode in
        video)
            out=logs/videos/v12_${model}_stairs_up_FL_calf
            extra=(--video --fault_joint FL_calf_joint --eval_seeds 0 1 2 --num_envs 4) ;;
        contacts)
            out=logs/videos/v12_stairs_up_calf_contact_counts/$model
            extra=(--contact_stats --fault_joints FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint
                   --batch_fault_joints --eval_seeds 0 --num_envs 300) ;;
        trace)
            out=logs/diagnostics/v12_stairs_up_FL_calf_stuck/$model
            extra=(--rollout_trace --fault_joint FL_calf_joint --eval_seeds 0 --num_envs 300) ;;
        *) echo "unknown mode: $mode" >&2; exit 2 ;;
    esac
    mkdir -p "$out"
    echo "[$mode] $model -> $out"
    "$python_bin" -u scripts/quadlocofault_rsl_rl/eval.py "${common[@]}" "${extra[@]}" \
        --output_dir "$repo_dir/$out" > "$out/run.log" 2>&1
    [[ $mode == trace ]] && traces+=("$out"/trace_alpha*_seed0.pt)
done

if [[ $mode == trace ]]; then
    "$python_bin" archive/offline/python/analyze_v12_stairs_up_stall.py "${traces[@]}" \
        | tee logs/diagnostics/v12_stairs_up_FL_calf_stuck/summary.txt
fi
