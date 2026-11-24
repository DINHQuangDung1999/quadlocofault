#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled

status_file="$repo_dir/logs/scheduled/v11_egal_tcn_joint4_base8_flatten_mlp_fault_eval.status"
exec 9>"$repo_dir/logs/scheduled/v11_egal_tcn_joint4_base8_flatten_mlp_fault_eval.lock"
flock -n 9 || { echo "Evaluation scheduler is already active."; exit 1; }

echo "waiting for flattened TCN MLP fault training" > "$status_file"
while systemctl --user is-active --quiet quadlocofault-v11-egal-flattened-tcn-mlp-fault-4000.service; do
    sleep 30
done

runs_root="$repo_dir/logs/rsl_rl/v11/egal_tcn_joint4_base8_flatten_mlp_fault"
if [[ ! -d "$runs_root" ]]; then
    echo "missing training run directory: $runs_root" > "$status_file"
    exit 1
fi
run_dir="$(find "$runs_root" \
    -maxdepth 1 -type d -name '*_v11_egal_tcn_joint4_base8_flatten_mlp_fault_4000_seed1' \
    | sort | tail -1)"
checkpoint="$run_dir/model_3999.pt"
if [[ ! -s "$checkpoint" ]]; then
    echo "missing final checkpoint: $checkpoint" > "$status_file"
    exit 1
fi

diagnostics_dir="$repo_dir/logs/evaluation/v11_egal_tcn_joint4_base8_flatten_mlp_fault_diagnostics"
diagnostics_log="$repo_dir/logs/scheduled/v11_egal_tcn_joint4_base8_flatten_mlp_fault_diagnostics.log"
mkdir -p "$diagnostics_dir"
export MPLCONFIGDIR="$diagnostics_dir/matplotlib_cache"
echo "collecting fault-classification snapshots" > "$status_file"
if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol latent --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" \
    --equivgcn_eval_task EGAL-V11-FlattenedTCNMLPFault-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 0.1 --eval_seeds 0 \
    --num_envs 60 --latent_collect_step 200 --fault_time 3.0 \
    --output_dir "$diagnostics_dir" > "$diagnostics_log" 2>&1; then
    echo "fault diagnostics failed; see $diagnostics_log" > "$status_file"
    exit 1
fi
if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python \
    archive/offline/python/summarize_v11_fault_logits.py "$diagnostics_dir" >> "$diagnostics_log" 2>&1; then
    echo "fault classification summary failed; see $diagnostics_log" > "$status_file"
    exit 1
fi
if ! /home/qdinh/miniconda3/envs/env_isaaclab/bin/python \
    archive/ablations/plots/plot_v11_egal_prepool_tsne.py --output_dir "$diagnostics_dir" \
    --prefix v11_egal_tcn_joint4_base8_flatten_mlp_fault >> "$diagnostics_log" 2>&1; then
    echo "fault diagnostic plot failed; see $diagnostics_log" > "$status_file"
    exit 1
fi

output_dir="$repo_dir/logs/evaluation/v11_egal_tcn_joint4_base8_flatten_mlp_fault_all_joint_terrain_strata_seeds0to4"
log_file="$repo_dir/logs/scheduled/v11_egal_tcn_joint4_base8_flatten_mlp_fault_eval.log"
echo "fault diagnostics complete; running traversal evaluation" > "$status_file"
if /home/qdinh/miniconda3/envs/env_isaaclab/bin/python -u scripts/quadlocofault_rsl_rl/eval.py \
    --headless --protocol rough --models EquivGCN \
    --equivgcn_checkpoint "$checkpoint" \
    --equivgcn_eval_task EGAL-V11-FlattenedTCNMLPFault-MixedTerrain-Unitree-Go2-v0 \
    --fault_joints FL_hip_joint FR_hip_joint RL_hip_joint RR_hip_joint \
        FL_thigh_joint FR_thigh_joint RL_thigh_joint RR_thigh_joint \
        FL_calf_joint FR_calf_joint RL_calf_joint RR_calf_joint \
    --batch_fault_joints --fault_coefficients 0.0 0.1 \
    --eval_seeds 0 1 2 3 4 --num_envs 300 \
    --rough_duration 20.0 --rough_command_vx 0.5 \
    --success_distance 3.75 --success_confirmation_time 0.5 \
    --terrain_difficulty_min 1.0 --terrain_difficulty_max 1.0 \
    --stair_step_height_max 0.1 \
    --output_dir "$output_dir" --resume-eval > "$log_file" 2>&1; then
    echo "complete" > "$status_file"
else
    code=$?
    echo "failed (exit $code); see $log_file" > "$status_file"
    exit "$code"
fi
