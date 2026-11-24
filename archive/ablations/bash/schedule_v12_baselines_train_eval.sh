#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled logs/training

status_file="$repo_dir/logs/scheduled/v12_baselines_pipeline.status"
previous_status="$repo_dir/logs/scheduled/v11_egal_tcn_joint4_base8_flatten_mlp_fault_eval.status"
exec 9>"$repo_dir/logs/scheduled/v12_baselines_pipeline.lock"
flock -n 9 || { echo "V12 baselines pipeline is already active."; exit 1; }

echo "waiting for v11 flattened TCN MLP fault evaluation" > "$status_file"
while :; do
    if [[ -f "$previous_status" ]]; then
        current_status="$(<"$previous_status")"
        if [[ "$current_status" == complete ]]; then
            break
        fi
        if [[ "$current_status" == failed* ]]; then
            echo "previous evaluation failed: $current_status" > "$status_file"
            exit 1
        fi
    fi
    if ! systemctl --user is-active --quiet quadlocofault-v11-egal-flattened-tcn-mlp-fault-eval-v2.service; then
        echo "previous evaluation stopped before completion" > "$status_file"
        exit 1
    fi
    sleep 30
done

train_variant() {
    local label="$1"
    local script="$2"
    local log_file="$repo_dir/logs/training/v12_${label}_4000_seed1.log"
    local variant_status="$repo_dir/logs/scheduled/v12_${label}_train.status"
    echo "running" > "$variant_status"
    if bash "$script" > "$log_file" 2>&1; then
        echo "complete" > "$variant_status"
    else
        local code=$?
        echo "failed (exit $code); see $log_file" > "$variant_status"
        return "$code"
    fi
}

echo "training v12 EGAL and DreamFLEX in parallel" > "$status_file"
train_variant egal_baseline archive/ablations/bash/train_v12_egal_baseline.sh &
egal_train_pid=$!
train_variant dreamflex_baseline archive/ablations/bash/train_v12_dreamflex_baseline.sh &
dreamflex_train_pid=$!
egal_train_result=0
dreamflex_train_result=0
wait "$egal_train_pid" || egal_train_result=1
wait "$dreamflex_train_pid" || dreamflex_train_result=1

echo "training finished; running successful models' evaluations in parallel" > "$status_file"
egal_eval_result=1
dreamflex_eval_result=1
if [[ "$egal_train_result" -eq 0 ]]; then
    bash archive/ablations/bash/run_v12_egal_baseline_eval.sh &
    egal_eval_pid=$!
else
    echo "skipped: training failed" > "$repo_dir/logs/scheduled/v12_egal_baseline_eval.status"
fi
if [[ "$dreamflex_train_result" -eq 0 ]]; then
    bash archive/ablations/bash/run_v12_dreamflex_baseline_eval.sh &
    dreamflex_eval_pid=$!
else
    echo "skipped: training failed" > "$repo_dir/logs/scheduled/v12_dreamflex_baseline_eval.status"
fi
if [[ "$egal_train_result" -eq 0 ]]; then
    egal_eval_result=0
    wait "$egal_eval_pid" || egal_eval_result=1
fi
if [[ "$dreamflex_train_result" -eq 0 ]]; then
    dreamflex_eval_result=0
    wait "$dreamflex_eval_pid" || dreamflex_eval_result=1
fi

if [[ "$egal_train_result" -ne 0 || "$dreamflex_train_result" -ne 0 ||
      "$egal_eval_result" -ne 0 || "$dreamflex_eval_result" -ne 0 ]]; then
    echo "one or both v12 pipelines failed; see per-model status files" > "$status_file"
    exit 1
fi
echo "complete: v12 EGAL and DreamFLEX training and evaluation" > "$status_file"
