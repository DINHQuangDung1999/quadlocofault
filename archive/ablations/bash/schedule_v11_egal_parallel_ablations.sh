#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
mkdir -p logs/scheduled
status_file="$repo_dir/logs/scheduled/v11_egal_parallel_ablations.status"
exec 9>"$repo_dir/logs/scheduled/v11_egal_parallel_ablations.lock"
flock -n 9 || { echo "Another EGAL ablation scheduler is active."; exit 1; }

echo "waiting for EGAL-TCN" > "$status_file"
while systemctl --user is-active --quiet quadlocofault-v11-egal-tcn-pregraph.service; do
    sleep 30
done

tcn_run="$repo_dir/logs/rsl_rl/v11/egal_tcn_pregraph/2026-11-06_08-47-43_v11_egal_tcn_pregraph_4000_seed1"
if [[ ! -s "$tcn_run/model_3999.pt" ]]; then
    echo "EGAL-TCN ended without model_3999.pt; ablations were not started" > "$status_file"
    exit 1
fi

if systemctl --user is-active --quiet quadlocofault-v11-egal-no-fault.service ||
   systemctl --user is-active --quiet quadlocofault-v11-egal-shared-actor.service; then
    echo "An EGAL ablation service is already active; no duplicate launch" > "$status_file"
    exit 1
fi

echo "launching both ablations" > "$status_file"
systemd-run --user --unit=quadlocofault-v11-egal-no-fault --collect \
    /bin/bash "$repo_dir/archive/ablations/bash/run_v11_egal_no_fault_service.sh"
systemd-run --user --unit=quadlocofault-v11-egal-shared-actor --collect \
    /bin/bash "$repo_dir/archive/ablations/bash/run_v11_egal_shared_actor_service.sh"
echo "both ablation services launched" > "$status_file"
