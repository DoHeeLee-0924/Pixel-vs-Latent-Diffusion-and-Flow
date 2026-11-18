#!/usr/bin/env bash
# Wait for the already-running 12x8 Flow job.  Continue only after it writes
# its final result; never launch a duplicate job when the active process fails.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="${ROOT}/results/time_to_target"
LOGS="${ROOT}/logs/remaining_latents_seed42"
CURRENT_PID="${1:?current GPU process PID is required}"
CURRENT_DONE="${RESULTS}/bloodmnist_flow_latent12x8kl_seed42.done.json"
mkdir -p "${LOGS}"
LOG="${LOGS}/queue.log"

printf '[wait] watching active 12x8 Flow PID %s at %s\n' "${CURRENT_PID}" "$(date -Is)" | tee -a "${LOG}"
while kill -0 "${CURRENT_PID}" 2>/dev/null; do
    sleep 30
done

if [[ ! -f "${CURRENT_DONE}" ]]; then
    printf '[wait] ERROR: active 12x8 Flow exited without %s at %s; queue stopped\n' "${CURRENT_DONE}" "$(date -Is)" | tee -a "${LOG}"
    exit 1
fi

printf '[wait] active 12x8 Flow completed; starting remaining queue at %s\n' "$(date -Is)" | tee -a "${LOG}"
exec bash "${ROOT}/scripts/run_remaining_latents.sh"
