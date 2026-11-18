#!/usr/bin/env bash
# Run the remaining BloodMNIST latent-shape sweep independently of an
# interactive terminal.  Each run has its own persistent log and must write a
# final .done.json file before the next run begins.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$(cd "${ROOT}/../.." && pwd)"
PYTHON="/home/ldh3122/anaconda3/envs/이도희/bin/python"
RUNNER="${ROOT}/scripts/online_tta_bloodmnist.py"
RESULTS="${ROOT}/results/time_to_target"
LOGS="${ROOT}/logs/remaining_latents_seed42"
mkdir -p "${LOGS}"

run_one() {
    local method="$1" z_ch="$2" z_hw="$3"
    local suffix="${z_ch}x${z_hw}kl"
    local name="bloodmnist_${method}_latent${suffix}_seed42"
    local done="${RESULTS}/${name}.done.json"
    local log="${LOGS}/${name}.log"

    if [[ -f "${done}" ]]; then
        printf '[%s] already complete; skipping\n' "${name}" | tee -a "${log}"
        return
    fi

    printf '[%s] started %s\n' "${name}" "$(date -Is)" | tee -a "${log}"
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${PYTHON}" -u "${RUNNER}" \
        --method "${method}" --space latent --z-ch "${z_ch}" --z-hw "${z_hw}" \
        --kl 1e-6 --seed 42 --device cuda:0 >>"${log}" 2>&1

    if [[ ! -f "${done}" ]]; then
        printf '[%s] ERROR: process exited without final done file at %s\n' "${name}" "$(date -Is)" | tee -a "${log}"
        exit 1
    fi
    printf '[%s] complete %s\n' "${name}" "$(date -Is)" | tee -a "${log}"
}

# These are the four runs still pending when this queue was created.
run_one flow 12 8
run_one diffusion 12 8
run_one flow 16 8
run_one diffusion 16 8

printf '[queue] all remaining latent runs complete %s\n' "$(date -Is)" | tee -a "${LOGS}/queue.log"
