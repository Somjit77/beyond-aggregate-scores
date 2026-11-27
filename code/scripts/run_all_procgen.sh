#!/bin/bash
# Submit Procgen runs: one Slurm job per (config, game), seeds in parallel on one GPU slice.
#
# Runs in the dedicated Python 3.10 Procgen venv (procgen ships no cp311 wheel).
# The opencv module is deliberately NOT loaded: it force-reloads Python 3.10 -> 3.11.
#
# Usage:
#   bash scripts/run_all_procgen.sh "<config stems>" "<games>" <total_steps> "<seeds>" [time]
# Example (baseline pilot):
#   bash scripts/run_all_procgen.sh "procgen_rainbow" "coinrun bigfish" 2000000 "0" 24:00:00
set -euo pipefail

CONFIG_LIST=${1:?config stems, e.g. "procgen_rainbow procgen_curl_rainbow"}
GAME_LIST=${2:?games, e.g. "coinrun bigfish"}
TOTAL_STEPS=${3:?total env steps}
SEED_LIST=${4:-"0 1 2 3 4"}
TIME_LIMIT=${5:-24:00:00}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
PROCGEN_VENV=${PROCGEN_VENV:-${REPO_ROOT}/procgen_venv}
# 1g.10gb is enough: measured 2026-09-17 on procgen_study_curl_rainbow/coinrun, the
# heaviest variant -- 101.6 it/s on 1g.10gb vs 101.6 it/s on 2g.20gb (identical), peak
# GPU memory 0.5 GB. The run is CPU-bound on env stepping, so the larger slice buys nothing.
SBATCH_GPUS=${SBATCH_GPUS:-h100_1g.10gb:1}
ACCOUNTS=(${SBATCH_ACCOUNTS:?Set your Slurm allocation})
mkdir -p "${REPO_ROOT}/out"

[[ -x "${PROCGEN_VENV}/bin/python" ]] || { echo "Procgen venv not found at ${PROCGEN_VENV}" >&2; exit 1; }

i=0
for config in ${CONFIG_LIST}; do
  [[ -f "${REPO_ROOT}/configs/${config}.yaml" ]] || { echo "missing configs/${config}.yaml" >&2; exit 1; }
  for game in ${GAME_LIST}; do
    account=${ACCOUNTS[$(( i % ${#ACCOUNTS[@]} ))]}
    job="${config}-${game}-${TOTAL_STEPS}"
    # One seed per job: put the seed in the name so each run is traceable in sacct.
    if [[ $(echo ${SEED_LIST//,/ } | wc -w) -eq 1 ]]; then job="${job}-s${SEED_LIST//,/}"; fi
    echo "Submitting ${job} on ${account}"
    sbatch --job-name "${job}" --time "${TIME_LIMIT}" --account "${account}" \
           --gpus "${SBATCH_GPUS}" --mem 32G --cpus-per-task 2 \
           --output "${REPO_ROOT}/out/%x_%j.log" \
           --export=ALL,SSL_RL_REPO_ROOT="${REPO_ROOT}",PROCGEN_VENV="${PROCGEN_VENV}" \
           "${SCRIPT_DIR}/run_procgen_job.sh" "${config}" "${game}" "${TOTAL_STEPS}" "${SEED_LIST}"
    i=$((i + 1))
    sleep 1
  done
done
