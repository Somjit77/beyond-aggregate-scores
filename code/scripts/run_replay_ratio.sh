#!/bin/bash
# Submit the replay-ratio sensitivity sweep: one job per (config, game), 5 seeds per job.
#
#   bash scripts/run_replay_ratio.sh "<config stems>" "<games>" [steps] [seeds] [time]
#
# Defaults are the pre-registered design (rebuttal2026/replay_ratio_preregistration.md):
# 5 methods x replay_frequency {4,2,1} x 10 games x 5 seeds at 100k steps.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
METHODS=${METHODS:-"rainbow rainbow_ssl_next_state curl_rainbow barlow_twins_rainbow rad_rainbow"}
RATIOS=${RATIOS:-"4 2 1"}
DEFAULT_CONFIGS=""
for m in ${METHODS}; do for r in ${RATIOS}; do DEFAULT_CONFIGS+="rr_${m}_rf${r} "; done; done

CONFIG_LIST=${1:-${DEFAULT_CONFIGS}}
GAME_LIST=${2:-"star_gunner berzerk crazy_climber private_eye hero amidar seaquest solaris tutankham double_dunk"}
TOTAL_STEPS=${3:-100000}
SEED_LIST=${4:-"0 1 2 3 4"}
TIME_OVERRIDE=${5:-}
SBATCH_GPUS=${SBATCH_GPUS:-h100_2g.20gb:1}     # 5 seeds share one slice, as in the published sweeps
ACCOUNTS=(${SBATCH_ACCOUNTS:?Set your Slurm allocation})
mkdir -p "${REPO_ROOT}/out"

i=0
for config in ${CONFIG_LIST}; do
  [[ -f "${REPO_ROOT}/configs/${config}.yaml" ]] || { echo "missing configs/${config}.yaml" >&2; exit 1; }
  # the gradient-step count scales as 1/replay_frequency, so the limit does too
  case "${config}" in
    *_rf1) t=${TIME_OVERRIDE:-20:00:00} ;;
    *_rf2) t=${TIME_OVERRIDE:-12:00:00} ;;
    *)     t=${TIME_OVERRIDE:-07:00:00} ;;
  esac
  for game in ${GAME_LIST}; do
    account=${ACCOUNTS[$(( i % ${#ACCOUNTS[@]} ))]}
    echo "Submitting ${config}-${game} on ${account} (${t})"
    sbatch --job-name "${config}-${game}" --time "${t}" --account "${account}" \
           --gpus "${SBATCH_GPUS}" --mem 48G --cpus-per-task 2 \
           --output "${REPO_ROOT}/out/%x_%j.log" \
           --export=ALL,SSL_RL_REPO_ROOT="${REPO_ROOT}" \
           "${SCRIPT_DIR}/run_replay_ratio_job.sh" "${config}" "${game}" "${TOTAL_STEPS}" "${SEED_LIST}"
    i=$((i + 1)); sleep 1
  done
done
