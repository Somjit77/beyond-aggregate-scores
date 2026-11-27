#!/bin/bash
# One Slurm job = one (config, game): the seeds run in parallel on a single GPU slice.
# Environment setup mirrors scripts/run_atari_parallel.sh so the runs match the published sweeps.
#SBATCH --output=out/%x_%j.log
set -euo pipefail

CONFIG=$1; GAME=$2; TOTAL_STEPS=$3; SEED_LIST=$4; LOG_ROOT=${5:-}
SCRIPT_DIR=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
REPO_ROOT=${SSL_RL_REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
cd "${REPO_ROOT}"
mkdir -p out

module load opencv
VENV=${SSL_RL_VENV:-"${HOME}/ssl-rl"}
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=1
export PYTHONPATH="${RLPYT_ROOT:-${VENV}/src/rlpyt}:${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_DISABLED=true WANDB_MODE=disabled

pids=()
for seed in ${SEED_LIST//,/ }; do
  tmp=$(mktemp "${TMPDIR:-/tmp}/${CONFIG}_${GAME}_s${seed}_XXXX.yaml")
  python - "configs/${CONFIG}.yaml" "$tmp" "$GAME" "$seed" "$TOTAL_STEPS" "${LOG_ROOT}" <<'PY'
import sys, yaml
from pathlib import Path
src, dst, game, seed, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(float(sys.argv[5]))
log_root = sys.argv[6] if len(sys.argv) > 6 else ""
cfg = yaml.safe_load(src.read_text())
cfg.setdefault("algorithm", {})["runs"] = seed
env = cfg.setdefault("environment", {}); env["game"], env["seed"] = game, seed
tr = cfg.setdefault("training", {})
tr["total_steps"] = steps
tr["evaluation_interval"] = tr["eval_freq"] = max(1, steps // 10)   # published Atari protocol
log = cfg.setdefault("logging", {})
base = Path(log_root) / Path(log.get("log_dir", "./logs")).name if log_root else Path(log.get("log_dir", "./logs"))
log["log_dir"] = str(base / game / f"seed-{seed}")
log["use_wandb"] = False
dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
  echo "[replay-ratio] ${CONFIG} ${GAME} seed ${seed}: starting"
  ( python -m sslrl.cli --config "$tmp"; rc=$?; rm -f "$tmp"; exit $rc ) &
  pids+=($!)
  sleep 2
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "[replay-ratio] ${CONFIG} ${GAME}: $([[ $status -eq 0 ]] && echo 'all seeds finished' || echo 'one or more seeds FAILED')"
exit $status
