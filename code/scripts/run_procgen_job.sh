#!/bin/bash
# Slurm job body for scripts/run_all_procgen.sh. Runs all seeds in parallel.
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module --force purge
module load StdEnv/2023 python/3.10.13
set -euo pipefail

CONFIG=$1; GAME=$2; TOTAL_STEPS=$3; SEED_LIST=$4
REPO_ROOT=${SSL_RL_REPO_ROOT:?}; PROCGEN_VENV=${PROCGEN_VENV:?}
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" OMP_NUM_THREADS=1 WANDB_MODE=disabled
cd "${REPO_ROOT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

pids=()
for seed in ${SEED_LIST//,/ }; do
  tmp=$(mktemp "${TMPDIR:-/tmp}/${CONFIG}_${GAME}_s${seed}_XXXX.yaml")
  "${PROCGEN_VENV}/bin/python" - "configs/${CONFIG}.yaml" "$tmp" "$GAME" "$seed" "$TOTAL_STEPS" <<'PY'
import sys, yaml
src, dst, game, seed, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
cfg = yaml.safe_load(open(src))
cfg.setdefault("algorithm", {})["runs"] = seed
cfg.setdefault("environment", {}).update(game=game, seed=seed)
cfg.setdefault("training", {})["total_steps"] = steps
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
  echo "[procgen] ${CONFIG} ${GAME} seed ${seed}: starting"
  "${PROCGEN_VENV}/bin/python" -m sslrl.cli --config "$tmp" &
  pids+=($!)
  sleep 2
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "[procgen] ${CONFIG} ${GAME}: $([[ $status -eq 0 ]] && echo 'all seeds finished' || echo 'one or more seeds FAILED')"
exit $status
