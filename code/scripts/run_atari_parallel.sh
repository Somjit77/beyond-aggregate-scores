#!/bin/bash

#SBATCH --time=6:00:00
#SBATCH --mem=48G
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --output=out/%x_%j.log
#SBATCH --cpus-per-task=1

set -euo pipefail

ALGORITHM_LIST=${1:-drq}
GAME=${2:-alien}
TOTAL_STEPS=${3:-100000}
REWARD_NOISE_STD=${4:-0.0}
REWARD_SCALE=${5:-1.0}
SEED_LIST=${6:-"0"}
SSL_TYPE=${7:-""}

IFS=', ' read -ra ALGORITHMS <<< "${ALGORITHM_LIST//,/ }"
IFS=', ' read -ra SEEDS <<< "${SEED_LIST//,/ }"

# Get the absolute path of the script, resolving any symlinks
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname "${SCRIPT_PATH}")
DEFAULT_REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
REPO_ROOT=${SSL_RL_REPO_ROOT:-$DEFAULT_REPO_ROOT}
CONFIG_DIR="${REPO_ROOT}/configs"

# Debug: Print paths for troubleshooting
echo "[DEBUG] SCRIPT_PATH: ${SCRIPT_PATH}"
echo "[DEBUG] SCRIPT_DIR: ${SCRIPT_DIR}"
echo "[DEBUG] REPO_ROOT: ${REPO_ROOT}"
echo "[DEBUG] CONFIG_DIR: ${CONFIG_DIR}"

# Validate config directory exists
if [[ ! -d "${CONFIG_DIR}" ]]; then
    echo "[ERROR] Config directory does not exist: ${CONFIG_DIR}" >&2
    echo "[ERROR] Available directories in REPO_ROOT:" >&2
    ls -la "${REPO_ROOT}/" >&2 || echo "[ERROR] Cannot list REPO_ROOT contents" >&2
    exit 1
fi

echo "[DEBUG] Available configs:"
ls -la "${CONFIG_DIR}/" || echo "[WARNING] Cannot list config directory contents"

mkdir -p out

module load opencv

DEFAULT_VENV="${HOME}/ssl-rl"
# DEFAULT_VENV="${HOME}/ssl-rl"

source "${DEFAULT_VENV}/bin/activate"

export OMP_NUM_THREADS=1
RLPYT_ROOT=${RLPYT_ROOT:-"${DEFAULT_VENV}/src/rlpyt"}
if [[ ! -f "${RLPYT_ROOT}/rlpyt/envs/base.py" ]]; then
    echo "[ERROR] Complete rlpyt checkout not found at ${RLPYT_ROOT}" >&2
    exit 1
fi
export PYTHONPATH="${RLPYT_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled

python -c "from rlpyt.envs.base import Env; from rlpyt.envs.atari.atari_env import AtariTrajInfo"

normalize_algorithm() {
    printf "%s" "$1"
}

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    primary_entry="${ALGORITHMS[0]}"
    primary_alg=${primary_entry%%:*}
    primary_ssl=""
    if [[ "${primary_entry}" == *:* ]]; then
        primary_ssl=${primary_entry#*:}
        primary_ssl=${primary_ssl%%[+,]*}
    elif [[ -n ${SSL_TYPE} ]]; then
        primary_ssl=${SSL_TYPE%%[+,]*}
    fi
    job_base="${primary_alg}"
    if [[ -n ${primary_ssl} ]]; then
        job_base="${job_base}-${primary_ssl}"
    fi
    job_base="${job_base}-${GAME}-noise-${REWARD_NOISE_STD}-scale-${REWARD_SCALE}"
    if [[ ${#SEEDS[@]} -eq 1 ]]; then
        job_base="${job_base}-seed-${SEEDS[0]}"
    fi
    scontrol update JobID="${SLURM_JOB_ID}" JobName="${job_base}" >/dev/null
fi

run_seed() {
    local algorithm=$1
    local config_path=$2
    local seed=$3
    local ssl_variant=$4
    local exit_code=0

    local tmp_config
    tmp_config=$(mktemp "${TMPDIR:-/tmp}/${algorithm}_${GAME}_seed${seed}_XXXX.yaml")

    python - "$config_path" "$tmp_config" "$algorithm" "$GAME" "$seed" "$TOTAL_STEPS" "$REWARD_NOISE_STD" "$REWARD_SCALE" "$ssl_variant" <<'PY'
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1])
tmp_path = Path(sys.argv[2])
algorithm = sys.argv[3]
game = sys.argv[4]
seed = int(sys.argv[5])
steps = int(float(sys.argv[6]))
reward_noise = float(sys.argv[7])
reward_scale = float(sys.argv[8])
ssl_type = sys.argv[9] if len(sys.argv) > 9 else ""

if not config_path.exists():
    raise SystemExit(f"Config file '{config_path}' not found")

cfg = yaml.safe_load(config_path.read_text())
cfg.setdefault("algorithm", {})["name"] = algorithm
cfg.setdefault("algorithm", {})["runs"] = seed
if ssl_type:
    cfg.setdefault("algorithm", {})["ssl_type"] = ssl_type
env_cfg = cfg.setdefault("environment", {})
env_cfg["game"] = game
env_cfg["seed"] = seed

train_cfg = cfg.setdefault("training", {})
train_cfg["total_steps"] = steps
train_cfg["reward_noise_std"] = reward_noise
train_cfg["reward_scale"] = reward_scale
if algorithm == "spr" and ssl_type.replace("-", "_").lower() == "no_aug":
    train_cfg["augmentation"] = ["none"]
elif algorithm == "spr" and ssl_type.lower() == "shift":
    train_cfg["augmentation"] = ["shift"]
evaluation_interval = max(1, steps // 10)
train_cfg["evaluation_interval"] = evaluation_interval
train_cfg["eval_freq"] = evaluation_interval
if algorithm.startswith("spr"):
    logs = max(1, steps // evaluation_interval)
    train_cfg["num_logs"] = logs

if game.lower() == "skiing" and reward_scale > 1.0 and algorithm in {
    "rainbow",
    "rainbow_ssl",
    "rad_rainbow",
    "curl_rainbow",
    "atc_rainbow",
}:
    support = 40000.0 * reward_scale
    train_cfg["V_min"] = -support
    train_cfg["V_max"] = support
    train_cfg["v_min"] = -support
    train_cfg["v_max"] = support
log_cfg = cfg.setdefault("logging", {})
base_dir = Path(log_cfg.get("log_dir", "./logs"))
if algorithm == "spr" and ssl_type.lower() == "shift":
    log_dir = base_dir.parent / "spr-shift" / game / f"seed-{seed}"
elif base_dir.name == algorithm and not ssl_type:
    log_dir = base_dir / game / f"seed-{seed}"
else:
    log_subdir = algorithm
    if ssl_type:
        log_subdir = f"{algorithm}-{ssl_type}"
    log_dir = base_dir / log_subdir / game / f"seed-{seed}"
log_cfg["log_dir"] = str(log_dir)
log_cfg["use_wandb"] = False

tmp_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

    echo "[run_atari_parallel] ${algorithm} seed ${seed}: starting"
    pushd "${REPO_ROOT}" >/dev/null
    if python -m sslrl.cli --config "${tmp_config}"; then
        exit_code=0
    else
        exit_code=$?
    fi
    popd >/dev/null

    if [[ ${exit_code} -eq 0 ]]; then
        echo "[run_atari_parallel] ${algorithm} seed ${seed}: finished"
    else
        echo "[run_atari_parallel] ${algorithm} seed ${seed}: failed with exit code ${exit_code}" >&2
    fi

    rm -f "${tmp_config}"

    return "${exit_code}"
}

overall_status=0

for alg_entry in "${ALGORITHMS[@]}"; do
    base_alg=${alg_entry%%:*}
    ssl_spec=""
    if [[ "${alg_entry}" == *:* ]]; then
        ssl_spec=${alg_entry#*:}
    fi

    ssl_variants=()
    if [[ -n "${ssl_spec}" ]]; then
        spec=${ssl_spec//+/ }
        spec=${spec//,/ }
        read -ra ssl_variants <<< "${spec}"
    elif [[ -n "${SSL_TYPE}" ]]; then
        spec=${SSL_TYPE//+/ }
        spec=${spec//,/ }
        read -ra ssl_variants <<< "${spec}"
    else
        ssl_variants=("")
    fi

    config_path="${CONFIG_DIR}/${base_alg}.yaml"
    if [[ ! -f "${config_path}" ]]; then
        echo "[run_atari_parallel] Warning: missing config for algorithm '${base_alg}' (${config_path})" >&2
        echo "[run_atari_parallel] Available configs in ${CONFIG_DIR}:" >&2
        ls -1 "${CONFIG_DIR}"/*.yaml 2>/dev/null | sed 's|.*/||; s|\\.yaml$||' >&2 || echo "  (none found)" >&2
        overall_status=1
        continue
    fi

    for ssl_variant in "${ssl_variants[@]}"; do
        pids=()
        for seed in "${SEEDS[@]}"; do
            run_seed "${base_alg}" "${config_path}" "${seed}" "${ssl_variant}" &
            pids+=($!)
            sleep 2
        done

        variant_label="${base_alg}"
        if [[ -n "${ssl_variant}" ]]; then
            variant_label="${base_alg}-${ssl_variant}"
        fi
        echo "[run_atari_parallel] Launched ${#pids[@]} parallel jobs for ${GAME} (${variant_label})"

        algo_status=0
        for pid in "${pids[@]}"; do
            if ! wait "${pid}"; then
                algo_status=1
            fi
        done

        if [[ ${algo_status} -ne 0 ]]; then
            echo "[run_atari_parallel] ${variant_label}: one or more seeds failed" >&2
            overall_status=1
        else
            echo "[run_atari_parallel] ${variant_label}: all seeds completed"
        fi
    done
done

exit ${overall_status}
