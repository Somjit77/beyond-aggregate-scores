#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --mem=48G
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --output=out/%x_%j.log
#SBATCH --cpus-per-task=1

set -euo pipefail

ALGORITHM_LIST=${1:-next_state_pred_sac}
DOMAIN=${2:-walker}
TASK=${3:-walk}
TOTAL_STEPS=${4:-500000}
REWARD_NOISE_STD=${5:-0.0}
REWARD_SCALE=${6:-30.0} 
SEED=${7:-0}
ACTION_REPEAT=${8:-""}

IFS=', ' read -ra ALGORITHMS <<< "${ALGORITHM_LIST//,/ }"

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname "${SCRIPT_PATH}")
DEFAULT_REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
REPO_ROOT=${SSL_RL_REPO_ROOT:-$DEFAULT_REPO_ROOT}
CONFIG_DIR="${REPO_ROOT}/configs"

echo "[DEBUG] SCRIPT_PATH: ${SCRIPT_PATH}"
echo "[DEBUG] SCRIPT_DIR: ${SCRIPT_DIR}"
echo "[DEBUG] REPO_ROOT: ${REPO_ROOT}"
echo "[DEBUG] CONFIG_DIR: ${CONFIG_DIR}"

if [[ ! -d "${CONFIG_DIR}" ]]; then
    echo "[ERROR] Config directory does not exist: ${CONFIG_DIR}" >&2
    exit 1
fi

echo "[DEBUG] Available configs:"
ls -la "${CONFIG_DIR}/" || echo "[WARNING] Cannot list config directory contents"

mkdir -p out

module load opencv
module load mujoco/3.3.0

# DEFAULT_VENV="${HOME}/ssl-rl"
DEFAULT_VENV="${HOME}/ssl-rl"

VENV_PATH=${SSL_RL_VENV:-$DEFAULT_VENV}
if [[ ! -d "${VENV_PATH}" ]]; then
    echo "[ERROR] Virtualenv not found at ${VENV_PATH}" >&2
    exit 1
fi
source "${VENV_PATH}/bin/activate"

export OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    primary_alg=${ALGORITHMS[0]}
    job_base="dmc-${primary_alg}-${DOMAIN}-${TASK}-noise-${REWARD_NOISE_STD}-scale-${REWARD_SCALE}"
    if [[ -n "${ACTION_REPEAT}" ]]; then
        job_base="${job_base}-ar-${ACTION_REPEAT}"
    fi
    scontrol update JobID="${SLURM_JOB_ID}" JobName="${job_base}" >/dev/null
fi

resolve_config_name() {
    local alg_name="$1"
    case "${alg_name}" in
        sac) echo "sac.yaml" ;;
        sac_images) echo "sac_images.yaml" ;;
        spr_dmc) echo "spr_dmc.yaml" ;;
        bbf_sac) echo "bbf_sac.yaml" ;;
        sacae) echo "sacae.yaml" ;;
        curl_sac) echo "curl.yaml" ;;
        *) echo "${alg_name}.yaml" ;;
    esac
}

run_seed() {
    local algorithm=$1
    local config_path=$2
    local seed=$3
    local action_repeat_override=$4

    local tmp_config
    tmp_config=$(mktemp "${TMPDIR:-/tmp}/${algorithm}_${DOMAIN}_${TASK}_seed${seed}_XXXX.yaml")

    python - "$config_path" "$tmp_config" "$algorithm" "$DOMAIN" "$TASK" "$seed" "$TOTAL_STEPS" "$REWARD_NOISE_STD" "$REWARD_SCALE" "$action_repeat_override" <<'PY'
import os
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1])
tmp_path = Path(sys.argv[2])
algorithm = sys.argv[3]
domain = sys.argv[4]
task = sys.argv[5]
seed = int(sys.argv[6])
steps = int(float(sys.argv[7]))
reward_noise = float(sys.argv[8])
reward_scale = float(sys.argv[9])
action_repeat = sys.argv[10] if len(sys.argv) > 10 else ""

if not config_path.exists():
    raise SystemExit(f"Config file '{config_path}' not found")

cfg = yaml.safe_load(config_path.read_text())
if cfg is None:
    cfg = {}
algo_cfg = cfg.setdefault("algorithm", {})
algo_cfg["name"] = algorithm
algo_cfg["runs"] = 1

env_cfg = cfg.setdefault("environment", {})
env_cfg["domain_name"] = domain
env_cfg["task_name"] = task
env_cfg["seed"] = seed
if action_repeat:
    env_cfg["action_repeat"] = int(action_repeat)

train_cfg = cfg.setdefault("training", {})
train_cfg["total_steps"] = steps
train_cfg["reward_noise_std"] = reward_noise
train_cfg["reward_scale"] = reward_scale
evaluation_interval = 1000 if steps >= 1000 else max(1, steps // 10)
if "evaluation_interval" not in train_cfg:
    train_cfg["evaluation_interval"] = evaluation_interval

# Paper-aligned overrides
if algorithm == "rad_sac":
    # RAD paper: translate everywhere except walker-walk (crop); translate uses a larger render.
    uses_translate = not (domain == "walker" and task == "walk")
    env_cfg["pre_transform_image_size"] = 108 if uses_translate else 100
    train_cfg["data_augs"] = "translate" if uses_translate else "crop"

if algorithm == "spr_dmc":
    augmentation = train_cfg.get("augmentation", train_cfg.get("spr_augs", []))
    if isinstance(augmentation, str):
        spr_aug_tokens = {token for token in augmentation.replace(",", "-").split("-") if token}
    else:
        spr_aug_tokens = set(augmentation)
    uses_translate = "translate" in spr_aug_tokens
    env_cfg["pre_transform_image_size"] = 108 if uses_translate else 100

if algorithm == "curl_sac":
    # CURL paper: always render 100x100 and random-crop to 84.
    env_cfg["pre_transform_image_size"] = 100
    train_cfg["data_augs"] = "crop"

# Use a smaller learning rate for cheetah-run across the DMC suite.
if domain == "cheetah" and task == "run":
    lr = 2e-4
    train_cfg["actor_lr"] = lr
    train_cfg["critic_lr"] = lr
    train_cfg["encoder_lr"] = lr

log_cfg = cfg.setdefault("logging", {})
base_dir = Path(log_cfg.get("log_dir", "./logs"))
if base_dir.name.lower() == algorithm.lower():
    algo_dir = base_dir
else:
    algo_dir = base_dir / algorithm
log_dir = algo_dir / f"{domain}-{task}" / f"seed-{seed}"
log_cfg["log_dir"] = str(log_dir)

tmp_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

    echo "[run_dmc_parallel] ${algorithm} ${DOMAIN}-${TASK} seed ${seed}: starting"
    local exit_code=0
    pushd "${REPO_ROOT}" >/dev/null
    python -m sslrl.cli --config "${tmp_config}" || exit_code=$?
    popd >/dev/null
    rm -f "${tmp_config}"

    if [[ ${exit_code} -ne 0 ]]; then
        echo "[run_dmc_parallel] ${algorithm} ${DOMAIN}-${TASK} seed ${seed}: failed with exit code ${exit_code}" >&2
        return "${exit_code}"
    fi

    echo "[run_dmc_parallel] ${algorithm} ${DOMAIN}-${TASK} seed ${seed}: finished"
}

overall_status=0

for alg in "${ALGORITHMS[@]}"; do
    if [[ "${alg}" == "bbf" ]]; then
        echo "[run_dmc_parallel] 'bbf' is the Atari algorithm. Use 'bbf_sac' for DMControl." >&2
        overall_status=1
        continue
    fi

    config_name=$(resolve_config_name "${alg}")
    config_path="${CONFIG_DIR}/${config_name}"
    if [[ ! -f "${config_path}" ]]; then
        echo "[run_dmc_parallel] Warning: missing config for algorithm '${alg}' (${config_path})" >&2
        echo "[run_dmc_parallel] Available configs in ${CONFIG_DIR}:" >&2
        ls -1 "${CONFIG_DIR}"/*.yaml 2>/dev/null | sed 's|.*/||; s|\\.yaml$||' >&2 || echo "  (none found)" >&2
        overall_status=1
        continue
    fi

    if ! run_seed "${alg}" "${config_path}" "${SEED}" "${ACTION_REPEAT}"; then
        echo "[run_dmc_parallel] ${alg}: seed ${SEED} failed" >&2
        overall_status=1
    else
        echo "[run_dmc_parallel] ${alg}: seed ${SEED} completed"
    fi
done

exit ${overall_status}
