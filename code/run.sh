#!/bin/bash
set -euo pipefail
# Simple run script for SSL-RL

echo "SSL-RL - Self-Supervised Learning for Reinforcement Learning"
echo "============================================================"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 is not installed or not in PATH"
    exit 1
fi

# Check if we're in the correct directory
if [ ! -f "sslrl/cli.py" ]; then
    echo "Error: Please run this script from the ssl-rl root directory"
    exit 1
fi

# Default values
ALGORITHM="rainbow"
ENV="pong"
STEPS=10000
DEVICE="cuda"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --algorithm|-a)
            ALGORITHM="$2"
            shift 2
            ;;
        --env|-e)
            ENV="$2"
            shift 2
            ;;
        --steps|-s)
            STEPS="$2"
            shift 2
            ;;
        --device|-d)
            DEVICE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -a, --algorithm  Algorithm config name [default: rainbow]"
            echo "  -e, --env        Atari game or DMC domain:task [default: pong]"
            echo "  -s, --steps      Number of training steps [default: 10000]"
            echo "  -d, --device     Device to use (cuda, cpu) [default: cuda]"
            echo "  -h, --help       Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                         # Quick Rainbow test"
            echo "  $0 -a rainbow -e pong       # Rainbow on Atari Pong"
            echo "  $0 -a rad_rainbow -e pong   # RAD-Rainbow on Pong"
            echo "  $0 -a curl_rainbow -e pong  # CURL-Rainbow on Pong"
            echo "  $0 -a spr -e pong                          # SPR on Pong"
            echo "  $0 -a drq_sac -e walker:walk -s 50000     # DrQ on DMControl"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "Configuration:"
echo "  Algorithm: $ALGORITHM"
echo "  Environment: $ENV"
echo "  Training steps: $STEPS"
echo "  Device: $DEVICE"
echo ""

# Check if CUDA is available when requested
if [ "$DEVICE" = "cuda" ]; then
    python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"
fi

echo "Starting training..."
echo ""

# Locate base config
BASE_CONFIG="configs/${ALGORITHM}.yaml"
if [ ! -f "$BASE_CONFIG" ]; then
    echo "Error: Config file $BASE_CONFIG not found."
    exit 1
fi

# Create a temporary config with overrides
TMP_CONFIG=$(mktemp)
trap 'rm -f "${TMP_CONFIG}"' EXIT

python3 - "${BASE_CONFIG}" "${TMP_CONFIG}" "${ENV}" "${STEPS}" "${DEVICE}" "${ALGORITHM}" <<'PY'
import sys
from pathlib import Path
import yaml

base_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
cfg = yaml.safe_load(base_path.read_text()) or {}

env_name = sys.argv[3]
steps = int(sys.argv[4])
device = sys.argv[5]
algorithm = sys.argv[6]

env_cfg = cfg.setdefault("environment", {})
if "game" in env_cfg:
    env_cfg["game"] = env_name
elif "domain_name" in env_cfg and "task_name" in env_cfg:
    try:
        domain_name, task_name = env_name.split(":", 1)
    except ValueError as exc:
        raise SystemExit("DMC environments must use domain:task, for example walker:walk") from exc
    env_cfg["domain_name"] = domain_name
    env_cfg["task_name"] = task_name
else:
    env_cfg["name"] = env_name

train_cfg = cfg.setdefault("training", {})
train_cfg["total_steps"] = steps

if "warmup_steps" in train_cfg and train_cfg["warmup_steps"] > steps:
    train_cfg["warmup_steps"] = max(0, steps // 10)

if device:
    train_cfg["device"] = device
    cfg["device"] = device

log_cfg = cfg.setdefault("logging", {})
log_cfg.setdefault("log_dir", f"./logs/{algorithm}_{env_name}_auto")

output_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

PYTHONPATH="$(pwd)" python3 -m sslrl.cli --config "$TMP_CONFIG"

echo ""
echo "Training completed!"
echo "Check the logs directory for results and tensorboard logs."
