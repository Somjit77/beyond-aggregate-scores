#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

ALGORITHM_LIST=${1:-drq}
TOTAL_STEPS=${2:-100000}
REWARD_NOISE_STD=${3:-0.0} # 0.1, 0.3, 1.0, 3.0, 10.0
REWARD_SCALE=${4:-1.0} # 0.001, 0.03, 1.0, 30.0, 1000.0
SEED_LIST=${5:-"0 1 2 3 4"}
SBATCH_ACCOUNT=${SBATCH_ACCOUNT:?Set your Slurm allocation}
SBATCH_GPUS=${SBATCH_GPUS:-h100_2g.20gb:1}
SBATCH_MEMORY=${SBATCH_MEMORY:-48G}

# Full Atari-56 list (override by exporting GAMES="pong breakout" before running)
DEFAULT_GAMES="alien amidar assault asterix asteroids atlantis bank_heist battle_zone beam_rider berzerk bowling boxing breakout centipede chopper_command crazy_climber defender demon_attack double_dunk enduro fishing_derby freeway frostbite gopher gravitar hero ice_hockey jamesbond kangaroo krull kung_fu_master montezuma_revenge ms_pacman name_this_game phoenix pitfall pong private_eye qbert riverraid road_runner robotank seaquest skiing solaris space_invaders star_gunner tennis time_pilot tutankham up_n_down venture video_pinball wizard_of_wor yars_revenge zaxxon"
# DEFAULT_GAMES="assault"
GAMES=${GAMES:-$DEFAULT_GAMES}

# Allow overrides via environment variable ALGORITHMS or positional arg
ALGORITHM_LIST=${ALGORITHMS:-$ALGORITHM_LIST}
IFS=', ' read -ra ALGORITHMS_ARRAY <<< "${ALGORITHM_LIST//,/ }"
IFS=', ' read -ra SEEDS_ARRAY <<< "${SEED_LIST//,/ }"

# Supported algorithms (mirrors sslrl/cli.py families)
ALLOWED_ALGORITHMS=(
    rainbow rainbow_ssl rad_rainbow curl_rainbow atc_rainbow
    barlow_twins_rainbow vicreg_rainbow
    rainbow_coverage rnd_rainbow
    curl_rainbow_a1_cutout curl_rainbow_a2_intensity curl_rainbow_a3_cutout_intensity curl_rainbow_a4_cutout_shift curl_rainbow_a5_intensity_shift
    drq spr atc playvirtual bbf
    rad_sac curl_sac
)

declare -A __allowed_map
for __alg in "${ALLOWED_ALGORITHMS[@]}"; do
    __allowed_map["${__alg}"]=1
done

for algorithm in "${ALGORITHMS_ARRAY[@]}"; do
    base_alg=${algorithm%%:*}
    if [[ -z ${__allowed_map["${base_alg}"]+yes} ]]; then
        echo "[run_all_atari_parallel] Unsupported algorithm '${base_alg}'." >&2
        echo "Allowed values: ${ALLOWED_ALGORITHMS[*]}" >&2
        exit 1
    fi
done

mkdir -p out

for alg_entry in "${ALGORITHMS_ARRAY[@]}"; do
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
    else
        ssl_variants=("")
    fi

    job_time_limit="07:00:00"
    if [[ "${base_alg}" == "spr" || "${base_alg}" == "playvirtual" ]]; then
        job_time_limit="18:00:00"
    fi

    for game in ${GAMES}; do
        for ssl_variant in "${ssl_variants[@]}"; do
            job_algorithm="${base_alg}"
            if [[ -n "${ssl_variant}" ]]; then
                job_algorithm="${job_algorithm}-${ssl_variant}"
            fi
            job_name="${job_algorithm}-${game}-noise-${REWARD_NOISE_STD}-scale-${REWARD_SCALE}"
            if [[ "${base_alg}" == "bbf" || "${base_alg}" == "spr" || "${base_alg}" == "playvirtual" ]]; then
                for seed in "${SEEDS_ARRAY[@]}"; do
                    seed_job_name="${job_name}-seed-${seed}"
                    echo "Submitting ${seed_job_name}"
                    sbatch --job-name "${seed_job_name}" --time "${job_time_limit}" \
                        --account "${SBATCH_ACCOUNT}" --gpus "${SBATCH_GPUS}" --mem "${SBATCH_MEMORY}" \
                        --export=ALL,SSL_RL_REPO_ROOT="${REPO_ROOT}" \
                        "${SCRIPT_DIR}/run_atari_parallel.sh" \
                        "${base_alg}" "${game}" "${TOTAL_STEPS}" "${REWARD_NOISE_STD}" "${REWARD_SCALE}" "${seed}" "${ssl_variant}"
                    sleep 1
                done
            else
                echo "Submitting ${job_name}"
                sbatch --job-name "${job_name}" --time "${job_time_limit}" \
                    --account "${SBATCH_ACCOUNT}" --gpus "${SBATCH_GPUS}" --mem "${SBATCH_MEMORY}" \
                    --export=ALL,SSL_RL_REPO_ROOT="${REPO_ROOT}" \
                    "${SCRIPT_DIR}/run_atari_parallel.sh" \
                    "${base_alg}" "${game}" "${TOTAL_STEPS}" "${REWARD_NOISE_STD}" "${REWARD_SCALE}" "${SEED_LIST}" "${ssl_variant}"
                sleep 1
            fi
        done
    done
done
