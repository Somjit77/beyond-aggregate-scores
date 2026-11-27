#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

ALGORITHM_LIST=${1:-"vicreg_sac"}
TOTAL_STEPS=${2:-500000}
REWARD_NOISE_STD=${3:-0.0} # 0.1, 0.3, 1.0, 3.0, 10.0
REWARD_SCALE=${4:-0.001} # 0.001, 0.03, 1.0, 30.0, 1000.0
SEED_LIST=${5:-"0 1 2 3 4"}
DEFAULT_TIME_LIMIT=${DMC_DEFAULT_TIME_LIMIT:-24:00:00}

resolve_time_limit() {
    local domain="$1"
    local task="$2"
    case "${domain}:${task}" in
        finger:turn_easy) echo "20:00:00" ;;
        humanoid:run) echo "20:00:00" ;;
        # Timed out previously; run at max default limit.
        humanoid:stand) echo "${DEFAULT_TIME_LIMIT}" ;;
        humanoid:walk) echo "19:00:00" ;;
        pendulum:swingup) echo "${DEFAULT_TIME_LIMIT}" ;;
        manipulator:bring_ball) echo "17:00:00" ;;
        finger:spin) echo "16:30:00" ;;
        walker:run) echo "19:15:00" ;;
        finger:turn_hard) echo "14:00:00" ;;
        walker:walk) echo "${DEFAULT_TIME_LIMIT}" ;;
        walker:stand) echo "22:00:00" ;;
        # Timed out previously; run at max default limit.
        ball_in_cup:catch) echo "${DEFAULT_TIME_LIMIT}" ;;
        acrobot:swingup) echo "10:45:00" ;;
        acrobot:swingup_sparse) echo "${DEFAULT_TIME_LIMIT}" ;;
        swimmer:swimmer6) echo "08:45:00" ;;
        # Timed out previously; run at max default limit.
        swimmer:swimmer15) echo "${DEFAULT_TIME_LIMIT}" ;;
        hopper:stand) echo "16:45:00" ;;
        # Timed out previously; run at max default limit.
        cheetah:run) echo "${DEFAULT_TIME_LIMIT}" ;;
        hopper:hop) echo "18:30:00" ;;
        point_mass:easy) echo "07:00:00" ;;
        fish:upright) echo "07:00:00" ;;
        fish:swim) echo "08:45:00" ;;
        reacher:hard) echo "14:15:00" ;;
        point_mass:hard) echo "07:15:00" ;;
        cartpole:swingup) echo "05:30:00" ;;
        cartpole:balance_sparse) echo "05:00:00" ;;
        cartpole:balance) echo "05:00:00" ;;
        cartpole:swingup_sparse) echo "05:00:00" ;;
        *) echo "${DEFAULT_TIME_LIMIT}" ;;
    esac
}

DEFAULT_TASKS="
acrobot:swingup:4 acrobot:swingup_sparse:4
ball_in_cup:catch:4
cartpole:balance:8 cartpole:balance_sparse:8 cartpole:swingup:8 cartpole:swingup_sparse:8
cheetah:run:4
finger:spin:2 finger:turn_easy:2 finger:turn_hard:2
fish:swim:4 fish:upright:4
hopper:hop:4 hopper:stand:4
humanoid:run:2 humanoid:stand:2 humanoid:walk:2
manipulator:bring_ball:2
pendulum:swingup:4
point_mass:easy:4 point_mass:hard:4
reacher:hard:4
swimmer:swimmer6:4 swimmer:swimmer15:4
walker:walk:2 walker:run:2 walker:stand:2
"
TASK_SPECS=${DMC_TASKS:-$DEFAULT_TASKS}

ALGORITHM_LIST=${ALGORITHMS:-$ALGORITHM_LIST}
IFS=', ' read -ra ALGORITHMS_ARRAY <<< "${ALGORITHM_LIST//,/ }"
IFS=', ' read -ra SEEDS_ARRAY <<< "${SEED_LIST//,/ }"

AUTO_SPR_TIMEOUTS=${AUTO_SPR_TIMEOUTS:-1}
AUTO_ATC_TIMEOUTS=${AUTO_ATC_TIMEOUTS:-1}
SBATCH_ACCOUNT=${SBATCH_ACCOUNT:?Set your Slurm allocation}
SBATCH_MEM=${SBATCH_MEM:-48G}
SBATCH_GPUS=${SBATCH_GPUS:-nvidia_h100_80gb_hbm3_1g.10gb:1}
SBATCH_PLAYVIRTUAL_GPUS=${SBATCH_PLAYVIRTUAL_GPUS:-nvidia_h100_80gb_hbm3_3g.40gb:1}
BBF_AR2_TIME=${BBF_AR2_TIME:-72:00:00}
BBF_WALKER_AR2_TIME=${BBF_WALKER_AR2_TIME:-108:00:00}
BBF_AR4_TIME=${BBF_AR4_TIME:-40:00:00}
BBF_AR8_TIME=${BBF_AR8_TIME:-20:00:00}
SBATCH_GPUS=${SBATCH_GPUS:-nvidia_h100_80gb_hbm3_3g.40gb:1}
PLAYVIRTUAL_SAC_DEFAULT_TIME=${PLAYVIRTUAL_SAC_DEFAULT_TIME:-48:00:00}
PLAYVIRTUAL_SAC_NEAR_TIME=${PLAYVIRTUAL_SAC_NEAR_TIME:-60:00:00}
PLAYVIRTUAL_SAC_AR2_TIME=${PLAYVIRTUAL_SAC_AR2_TIME:-108:00:00}
PLAYVIRTUAL_SAC_SLOW_TIME=${PLAYVIRTUAL_SAC_SLOW_TIME:-120:00:00}
PLAYVIRTUAL_SAC_FISH_TIME=${PLAYVIRTUAL_SAC_FISH_TIME:-168:00:00}

ALLOWED_ALGORITHMS=(
    sac
    sac_images
    rnd_sac
    spr_dmc
    bbf_sac
    playvirtual_sac
    atc_sac
    barlow_twins_sac
    vicreg_sac
    sacae
    reward_pred_sac
    next_state_pred_sac
    rad_sac
    curl_sac
    drq_sac
)

declare -A __allowed_map
for __alg in "${ALLOWED_ALGORITHMS[@]}"; do
    __allowed_map["${__alg}"]=1
done

for algorithm in "${ALGORITHMS_ARRAY[@]}"; do
    if [[ -z ${__allowed_map["${algorithm}"]+yes} ]]; then
        echo "[run_all_dmc_parallel] Unsupported algorithm '${algorithm}'." >&2
        echo "Allowed values: ${ALLOWED_ALGORITHMS[*]}" >&2
        exit 1
    fi
done

mkdir -p out

resolve_job_time() {
    local alg="$1"
    local domain="$2"
    local task="$3"
    local reward_scale="$4"
    local job_time
    job_time=$(resolve_time_limit "${domain}" "${task}")

    if [[ "${alg}" == "rnd_sac" ]]; then
        # RND exploration control = sac_images + an RND bonus and predictor step.
        # Limit = slowest measured sac_images seed for the task (10 clean runs each,
        # H100 2g.20gb) x 1.30 (measured RND/sac_images wall-clock ratio, walker-walk)
        # x 1.6 headroom for node-to-node variance, rounded up to whole hours.
        # Launch on the same slice type: SBATCH_GPUS=nvidia_h100_80gb_hbm3_2g.20gb:1
        case "${domain}:${task}" in
            acrobot:swingup|acrobot:swingup_sparse|hopper:hop|point_mass:hard|reacher:hard|swimmer:swimmer6) job_time="09:00:00" ;;
            ball_in_cup:catch) job_time="14:00:00" ;;
            cartpole:balance|cartpole:balance_sparse) job_time="05:00:00" ;;
            cartpole:swingup) job_time="04:00:00" ;;
            cartpole:swingup_sparse) job_time="06:00:00" ;;
            cheetah:run|fish:upright|hopper:stand) job_time="08:00:00" ;;
            finger:spin|walker:stand) job_time="20:00:00" ;;
            finger:turn_easy) job_time="24:00:00" ;;
            finger:turn_hard) job_time="16:00:00" ;;
            fish:swim) job_time="15:00:00" ;;
            humanoid:run|walker:walk) job_time="23:00:00" ;;
            humanoid:stand) job_time="26:00:00" ;;
            humanoid:walk) job_time="30:00:00" ;;
            manipulator:bring_ball|pendulum:swingup) job_time="28:00:00" ;;
            point_mass:easy) job_time="12:00:00" ;;
            swimmer:swimmer15) job_time="13:00:00" ;;
            walker:run) job_time="18:00:00" ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${AUTO_SPR_TIMEOUTS}" != "1" ]]; then
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "drq_sac" ]]; then
        # DrQ (v1) is a plain SAC (no sequence rollouts / SPR loss) with K+M+1=5
        # encoder passes per update. Measured steady-state throughput (H100
        # 1g.10gb) from actual drq_sac runs:
        #   ar=2: ~6.5 it/s → 500k in ~21h  (cartpole ar-8 TIMED OUT at 6h)
        #   ar=4: ~13  it/s → 500k in ~11h
        #   ar=8: ~22  it/s → 500k in ~6.3h
        # Limits below add ~40% headroom for slow nodes and heavy-noise tails.
        case "${domain}:${task}" in
            walker:walk|walker:run|walker:stand|\
            finger:spin|finger:turn_easy|finger:turn_hard|\
            humanoid:run|humanoid:stand|humanoid:walk|\
            manipulator:bring_ball)
                job_time="30:00:00"
                ;;
            cartpole:balance|cartpole:balance_sparse|\
            cartpole:swingup|cartpole:swingup_sparse)
                job_time="09:00:00"
                ;;
            *)
                job_time="16:00:00"
                ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "barlow_twins_sac" || "${alg}" == "vicreg_sac" ]]; then
        # Barlow Twins / VICReg SAC are a plain SAC plus a two-view encoder pass
        # and a projector loss per update, so they run well below the plain-SAC
        # base limits in resolve_time_limit. Measured throughput from the
        # barlow_twins_sac 19107xxx batch (H100 1g.10gb), worst seed per task:
        #   ar=2: ~4.2-6.4 it/s → 500k in ~22h (finger:spin outlier ~33h)
        #   ar=4: ~8.1-14   it/s → 500k in ~10-17h (acrobot:swingup worst)
        #   ar=8: ~14-25    it/s → 500k in ~5.5-9.9h
        # Node-to-node variance is ~2x on identical task/seed, so headroom is
        # sized off the slowest observed seed, not the median. Timeouts are
        # total losses here (no checkpoint/resume in the training path).
        # vicreg_sac has no runs yet; it shares the encoder, projector dims
        # (latent 128 / projection 64), update_frequency and two-view structure
        # with barlow_twins_sac, differing only in the loss on the 64-dim
        # projection, so it inherits the same limits until measured.
        case "${domain}:${task}" in
            walker:walk|walker:run|walker:stand|\
            finger:spin|finger:turn_easy|finger:turn_hard|\
            humanoid:run|humanoid:stand|humanoid:walk|\
            manipulator:bring_ball)
                job_time="40:00:00"
                ;;
            cartpole:balance|cartpole:balance_sparse|\
            cartpole:swingup|cartpole:swingup_sparse)
                job_time="14:00:00"
                ;;
            *)
                job_time="24:00:00"
                ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" != "spr_dmc" && "${alg}" != "bbf_sac" && "${alg}" != "playvirtual_sac" && "${alg}" != "atc_sac" ]]; then
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "bbf_sac" ]]; then
        # Measured BBF SAC training speeds (H100 3g.40gb):
        #   ar=2: ~3.5 it/s  → ~40h base → 66h (extra headroom for slow-node outliers)
        #   walker ar=2: observed timeout at 54h under high reward noise, so use wider headroom.
        #   ar=4: ~7.0 it/s  → ~20h base → 36h (extra headroom for heavy-noise tails)
        #   ar=8: ~14  it/s  → ~10h base → 14h with 30% margin
        case "${domain}:${task}" in
            walker:walk|walker:run|walker:stand)
                job_time="${BBF_WALKER_AR2_TIME}"
                ;;
            # ar=2 games
            finger:spin|finger:turn_easy|finger:turn_hard|\
            humanoid:run|humanoid:stand|humanoid:walk|\
            manipulator:bring_ball)
                job_time="${BBF_AR2_TIME}"
                ;;
            # ar=8 games
            cartpole:balance|cartpole:balance_sparse|\
            cartpole:swingup|cartpole:swingup_sparse)
                job_time="${BBF_AR8_TIME}"
                ;;
            # ar=4 games (everything else)
            *)
                job_time="${BBF_AR4_TIME}"
                ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "playvirtual_sac" ]]; then
        # Evidence from noisy PlayVirtual-SAC runs:
        #   48h: acrobot_sparse/ball_in_cup were near-complete; give modest room.
        #   60h: cheetah reached only ~55%; use wider room.
        #   72h: fish reached only ~42-55%; use max room.
        # Runs that reached 500k are treated as complete by rerun_incomplete.
        case "${domain}:${task}" in
            fish:swim|fish:upright)
                job_time="${PLAYVIRTUAL_SAC_FISH_TIME}"
                ;;
            cheetah:run)
                job_time="${PLAYVIRTUAL_SAC_SLOW_TIME}"
                ;;
            acrobot:swingup_sparse|ball_in_cup:catch)
                job_time="${PLAYVIRTUAL_SAC_NEAR_TIME}"
                ;;
            finger:spin|finger:turn_easy|finger:turn_hard|\
            humanoid:run|humanoid:stand|humanoid:walk|\
            manipulator:bring_ball|\
            walker:run|walker:walk|walker:stand)
                job_time="${PLAYVIRTUAL_SAC_AR2_TIME}"
                ;;
            *)
                job_time="${PLAYVIRTUAL_SAC_DEFAULT_TIME}"
                ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "atc_sac" && "${AUTO_ATC_TIMEOUTS}" == "1" ]]; then
        case "${domain}:${task}" in
            acrobot:swingup) job_time="19:00:00" ;;
            acrobot:swingup_sparse) job_time="23:00:00" ;;
            ball_in_cup:catch) job_time="23:00:00" ;;
            cartpole:balance) job_time="14:00:00" ;;
            cartpole:balance_sparse) job_time="13:00:00" ;;
            cartpole:swingup) job_time="47:00:00" ;;
            cartpole:swingup_sparse) job_time="11:00:00" ;;
            cheetah:run) job_time="23:00:00" ;;
            finger:spin) job_time="30:00:00" ;;
            finger:turn_easy) job_time="25:00:00" ;;
            finger:turn_hard) job_time="31:00:00" ;;
            fish:swim) job_time="32:00:00" ;;
            fish:upright) job_time="22:00:00" ;;
            hopper:hop) job_time="18:00:00" ;;
            hopper:stand) job_time="11:00:00" ;;
            humanoid:run) job_time="46:00:00" ;;
            humanoid:stand) job_time="39:00:00" ;;
            humanoid:walk) job_time="38:00:00" ;;
            manipulator:bring_ball) job_time="22:00:00" ;;
            pendulum:swingup) job_time="27:00:00" ;;
            point_mass:easy) job_time="17:00:00" ;;
            point_mass:hard) job_time="16:00:00" ;;
            reacher:hard) job_time="13:00:00" ;;
            swimmer:swimmer15) job_time="15:00:00" ;;
            swimmer:swimmer6) job_time="20:00:00" ;;
            walker:run) job_time="21:00:00" ;;
            walker:stand) job_time="34:00:00" ;;
            walker:walk) job_time="30:00:00" ;;
        esac
        echo "${job_time}"
        return
    fi

    if [[ "${alg}" == "playvirtual_sac" ]]; then
        # Evidence from noisy PlayVirtual-SAC runs:
        #   48h: acrobot_sparse/ball_in_cup were near-complete; give modest room.
        #   60h: cheetah reached only ~55%; use wider room.
        #   72h: fish reached only ~42-55%; use max room.
        # Runs that reached 500k are treated as complete by rerun_incomplete.
        case "${domain}:${task}" in
            fish:swim|fish:upright)
                job_time="${PLAYVIRTUAL_SAC_FISH_TIME}"
                ;;
            cheetah:run)
                job_time="${PLAYVIRTUAL_SAC_SLOW_TIME}"
                ;;
            acrobot:swingup_sparse|ball_in_cup:catch)
                job_time="${PLAYVIRTUAL_SAC_NEAR_TIME}"
                ;;
            finger:spin|finger:turn_easy|finger:turn_hard|\
            humanoid:run|humanoid:stand|humanoid:walk|\
            manipulator:bring_ball|\
            walker:run|walker:walk|walker:stand)
                job_time="${PLAYVIRTUAL_SAC_AR2_TIME}"
                ;;
            *)
                job_time="${PLAYVIRTUAL_SAC_DEFAULT_TIME}"
                ;;
        esac
        echo "${job_time}"
        return
    fi

    # spr_dmc timeouts
    case "${domain}:${task}" in
        finger:spin|finger:turn_easy|finger:turn_hard|humanoid:run|walker:run|walker:walk)
            job_time="108:00:00"
            ;;
        humanoid:stand)
            job_time="108:00:00"
            ;;
        humanoid:walk|manipulator:bring_ball|walker:stand)
            job_time="108:00:00"
            ;;
        fish:swim|fish:upright)
            job_time="72:00:00"
            ;;
        cheetah:run)
            job_time="60:00:00"
            ;;
        point_mass:hard|swimmer:swimmer6)
            job_time="60:00:00"
            ;;
    esac

    echo "${job_time}"
}

resolve_job_gpus() {
    local alg="$1"

    if [[ "${alg}" == playvirtual* ]]; then
        echo "${SBATCH_PLAYVIRTUAL_GPUS}"
        return
    fi

    echo "${SBATCH_GPUS}"
}

for task_spec in ${TASK_SPECS}; do
    IFS=':' read -r domain task action_repeat <<< "${task_spec}"
    action_repeat=${action_repeat:-}

    for alg in "${ALGORITHMS_ARRAY[@]}"; do
        for seed in "${SEEDS_ARRAY[@]}"; do
            job_time=$(resolve_job_time "${alg}" "${domain}" "${task}" "${REWARD_SCALE}")
            job_gpus=$(resolve_job_gpus "${alg}")
            job_name="dmc-${alg}-${domain}-${task}-noise-${REWARD_NOISE_STD}-scale-${REWARD_SCALE}-seed-${seed}"
            if [[ -n "${action_repeat}" ]]; then
                job_name="${job_name}-ar-${action_repeat}"
            fi
            echo "Submitting ${job_name} (time=${job_time}, gpus=${job_gpus})"
            sbatch --job-name "${job_name}" \
                --account "${SBATCH_ACCOUNT}" \
                --mem "${SBATCH_MEM}" \
                --gpus "${job_gpus}" \
                --time "${job_time}" \
                --export=ALL,SSL_RL_REPO_ROOT="${REPO_ROOT}" \
                "${SCRIPT_DIR}/run_dmc_parallel.sh" \
                "${alg}" "${domain}" "${task}" "${TOTAL_STEPS}" "${REWARD_NOISE_STD}" "${REWARD_SCALE}" "${seed}" "${action_repeat}"
            sleep 1
        done
    done
done
