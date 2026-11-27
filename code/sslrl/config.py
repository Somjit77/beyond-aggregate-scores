import argparse
import copy
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict
import torch

import yaml

from sslrl.utils.parse_args import parse_args_rainbow, parse_args_drq_atari, parse_args_rad


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    # yaml.safe_load returns None for empty files; guard against that to avoid downstream AttributeError.
    if data is None:
        return {}
    return data


def _default_rainbow_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        defaults = parse_args_rainbow()
    finally:
        sys.argv = original_argv
    return defaults


def _default_drq_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        defaults = parse_args_drq_atari()
    finally:
        sys.argv = original_argv
    return defaults


def _default_rad_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        defaults = parse_args_rad()
    finally:
        sys.argv = original_argv
    return defaults


def _default_atc_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        defaults = parse_args_rainbow()
    finally:
        sys.argv = original_argv
    return defaults


def _default_spr_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parser.add_argument('--game', default='ms_pacman')
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--grayscale', type=int, default=1)
        parser.add_argument('--framestack', type=int, default=4)
        parser.add_argument('--imagesize', type=int, default=84)
        parser.add_argument('--n-steps', type=int, default=100000, dest='n_steps')
        parser.add_argument('--dqn-hidden-size', type=int, default=256, dest='dqn_hidden_size')
        parser.add_argument('--target-update-interval', type=int, default=1, dest='target_update_interval')
        parser.add_argument('--target-update-tau', type=float, default=1.0, dest='target_update_tau')
        parser.add_argument('--momentum-tau', type=float, default=0.01, dest='momentum_tau')
        parser.add_argument('--batch-b', type=int, default=1, dest='batch_b')
        parser.add_argument('--batch-t', type=int, default=1, dest='batch_t')
        parser.add_argument('--jumps', type=int, default=5)
        parser.add_argument('--num-logs', type=int, default=50, dest='num_logs')
        parser.add_argument('--renormalize', type=int, default=1)
        parser.add_argument('--dueling', type=int, default=1)
        parser.add_argument('--replay-ratio', type=int, default=64, dest='replay_ratio')
        parser.add_argument('--dynamics-blocks', type=int, default=0, dest='dynamics_blocks')
        parser.add_argument('--residual-tm', type=float, default=0.0, dest='residual_tm')
        parser.add_argument('--n-step', type=int, default=10, dest='n_step')
        parser.add_argument('--batch-size', type=int, default=32, dest='batch_size')
        parser.add_argument('--norm-type', type=str, default='bn', choices=["bn", "ln", "in", "none"], dest='norm_type')
        parser.add_argument('--aug-prob', type=float, default=1.0, dest='aug_prob')
        parser.add_argument('--dropout', type=float, default=0.0)
        parser.add_argument('--spr', type=int, default=1)
        parser.add_argument('--distributional', type=int, default=1)
        parser.add_argument('--delta-clip', type=float, default=1.0, dest='delta_clip')
        parser.add_argument('--prioritized-replay', type=int, default=1, dest='prioritized_replay')
        parser.add_argument('--momentum-encoder', type=int, default=1, dest='momentum_encoder')
        parser.add_argument('--shared-encoder', type=int, default=0, dest='shared_encoder')
        parser.add_argument('--local-spr', type=int, default=0, dest='local_spr')
        parser.add_argument('--global-spr', type=int, default=1, dest='global_spr')
        parser.add_argument('--noisy-nets', type=int, default=1, dest='noisy_nets')
        parser.add_argument('--noisy-nets-std', type=float, default=0.1, dest='noisy_nets_std')
        parser.add_argument('--classifier', type=str, default='q_l1', dest='classifier', choices=["mlp", "bilinear", "q_l1", "q_l2", "none"])
        parser.add_argument('--final-classifier', type=str, default='linear', dest='final_classifier', choices=["mlp", "linear", "none"])
        parser.add_argument('--augmentation', type=str, nargs='+', default=["shift", "intensity"], dest='augmentation', choices=["none", "rrc", "affine", "crop", "blur", "shift", "intensity"])
        parser.add_argument('--q-l1-type', type=str, nargs='+', default=["value", "advantage"], dest='q_l1_type', choices=["noisy", "value", "advantage", "relu"])
        parser.add_argument('--target-augmentation', type=int, default=1, dest='target_augmentation')
        parser.add_argument('--eval-augmentation', type=int, default=0, dest='eval_augmentation')
        parser.add_argument('--reward-loss-weight', type=float, default=0.0, dest='reward_loss_weight')
        parser.add_argument('--model-rl-weight', type=float, default=0.0, dest='model_rl_weight')
        parser.add_argument('--model-spr-weight', type=float, default=5.0, dest='model_spr_weight')
        parser.add_argument('--t0-spr-loss-weight', type=float, default=0.0, dest='t0_spr_loss_weight')
        parser.add_argument('--eps-steps', type=int, default=2001, dest='eps_steps')
        parser.add_argument('--min-steps-learn', type=int, default=2000, dest='min_steps_learn')
        parser.add_argument('--eps-init', type=float, default=1.0, dest='eps_init')
        parser.add_argument('--eps-final', type=float, default=0.0, dest='eps_final')
        parser.add_argument('--final-eval-only', type=int, default=0, dest='final_eval_only')
        parser.add_argument('--time-offset', type=int, default=0, dest='time_offset')
        parser.add_argument('--project', type=str, default='mpr')
        parser.add_argument('--entity', type=str, default='abs-world-models')
        parser.add_argument('--cuda_idx', type=int, default=0)
        parser.add_argument('--max-grad-norm', type=float, default=10.0, dest='max_grad_norm')
        parser.add_argument('--clip_reward', type=float, default=1.0, dest='clip_reward')
        parser.add_argument('--reward_noise_std', type=float, default=0.0, dest='reward_noise_std')
        parser.add_argument('--reward_scale', type=float, default=1.0, dest='reward_scale')
        defaults = parser.parse_args()
    finally:
        sys.argv = original_argv
    return defaults


def _default_playvirtual_args() -> Namespace:
    original_argv = sys.argv
    sys.argv = ["sslrl-config"]
    try:
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parser.add_argument('--name', default='PlayVirtual')
        parser.add_argument('--game', default='ms_pacman')
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--grayscale', type=int, default=1)
        parser.add_argument('--framestack', type=int, default=4)
        parser.add_argument('--imagesize', type=int, default=84)
        parser.add_argument('--n-steps', type=int, default=100000, dest='n_steps')
        parser.add_argument('--dqn-hidden-size', type=int, default=256, dest='dqn_hidden_size')
        parser.add_argument('--target-update-interval', type=int, default=1, dest='target_update_interval')
        parser.add_argument('--target-update-tau', type=float, default=0.0, dest='target_update_tau')
        parser.add_argument('--momentum-tau', type=float, default=1.0, dest='momentum_tau')
        parser.add_argument('--batch-b', type=int, default=1, dest='batch_b')
        parser.add_argument('--batch-t', type=int, default=1, dest='batch_t')
        parser.add_argument('--jumps', type=int, default=9)
        parser.add_argument('--num-logs', type=int, default=10, dest='num_logs')
        parser.add_argument('--renormalize', type=int, default=1)
        parser.add_argument('--dueling', type=int, default=1)
        parser.add_argument('--replay-ratio', type=int, default=64)
        parser.add_argument('--dynamics-blocks', type=int, default=0)
        parser.add_argument('--residual-tm', type=int, default=0, dest='residual_tm')
        parser.add_argument('--n-step', type=int, default=10, dest='n_step')
        parser.add_argument('--batch-size', type=int, default=32, dest='batch_size')
        parser.add_argument('--tag', type=str, default='')
        parser.add_argument('--wandb-dir', type=str, default='./', dest='wandb_dir')
        parser.add_argument('--norm-type', type=str, default='bn', choices=["bn", "ln", "in", "none"], dest='norm_type')
        parser.add_argument('--aug-prob', type=float, default=1.0, dest='aug_prob')
        parser.add_argument('--dropout', type=float, default=0.0)
        parser.add_argument('--spr', type=int, default=1)
        parser.add_argument('--distributional', type=int, default=1)
        parser.add_argument('--delta-clip', type=float, default=1.0, dest='delta_clip')
        parser.add_argument('--prioritized-replay', type=int, default=1, dest='prioritized_replay')
        parser.add_argument('--momentum-encoder', type=int, default=1)
        parser.add_argument('--shared-encoder', type=int, default=0)
        parser.add_argument('--local-spr', type=int, default=0, dest='local_spr')
        parser.add_argument('--global-spr', type=int, default=1, dest='global_spr')
        parser.add_argument('--noisy-nets', type=int, default=1, dest='noisy_nets')
        parser.add_argument('--noisy-nets-std', type=float, default=0.5, dest='noisy_nets_std')
        parser.add_argument('--classifier', type=str, default='q_l1', dest='classifier', choices=["mlp", "bilinear", "q_l1", "q_l2", "none"])
        parser.add_argument('--final-classifier', type=str, default='linear', dest='final_classifier', choices=["mlp", "linear", "none"])
        parser.add_argument('--augmentation', type=str, nargs='+', default=["shift", "intensity"], dest='augmentation', choices=["none", "rrc", "affine", "crop", "blur", "shift", "intensity"])
        parser.add_argument('--q-l1-type', type=str, nargs='+', default=["value", "advantage"], dest='q_l1_type', choices=["noisy", "value", "advantage", "relu"])
        parser.add_argument('--target-augmentation', type=int, default=1, dest='target_augmentation')
        parser.add_argument('--eval-augmentation', type=int, default=0, dest='eval_augmentation')
        parser.add_argument('--reward-loss-weight', type=float, default=0.0, dest='reward_loss_weight')
        parser.add_argument('--model-rl-weight', type=float, default=0.0, dest='model_rl_weight')
        parser.add_argument('--model-spr-weight', type=float, default=5.0, dest='model_spr_weight')
        parser.add_argument('--t0-spr-loss-weight', type=float, default=0.0, dest='t0_spr_loss_weight')
        parser.add_argument('--eps-steps', type=int, default=2001, dest='eps_steps')
        parser.add_argument('--min-steps-learn', type=int, default=2000, dest='min_steps_learn')
        parser.add_argument('--eps-init', type=float, default=1.0, dest='eps_init')
        parser.add_argument('--eps-final', type=float, default=0.0, dest='eps_final')
        parser.add_argument('--final-eval-only', type=int, default=0, dest='final_eval_only')
        parser.add_argument('--time-offset', type=int, default=0, dest='time_offset')
        parser.add_argument('--project', type=str, default='PlayVirtual')
        parser.add_argument('--entity', type=str, default='abs-world-models')
        parser.add_argument('--cuda_idx', type=int, default=0)
        parser.add_argument('--max-grad-norm', type=float, default=10.0, dest='max_grad_norm')
        parser.add_argument('--clip_reward', type=int, default=1, dest='clip_reward')
        parser.add_argument('--reward_noise_std', type=float, default=0.0, dest='reward_noise_std')
        parser.add_argument('--reward_scale', type=float, default=1.0, dest='reward_scale')
        parser.add_argument('--public', action='store_true')
        parser.add_argument('--real-cycle', action='store_true', dest='real_cycle')
        parser.add_argument('--virtual-cycle', action='store_true', dest='virtual_cycle')
        parser.add_argument('--fp', action='store_true')
        parser.add_argument('--bp', action='store_true')
        parser.add_argument('--bp-mode', type=str, default='gt', dest='bp_mode')
        parser.add_argument('--rc-weight', type=float, default=0.0, dest='rc_weight')
        parser.add_argument('--vc-weight', type=float, default=1.0, dest='vc_weight')
        parser.add_argument('--fp-weight', type=float, default=1.0, dest='fp_weight')
        parser.add_argument('--bp-weight', type=float, default=0.0, dest='bp_weight')
        parser.add_argument('--cycle-step', type=int, default=9, dest='cycle_step')
        parser.add_argument('--aug-num', type=float, default=2.0, dest='aug_num')
        parser.add_argument('--space', type=str, default='y')
        parser.add_argument('--aug-type', type=str, default='random', dest='aug_type')
        parser.add_argument('--warmup', type=int, default=50000)
        parser.add_argument('--bp-warm', action='store_true', dest='bp_warm')
        parser.add_argument('--log_dir', type=str, default='./logs/playvirtual')
        defaults = parser.parse_args()
    finally:
        sys.argv = original_argv
    defaults.algorithm = "playvirtual"
    return defaults
def _normalize_game_name(raw_name: str) -> str:
    name = raw_name.lower()
    if "noframeskip" in name:
        name = name.split("noframeskip")[0]
    return name.replace("-v4", "").replace(" ", "").strip("-")


def _normalize_list_field(value):
    if value is None:
        return []
    if isinstance(value, str):
        normalized = value.replace(",", "-").replace(" ", "-")
        return [item for item in normalized.split("-") if item]
    return list(value)


def build_args(config: Dict[str, Any]) -> Namespace:
    algorithm = config.get("algorithm", {}).get("name", "").lower()
    if algorithm.startswith("rnd_rainbow") or algorithm.startswith("procgen_"):
        return _build_rainbow_family_args(config)
    if algorithm in {"rainbow", "rainbow_ssl", "rad_rainbow", "curl_rainbow", "curl_rainbow_a1_cutout", "curl_rainbow_a2_intensity", "curl_rainbow_a3_cutout_intensity", "curl_rainbow_a4_cutout_shift", "curl_rainbow_a5_intensity_shift",  "curl_rainbow_ssl", "atc_rainbow", "barlow_twins_rainbow", "vicreg_rainbow", "rnd_rainbow", "rainbow_coverage"}:
        return _build_rainbow_family_args(config)
    if algorithm in {"drq"}:
        return _build_drq_args(config)
    if algorithm in {"sac", "sac_images", "rnd_sac", "sacae", "rad_sac", "curl_sac", "spr_dmc", "atc_sac", "barlow_twins_sac", "vicreg_sac", "bbf_sac", "playvirtual_sac", "reward_pred_sac", "next_state_pred_sac", "drq_sac"}:
        return _build_rad_family_args(config)
    if algorithm == "atc":
        return _build_atc_args(config)
    if algorithm in {"spr", "spr_rainbow", "spr_rainbow_ssl"}:
        return _build_spr_args(config)
    if algorithm == "bbf":
        return _build_bbf_args(config)
    if algorithm == "playvirtual":
        return _build_playvirtual_args(config)
    raise ValueError(f"Unsupported algorithm '{algorithm}' in config")


def _build_rainbow_family_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_rainbow_args()

    env_cfg = cfg.get("environment", {})
    args.algorithm = cfg.get("algorithm", {}).get("name", "").lower()
    algorithm_name = cfg.get("algorithm", {}).get("name", "").lower()
    args.algorithm = algorithm_name
    # Name used for every objective-specific lookup. Procgen variants are named
    # "procgen_<atari name>"; without stripping the prefix, every name-keyed
    # branch below would miss and the objective would silently train as the
    # plain baseline (ssl_type = "none").
    base_name = algorithm_name[len("procgen_"):] if algorithm_name.startswith("procgen_") else algorithm_name
    game = env_cfg.get("game") or env_cfg.get("name") or args.game
    args.game = _normalize_game_name(game)
    args.seed = env_cfg.get("seed", cfg.get("algorithm", {}).get("runs", args.runs))
    args.history_length = env_cfg.get("frame_stack", args.history_length)

    training_cfg = cfg.get("training", {})
    args.T_max = training_cfg.get("total_steps", args.T_max)
    args.learn_start = training_cfg.get("warmup_steps", args.learn_start)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.memory_capacity = training_cfg.get("replay_capacity", args.memory_capacity)
    args.replay_frequency = training_cfg.get("replay_frequency", args.replay_frequency)
    args.learning_rate = training_cfg.get("learning_rate", args.learning_rate)
    args.discount = training_cfg.get("discount", args.discount)
    args.multi_step = training_cfg.get("multi_step", args.multi_step)
    args.target_update = training_cfg.get("target_update", args.target_update)
    args.atoms = training_cfg.get("atoms", args.atoms)
    args.V_min = training_cfg.get("v_min", args.V_min)
    args.V_max = training_cfg.get("v_max", args.V_max)
    args.priority_exponent = training_cfg.get("priority_alpha", args.priority_exponent)
    args.priority_weight = training_cfg.get("priority_beta", args.priority_weight)
    args.adam_eps = training_cfg.get("adam_eps", args.adam_eps)
    args.reward_clip = training_cfg.get("reward_clip", args.reward_clip)
    augmentation = training_cfg.get("augmentation")
    if augmentation is None and base_name == "rad_rainbow":
        augmentation = ["shift", "intensity"]
    args.augmentation = _normalize_list_field(augmentation)
    args.intensity_scale = training_cfg.get("intensity_scale", 0.1)
    args.evaluation_interval = training_cfg.get("evaluation_interval", args.evaluation_interval)
    args.evaluation_episodes = training_cfg.get("evaluation_episodes", args.evaluation_episodes)
    args.reward_scale = training_cfg.get("reward_scale", getattr(args, "reward_scale", 1.0))
    args.reward_noise_std = training_cfg.get("reward_noise_std", getattr(args, "reward_noise_std", 0.0))

    agent_cfg = cfg.get("agent", {})
    args.architecture = agent_cfg.get("architecture", args.architecture)
    args.hidden_size = agent_cfg.get("hidden_size", args.hidden_size)
    args.noisy_std = agent_cfg.get("noisy_std", args.noisy_std)

    algo_cfg = cfg.get("algorithm", {})
    args.runs = algo_cfg.get("runs", args.runs)

    ssl_type = cfg.get("algorithm", {}).get("ssl_type")
    if "curl" in base_name:
        args.ssl_type = "curl"
    elif base_name in {"rainbow_ssl", "curl_rainbow_ssl"}:
        args.ssl_type = ssl_type or "state"
    elif base_name == "atc_rainbow":
        args.ssl_type = ssl_type or "atc"
    elif base_name == "barlow_twins_rainbow":
        args.ssl_type = ssl_type or "barlow_twins"
    elif base_name == "vicreg_rainbow":
        args.ssl_type = ssl_type or "vicreg"
    else:
        args.ssl_type = "none"

    # Procgen-specific settings (level splits are fixed in procgen_env.py)
    if algorithm_name.startswith("procgen_"):
        for key, default in (
            ("procgen_distribution_mode", "easy"),
            ("procgen_grayscale", True),
            ("procgen_resolution", 64),
            ("procgen_use_backgrounds", True),
        ):
            setattr(args, key, env_cfg.get(key, getattr(args, key, default)))
        args.obs_resolution = args.procgen_resolution
        args.eval_test = cfg.get("logging", {}).get("eval_test", getattr(args, "eval_test", False))
        args.test_episodes = training_cfg.get("test_episodes", getattr(args, "test_episodes", 100))
        args.procgen_eval_max_steps = training_cfg.get(
            "procgen_eval_max_steps", getattr(args, "procgen_eval_max_steps", 200000)
        )

    # Coverage logging (opt-in; no effect on the agent or the reward)
    logging_cfg = cfg.get("logging", {})
    args.log_coverage = logging_cfg.get("log_coverage", getattr(args, "log_coverage", False))
    args.coverage_snapshot_interval = logging_cfg.get(
        "coverage_snapshot_interval", getattr(args, "coverage_snapshot_interval", 1000)
    )

    # RND exploration control
    if base_name.startswith("rnd_rainbow"):
        # int_coeff / ext_coeff from the RND reference implementation; not tuned.
        args.rnd_beta = agent_cfg.get("rnd_beta", getattr(args, "rnd_beta", 0.5))
        args.rnd_learning_rate = agent_cfg.get(
            "rnd_learning_rate", getattr(args, "rnd_learning_rate", 1e-4)
        )
        args.rnd_obs_norm_warmup = agent_cfg.get(
            "rnd_obs_norm_warmup", getattr(args, "rnd_obs_norm_warmup", 1000)
        )

    if "curl" in base_name:
        args.curl_latent_dim = agent_cfg.get("curl_latent_dim", getattr(args, "curl_latent_dim", 128))
        args.curl_temperature = agent_cfg.get("curl_temperature", getattr(args, "curl_temperature", 0.1))

    # Barlow Twins specific parameters
    if base_name == "barlow_twins_rainbow":
        args.ssl_lambda = agent_cfg.get("ssl_lambda", getattr(args, "ssl_lambda", 0.1))
        args.ssl_update_freq = agent_cfg.get("ssl_update_freq", getattr(args, "ssl_update_freq", 1))
        args.ssl_latent_dim = agent_cfg.get("ssl_latent_dim", getattr(args, "ssl_latent_dim", 128))
        args.ssl_proj_dim = agent_cfg.get("ssl_proj_dim", getattr(args, "ssl_proj_dim", 64))
        args.ssl_lambda_bt = agent_cfg.get("ssl_lambda_bt", getattr(args, "ssl_lambda_bt", 0.0051))

    # VICReg specific parameters
    if base_name == "vicreg_rainbow":
        args.ssl_lambda = agent_cfg.get("ssl_lambda", getattr(args, "ssl_lambda", 0.1))
        args.ssl_update_freq = agent_cfg.get("ssl_update_freq", getattr(args, "ssl_update_freq", 1))
        args.ssl_latent_dim = agent_cfg.get("ssl_latent_dim", getattr(args, "ssl_latent_dim", 128))
        args.ssl_proj_dim = agent_cfg.get("ssl_proj_dim", getattr(args, "ssl_proj_dim", 64))
        args.ssl_sim_coeff = agent_cfg.get("ssl_sim_coeff", getattr(args, "ssl_sim_coeff", 25.0))
        args.ssl_std_coeff = agent_cfg.get("ssl_std_coeff", getattr(args, "ssl_std_coeff", 25.0))
        args.ssl_cov_coeff = agent_cfg.get("ssl_cov_coeff", getattr(args, "ssl_cov_coeff", 1.0))

    # ATC-specific parameters
    if base_name == "atc_rainbow":
        atc_cfg = cfg.get("atc", {})
        args.min_steps_ul = atc_cfg.get("min_steps_ul", 50000)
        args.ul_delta_T = atc_cfg.get("ul_delta_T", 3)
        args.ul_batch_B = atc_cfg.get("ul_batch_B", 32)
        args.ul_batch_T = atc_cfg.get("ul_batch_T", 16)
        args.ul_random_shift_prob = atc_cfg.get("ul_random_shift_prob", 0.1)
        args.ul_random_shift_pad = atc_cfg.get("ul_random_shift_pad", 4)
        args.ul_latent_size = atc_cfg.get("ul_latent_size", 256)
        args.ul_anchor_hidden_sizes = atc_cfg.get("ul_anchor_hidden_sizes", 512)
        args.ul_learning_rate = atc_cfg.get("ul_learning_rate", 0.001)
        args.ul_clip_grad_norm = atc_cfg.get("ul_clip_grad_norm", 10.0)
        args.ul_target_update_tau = atc_cfg.get("ul_target_update_tau", 0.01)
        args.ul_target_update_interval = atc_cfg.get("ul_target_update_interval", 1)
        args.ul_update_schedule = atc_cfg.get("ul_update_schedule", "constant_1")

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", f"./logs/{algorithm_name}")
    args.log_interval = logging_cfg.get("log_interval", 10000)
    args.save_tb = logging_cfg.get("save_tb", False)
    args.save_video = logging_cfg.get("save_video", False)
    args.save_model = logging_cfg.get("save_model", True)

    device = cfg.get("device") or training_cfg.get("device")
    args.disable_cuda = str(device).lower() == "cpu" if device else args.disable_cuda

    return args


def _build_playvirtual_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_playvirtual_args()

    env_cfg = cfg.get("environment", {})
    args.algorithm = "playvirtual"
    game = env_cfg.get("game", args.game)
    args.game = _normalize_game_name(game)
    args.seed = env_cfg.get("seed", args.seed)
    args.grayscale = env_cfg.get("gray_scaling", env_cfg.get("grayscale", args.grayscale))
    args.framestack = env_cfg.get("frame_stack", args.framestack)
    args.imagesize = env_cfg.get("image_size", args.imagesize)
    args.reward_noise_std = env_cfg.get("reward_noise_std", args.reward_noise_std)
    args.reward_scale = env_cfg.get("reward_scale", args.reward_scale)
    args.clip_reward = env_cfg.get("clip_reward", args.clip_reward)

    training_cfg = cfg.get("training", {})
    args.n_steps = training_cfg.get("total_steps", args.n_steps)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.batch_b = training_cfg.get("batch_B", args.batch_b)
    args.batch_t = training_cfg.get("batch_T", args.batch_t)
    args.num_logs = training_cfg.get("num_logs", args.num_logs)
    args.replay_ratio = training_cfg.get("replay_ratio", args.replay_ratio)
    args.jumps = training_cfg.get("jumps", args.jumps)
    args.n_step = training_cfg.get("multi_step", args.n_step)
    args.target_update_interval = training_cfg.get("target_update_interval", args.target_update_interval)
    args.target_update_tau = training_cfg.get("target_update_tau", args.target_update_tau)
    args.momentum_tau = training_cfg.get("momentum_tau", args.momentum_tau)
    args.aug_prob = training_cfg.get("aug_prob", args.aug_prob)
    args.dropout = training_cfg.get("dropout", args.dropout)
    args.renormalize = training_cfg.get("renormalize", args.renormalize)
    args.dynamics_blocks = training_cfg.get("dynamics_blocks", args.dynamics_blocks)
    args.prioritized_replay = training_cfg.get("prioritized_replay", args.prioritized_replay)
    args.max_grad_norm = training_cfg.get("max_grad_norm", args.max_grad_norm)
    args.spr = training_cfg.get("spr", args.spr)
    args.distributional = training_cfg.get("distributional", args.distributional)
    args.delta_clip = training_cfg.get("delta_clip", args.delta_clip)
    args.noisy_nets = training_cfg.get("noisy_nets", args.noisy_nets)
    args.noisy_nets_std = training_cfg.get("noisy_std", args.noisy_nets_std)
    args.fp = training_cfg.get("fp", args.fp)
    args.bp = training_cfg.get("bp", args.bp)
    args.fp_weight = training_cfg.get("fp_weight", args.fp_weight)
    args.bp_weight = training_cfg.get("bp_weight", args.bp_weight)
    args.rc_weight = training_cfg.get("rc_weight", args.rc_weight)
    args.vc_weight = training_cfg.get("vc_weight", args.vc_weight)
    args.cycle_step = training_cfg.get("cycle_step", args.cycle_step)
    args.real_cycle = training_cfg.get("real_cycle", args.real_cycle)
    args.virtual_cycle = training_cfg.get("virtual_cycle", args.virtual_cycle)
    args.aug_num = training_cfg.get("aug_num", args.aug_num)
    args.space = training_cfg.get("space", args.space)
    args.aug_type = training_cfg.get("aug_type", args.aug_type)
    args.warmup = training_cfg.get("warmup", args.warmup)
    args.bp_warm = training_cfg.get("bp_warm", args.bp_warm)
    args.model_rl_weight = training_cfg.get("model_rl_weight", args.model_rl_weight)
    args.reward_loss_weight = training_cfg.get("reward_loss_weight", args.reward_loss_weight)
    args.model_spr_weight = training_cfg.get("model_spr_weight", args.model_spr_weight)
    args.t0_spr_loss_weight = training_cfg.get("t0_spr_loss_weight", args.t0_spr_loss_weight)
    args.time_offset = training_cfg.get("time_offset", args.time_offset)
    args.momentum_encoder = training_cfg.get("momentum_encoder", args.momentum_encoder)
    args.shared_encoder = training_cfg.get("shared_encoder", args.shared_encoder)
    args.local_spr = training_cfg.get("local_spr", args.local_spr)
    args.global_spr = training_cfg.get("global_spr", args.global_spr)
    args.momentum_tau = training_cfg.get("momentum_tau", args.momentum_tau)
    args.residual_tm = training_cfg.get("residual_tm", args.residual_tm)
    args.log_dir = training_cfg.get("log_dir", args.log_dir)

    if "augmentation" in training_cfg:
        aug = training_cfg["augmentation"]
        if isinstance(aug, str):
            aug = [aug]
        args.augmentation = aug

    if "q_l1_type" in training_cfg:
        qtype = training_cfg["q_l1_type"]
        if isinstance(qtype, str):
            qtype = [qtype]
        args.q_l1_type = qtype

    args.reward_noise_std = training_cfg.get("reward_noise_std", args.reward_noise_std)
    args.reward_scale = training_cfg.get("reward_scale", args.reward_scale)

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", args.log_dir)

    device = cfg.get("device") or training_cfg.get("device")
    if device:
        args.disable_cuda = str(device).lower() == "cpu"

    misc_cfg = cfg.get("misc", {})
    args.cuda_idx = misc_cfg.get("cuda_idx", args.cuda_idx)

    return args


def _build_drq_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_drq_args()

    env_cfg = cfg.get("environment", {})
    algorithm_name = cfg.get("algorithm", {}).get("name", "drq").lower()
    args.algorithm = algorithm_name
    args.game = env_cfg.get("game", getattr(args, "game", args.game))
    args.seed = env_cfg.get("seed", args.seed)
    args.history_length = env_cfg.get("frame_stack", getattr(args, "history_length", args.history_length))
    args.max_episode_length = env_cfg.get("max_episode_length", getattr(args, "max_episode_length", args.max_episode_length))

    training_cfg = cfg.get("training", {})
    args.train_steps = training_cfg.get("total_steps", args.train_steps)
    args.eval_freq = training_cfg.get("evaluation_interval", args.eval_freq)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.buffer_size = training_cfg.get("replay_capacity", args.buffer_size)
    args.lr = training_cfg.get("learning_rate", args.lr)
    args.adam_eps = training_cfg.get("adam_eps", args.adam_eps)
    args.discount = training_cfg.get("discount", args.discount)
    args.num_aug = training_cfg.get("num_aug", args.num_aug)
    args.intensity_scale = training_cfg.get("intensity_scale", args.intensity_scale)
    args.target_update_freq = training_cfg.get("target_update", args.target_update_freq)
    args.exploration_steps = training_cfg.get("exploration_steps", args.exploration_steps)
    args.n_step = training_cfg.get("multi_step", args.n_step)
    args.min_replay_size = training_cfg.get("min_replay_size", args.min_replay_size)
    args.reward_clip = training_cfg.get("reward_clip", args.reward_clip)

    agent_cfg = cfg.get("agent", {})
    if "exploration_start" in agent_cfg:
        args.exploration_start = agent_cfg["exploration_start"]
    if "exploration_end" in agent_cfg:
        args.exploration_end = agent_cfg["exploration_end"]

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", f"./logs/{algorithm_name}")

    args.reward_scale = training_cfg.get("reward_scale", getattr(args, "reward_scale", 1.0))
    args.reward_noise_std = training_cfg.get("reward_noise_std", getattr(args, "reward_noise_std", 0.0))

    device = cfg.get("device") or training_cfg.get("device") or env_cfg.get("device")
    if device:
        args.device = device

    return args


def _build_rad_family_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_rad_args()

    env_cfg = cfg.get("environment", {})
    algorithm = cfg.get("algorithm", {}).get("name", "rad_sac").lower()
    args.algorithm = algorithm
    args.domain_name = env_cfg.get("domain_name", args.domain_name)
    args.task_name = env_cfg.get("task_name", args.task_name)
    args.pre_transform_image_size = env_cfg.get("pre_transform_image_size", args.pre_transform_image_size)
    args.image_size = env_cfg.get("image_size", args.image_size)
    args.action_repeat = env_cfg.get("action_repeat", args.action_repeat)
    args.frame_stack = env_cfg.get("frame_stack", args.frame_stack)
    args.seed = env_cfg.get("seed", args.seed)

    training_cfg = cfg.get("training", {})
    args.num_train_steps = training_cfg.get("total_steps", args.num_train_steps)
    args.init_steps = training_cfg.get("warmup_steps", args.init_steps)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.replay_buffer_capacity = training_cfg.get("replay_capacity", args.replay_buffer_capacity)
    args.eval_freq = training_cfg.get("evaluation_interval", getattr(args, "eval_freq", args.eval_freq))
    args.discount = training_cfg.get("discount", args.discount)
    args.actor_update_freq = training_cfg.get("actor_update_frequency", training_cfg.get("actor_update_every_n_train_steps", getattr(args, "actor_update_freq", None)))
    args.critic_target_update_freq = training_cfg.get("critic_target_update_frequency", training_cfg.get("critic_target_update_every_n_train_steps", getattr(args, "critic_target_update_freq", None)))
    args.actor_update_every_n_train_steps = training_cfg.get("actor_update_every_n_train_steps", getattr(args, "actor_update_freq", None))
    args.critic_target_update_every_n_train_steps = training_cfg.get("critic_target_update_every_n_train_steps", getattr(args, "critic_target_update_freq", None))
    args.critic_tau = training_cfg.get("critic_tau", args.critic_tau)
    args.init_temperature = training_cfg.get("init_temperature", args.init_temperature)
    args.alpha_lr = training_cfg.get("alpha_lr", args.alpha_lr)
    args.alpha_beta = training_cfg.get("alpha_beta", args.alpha_beta)
    args.actor_lr = training_cfg.get("actor_lr", args.actor_lr)
    args.actor_beta = training_cfg.get("actor_beta", args.actor_beta)
    args.critic_lr = training_cfg.get("critic_lr", args.critic_lr)
    args.critic_beta = training_cfg.get("critic_beta", args.critic_beta)
    args.encoder_lr = training_cfg.get("encoder_lr", args.encoder_lr)
    args.encoder_tau = training_cfg.get("encoder_tau", args.encoder_tau)
    args.data_augs = training_cfg.get("data_augs", args.data_augs)
    if "augmentation" in training_cfg:
        args.augmentation = _normalize_list_field(training_cfg.get("augmentation"))
    else:
        args.augmentation = _normalize_list_field(
            training_cfg.get("spr_augs", getattr(args, "augmentation", ["shift", "intensity"]))
        )
    if algorithm == "bbf_sac":
        args.augmentation = []
    args.aug_prob = training_cfg.get("aug_prob", getattr(args, "aug_prob", 1.0))
    args.target_augmentation = training_cfg.get(
        "target_augmentation", getattr(args, "target_augmentation", 1)
    )
    args.eval_augmentation = training_cfg.get(
        "eval_augmentation", getattr(args, "eval_augmentation", 0)
    )
    args.jumps = training_cfg.get(
        "jumps",
        training_cfg.get("spr_horizon", getattr(args, "jumps", getattr(args, "spr_horizon", 5))),
    )
    args.momentum_tau = training_cfg.get(
        "momentum_tau", training_cfg.get("spr_tau", getattr(args, "momentum_tau", 0.01))
    )
    args.momentum_encoder = training_cfg.get(
        "momentum_encoder", getattr(args, "momentum_encoder", 1)
    )
    args.shared_encoder = training_cfg.get("shared_encoder", getattr(args, "shared_encoder", 0))
    args.local_spr = training_cfg.get("local_spr", getattr(args, "local_spr", 0))
    args.global_spr = training_cfg.get("global_spr", getattr(args, "global_spr", 1))
    args.classifier = training_cfg.get("classifier", getattr(args, "classifier", "q_l1"))
    args.final_classifier = training_cfg.get(
        "final_classifier", getattr(args, "final_classifier", "linear")
    )
    if "q_l1_type" in training_cfg:
        args.q_l1_type = _normalize_list_field(training_cfg.get("q_l1_type"))
    else:
        args.q_l1_type = _normalize_list_field(getattr(args, "q_l1_type", ["value", "advantage"]))
    args.reward_loss_weight = training_cfg.get(
        "reward_loss_weight", getattr(args, "reward_loss_weight", 0.0)
    )
    args.model_rl_weight = training_cfg.get(
        "model_rl_weight", getattr(args, "model_rl_weight", 0.0)
    )
    args.model_spr_weight = training_cfg.get(
        "model_spr_weight",
        training_cfg.get("spr_weight", getattr(args, "model_spr_weight", getattr(args, "spr_weight", 5.0))),
    )
    if algorithm == "playvirtual_sac" and "model_spr_weight" not in training_cfg and "spr_weight" not in training_cfg:
        args.model_spr_weight = 0.0
    args.t0_spr_loss_weight = training_cfg.get(
        "t0_spr_loss_weight", getattr(args, "t0_spr_loss_weight", 0.0)
    )
    args.dynamics_blocks = training_cfg.get(
        "dynamics_blocks", getattr(args, "dynamics_blocks", 0)
    )
    args.residual_tm = training_cfg.get("residual_tm", getattr(args, "residual_tm", 0.0))
    args.norm_type = training_cfg.get("norm_type", getattr(args, "norm_type", "bn"))
    args.renormalize = training_cfg.get("renormalize", getattr(args, "renormalize", 1))
    args.time_offset = training_cfg.get("time_offset", getattr(args, "time_offset", 0))
    args.spr_augs = training_cfg.get(
        "spr_augs",
        "-".join(args.augmentation) if args.augmentation else getattr(args, "spr_augs", ""),
    )
    args.spr_weight = training_cfg.get(
        "spr_weight",
        getattr(args, "spr_weight", args.model_spr_weight + args.t0_spr_loss_weight),
    )
    args.spr_proj_dim = training_cfg.get("spr_proj_dim", getattr(args, "spr_proj_dim", 256))
    args.spr_pred_dim = training_cfg.get("spr_pred_dim", getattr(args, "spr_pred_dim", 256))
    args.spr_tau = training_cfg.get("spr_tau", getattr(args, "spr_tau", args.momentum_tau))
    args.spr_horizon = training_cfg.get("spr_horizon", getattr(args, "spr_horizon", args.jumps))
    args.spr_loss = training_cfg.get("spr_loss", getattr(args, "spr_loss", "cosine"))
    args.reward_scale = training_cfg.get("reward_scale", getattr(args, "reward_scale", 1.0))
    args.reward_noise_std = training_cfg.get("reward_noise_std", getattr(args, "reward_noise_std", 0.0))
    args.decoder_lr = training_cfg.get("decoder_lr", getattr(args, "decoder_lr", 1e-3))
    args.decoder_update_every_n_train_steps = training_cfg.get(
        "decoder_update_every_n_train_steps", getattr(args, "decoder_update_every_n_train_steps", 1)
    )
    args.decoder_latent_lambda = training_cfg.get("decoder_latent_lambda", getattr(args, "decoder_latent_lambda", 1e-6))
    args.decoder_weight_lambda = training_cfg.get("decoder_weight_lambda", getattr(args, "decoder_weight_lambda", 1e-7))
    args.reward_pred_weight = training_cfg.get("reward_pred_weight", getattr(args, "reward_pred_weight", 0.0))
    args.next_state_pred_weight = training_cfg.get(
        "next_state_pred_weight", getattr(args, "next_state_pred_weight", 0.0)
    )
    args.next_state_pred_latent_lambda = training_cfg.get(
        "next_state_pred_latent_lambda", getattr(args, "next_state_pred_latent_lambda", 1e-6)
    )
    args.next_state_pred_weight_lambda = training_cfg.get(
        "next_state_pred_weight_lambda", getattr(args, "next_state_pred_weight_lambda", 1e-7)
    )
    if algorithm == "playvirtual_sac":
        args.fp = training_cfg.get("fp", getattr(args, "fp", True))
        args.bp = training_cfg.get("bp", getattr(args, "bp", False))
        args.bp_mode = training_cfg.get("bp_mode", getattr(args, "bp_mode", "gt"))
        args.real_cycle = training_cfg.get("real_cycle", getattr(args, "real_cycle", False))
        args.virtual_cycle = training_cfg.get("virtual_cycle", getattr(args, "virtual_cycle", True))
        args.fp_weight = training_cfg.get("fp_weight", getattr(args, "fp_weight", 1.0))
        args.bp_weight = training_cfg.get("bp_weight", getattr(args, "bp_weight", 0.0))
        args.rc_weight = training_cfg.get("rc_weight", getattr(args, "rc_weight", 0.0))
        args.vc_weight = training_cfg.get("vc_weight", getattr(args, "vc_weight", 1.0))
        args.cycle_step = training_cfg.get("cycle_step", getattr(args, "cycle_step", args.jumps))
        args.aug_num = training_cfg.get("aug_num", getattr(args, "aug_num", 2.0))
        args.space = training_cfg.get("space", getattr(args, "space", "y"))
        args.aug_type = training_cfg.get("aug_type", getattr(args, "aug_type", "random"))
        args.warmup = training_cfg.get("warmup", getattr(args, "warmup", 50000))
        args.bp_warm = training_cfg.get("bp_warm", getattr(args, "bp_warm", False))
    if algorithm == "drq_sac":
        args.shift_pad = training_cfg.get("shift_pad", getattr(args, "shift_pad", 4))
        args.drq_k = training_cfg.get("drq_k", getattr(args, "drq_k", 2))
        args.drq_m = training_cfg.get("drq_m", getattr(args, "drq_m", 2))
    if algorithm == "atc_sac":
        atc_cfg = cfg.get("atc", {})
        args.min_steps_ul = training_cfg.get("min_steps_ul", atc_cfg.get("min_steps_ul", 50000))
        args.ul_delta_T = training_cfg.get("ul_delta_T", atc_cfg.get("ul_delta_T", 3))
        args.ul_batch_B = training_cfg.get("ul_batch_B", atc_cfg.get("ul_batch_B", None))
        args.ul_batch_T = training_cfg.get("ul_batch_T", atc_cfg.get("ul_batch_T", 16))
        args.ul_random_shift_prob = training_cfg.get(
            "ul_random_shift_prob", atc_cfg.get("ul_random_shift_prob", 0.1)
        )
        args.ul_random_shift_pad = training_cfg.get(
            "ul_random_shift_pad", atc_cfg.get("ul_random_shift_pad", 4)
        )
        args.ul_latent_size = training_cfg.get("ul_latent_size", atc_cfg.get("ul_latent_size", 256))
        args.ul_anchor_hidden_sizes = training_cfg.get(
            "ul_anchor_hidden_sizes", atc_cfg.get("ul_anchor_hidden_sizes", 512)
        )
        args.ul_learning_rate = training_cfg.get(
            "ul_learning_rate", atc_cfg.get("ul_learning_rate", 1e-3)
        )
        args.ul_clip_grad_norm = training_cfg.get(
            "ul_clip_grad_norm", atc_cfg.get("ul_clip_grad_norm", 10.0)
        )
        args.ul_target_update_tau = training_cfg.get(
            "ul_target_update_tau", atc_cfg.get("ul_target_update_tau", 0.01)
        )
        args.ul_target_update_interval = training_cfg.get(
            "ul_target_update_interval", atc_cfg.get("ul_target_update_interval", 1)
        )
        args.ul_update_schedule = training_cfg.get(
            "ul_update_schedule", atc_cfg.get("ul_update_schedule", "constant_1")
        )
        args.atc_loss_weight = training_cfg.get(
            "atc_loss_weight", atc_cfg.get("atc_loss_weight", 1.0)
        )
    if algorithm == "bbf_sac":
        bbf_sac_cfg = cfg.get("bbf_sac", {})
        args.reset_every = training_cfg.get("reset_every", bbf_sac_cfg.get("reset_every", 40000))
        args.bbf_reset_alpha = bbf_sac_cfg.get("reset_alpha", getattr(args, "bbf_reset_alpha", 0.5))
        args.bbf_optimizer_weight_decay = bbf_sac_cfg.get(
            "optimizer_weight_decay",
            getattr(args, "bbf_optimizer_weight_decay", 0.1),
        )
        args.bbf_optimizer_eps = bbf_sac_cfg.get(
            "optimizer_eps",
            getattr(args, "bbf_optimizer_eps", 1.5e-4),
        )
        args.bbf_shift_pad = bbf_sac_cfg.get("shift_pad", getattr(args, "bbf_shift_pad", 4))
        args.bbf_noise_scale = bbf_sac_cfg.get(
            "noise_scale",
            getattr(args, "bbf_noise_scale", 0.05),
        )
        args.bbf_noise_clip = bbf_sac_cfg.get(
            "noise_clip",
            getattr(args, "bbf_noise_clip", 2.0),
        )

    agent_cfg = cfg.get("agent", {})
    args.hidden_dim = agent_cfg.get("hidden_dim", args.hidden_dim)
    args.encoder_feature_dim = agent_cfg.get("encoder_feature_dim", args.encoder_feature_dim)
    args.num_layers = agent_cfg.get("num_layers", args.num_layers)
    args.num_filters = agent_cfg.get("num_filters", args.num_filters)
    args.encoder_type = agent_cfg.get("encoder_type", getattr(args, "encoder_type", "pixel"))
    args.detach_encoder = agent_cfg.get("detach_encoder", args.detach_encoder)
    args.decoder_latent_lambda = agent_cfg.get("decoder_latent_lambda", args.decoder_latent_lambda)
    args.decoder_weight_lambda = agent_cfg.get("decoder_weight_lambda", args.decoder_weight_lambda)
    # CURL-specific defaults (safe to set for all RAD-family agents)
    args.curl_latent_dim = agent_cfg.get("curl_latent_dim", getattr(args, "curl_latent_dim", 50))
    args.cpc_update_every_n_train_steps = agent_cfg.get(
        "cpc_update_every_n_train_steps", getattr(args, "cpc_update_every_n_train_steps", 1)
    )

    if algorithm in {"barlow_twins_sac", "vicreg_sac"}:
        section_name = "barlow_twins" if algorithm == "barlow_twins_sac" else "vicreg"
        ssl_cfg = cfg.get(section_name, {})
        args.ssl_lambda = training_cfg.get(
            "ssl_lambda", ssl_cfg.get("loss_weight", agent_cfg.get("ssl_lambda", 0.1))
        )
        args.ssl_update_freq = training_cfg.get(
            "ssl_update_freq", ssl_cfg.get("update_frequency", agent_cfg.get("ssl_update_freq", 1))
        )
        args.ssl_warmup_steps = training_cfg.get(
            "ssl_warmup_steps", ssl_cfg.get("warmup_steps", agent_cfg.get("ssl_warmup_steps", 0))
        )
        args.ssl_latent_dim = ssl_cfg.get(
            "latent_dim", agent_cfg.get("ssl_latent_dim", 128)
        )
        args.ssl_proj_dim = ssl_cfg.get(
            "projection_dim", agent_cfg.get("ssl_proj_dim", 64)
        )
        args.ssl_learning_rate = ssl_cfg.get(
            "learning_rate", agent_cfg.get("ssl_learning_rate", args.encoder_lr)
        )
        args.ssl_grad_clip = ssl_cfg.get(
            "grad_clip", agent_cfg.get("ssl_grad_clip", 10.0)
        )
        args.ssl_data_augs = ssl_cfg.get(
            "data_augs", agent_cfg.get("ssl_data_augs", "crop")
        )
        if algorithm == "barlow_twins_sac":
            args.ssl_lambda_bt = ssl_cfg.get(
                "redundancy_coeff", agent_cfg.get("ssl_lambda_bt", 0.0051)
            )
        else:
            args.ssl_sim_coeff = ssl_cfg.get(
                "similarity_coeff", agent_cfg.get("ssl_sim_coeff", 25.0)
            )
            args.ssl_std_coeff = ssl_cfg.get(
                "variance_coeff", agent_cfg.get("ssl_std_coeff", 25.0)
            )
            args.ssl_cov_coeff = ssl_cfg.get(
                "covariance_coeff", agent_cfg.get("ssl_cov_coeff", 1.0)
            )

    if algorithm == "rnd_sac":
        # int_coeff / ext_coeff from the RND reference implementation; not tuned.
        args.rnd_beta = agent_cfg.get("rnd_beta", getattr(args, "rnd_beta", 0.5))
        args.rnd_learning_rate = agent_cfg.get("rnd_learning_rate", getattr(args, "rnd_learning_rate", 1e-4))
        args.rnd_obs_norm_warmup = agent_cfg.get("rnd_obs_norm_warmup", getattr(args, "rnd_obs_norm_warmup", 1000))

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", args.work_dir)
    args.log_interval = logging_cfg.get("log_interval", args.log_interval)
    args.log_every_n_train_steps = logging_cfg.get(
        "log_every_n_train_steps",
        getattr(args, "log_every_n_train_steps", logging_cfg.get("log_interval", 1)),
    )
    args.save_tb = logging_cfg.get("save_tb", args.save_tb)
    args.save_video = logging_cfg.get("save_video", args.save_video)
    args.save_model = logging_cfg.get("save_model", args.save_model)

    args.agent = algorithm
    args.work_dir = args.log_dir

    return args


def _build_spr_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_spr_args()

    env_cfg = cfg.get("environment", {})
    algorithm = cfg.get("algorithm", {}).get("name", "spr").lower()
    args.algorithm = algorithm
    args.game = env_cfg.get("game", args.game)
    args.seed = env_cfg.get("seed", args.seed)
    args.grayscale = env_cfg.get("grayscale", args.grayscale)
    args.framestack = env_cfg.get("frame_stack", args.framestack)
    args.imagesize = env_cfg.get("image_size", args.imagesize)

    training_cfg = cfg.get("training", {})
    args.n_steps = training_cfg.get("total_steps", args.n_steps)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.batch_b = training_cfg.get("batch_B", args.batch_b)
    args.batch_t = training_cfg.get("batch_T", args.batch_t)
    args.num_logs = training_cfg.get("num_logs", args.num_logs)
    args.replay_ratio = training_cfg.get("replay_ratio", args.replay_ratio)
    args.jumps = training_cfg.get("jumps", args.jumps)
    args.n_step = training_cfg.get("multi_step", args.n_step)
    args.target_update_interval = training_cfg.get("target_update_interval", args.target_update_interval)
    args.target_update_tau = training_cfg.get("target_update_tau", args.target_update_tau)
    args.momentum_tau = training_cfg.get("momentum_tau", args.momentum_tau)
    args.aug_prob = training_cfg.get("aug_prob", args.aug_prob)
    args.dropout = training_cfg.get("dropout", args.dropout)
    args.renormalize = training_cfg.get("renormalize", args.renormalize)
    args.dynamics_blocks = training_cfg.get("dynamics_blocks", args.dynamics_blocks)
    args.prioritized_replay = training_cfg.get("prioritized_replay", args.prioritized_replay)
    args.max_grad_norm = training_cfg.get("max_grad_norm", args.max_grad_norm)
    args.n_step = training_cfg.get("multi_step", args.n_step)

    if "augmentation" in training_cfg:
        aug = training_cfg["augmentation"]
        if isinstance(aug, str):
            aug = [aug]
        args.augmentation = aug

    if "q_l1_type" in training_cfg:
        qtype = training_cfg["q_l1_type"]
        if isinstance(qtype, str):
            qtype = [qtype]
        args.q_l1_type = qtype

    args.reward_noise_std = training_cfg.get("reward_noise_std", args.reward_noise_std)
    args.reward_scale = training_cfg.get("reward_scale", args.reward_scale)

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", f"./logs/{algorithm}")

    misc_cfg = cfg.get("misc", {})
    args.cuda_idx = misc_cfg.get("cuda_idx", args.cuda_idx)

    return args


def _build_atc_args(config: Dict[str, Any]) -> Namespace:
    cfg = copy.deepcopy(config)
    args = _default_atc_args()

    env_cfg = cfg.get("environment", {})
    algorithm_name = cfg.get("algorithm", {}).get("name", "atc").lower()
    args.algorithm = algorithm_name

    game = env_cfg.get("game") or env_cfg.get("name") or args.game
    args.game = _normalize_game_name(game)
    args.seed = env_cfg.get("seed", args.seed)

    training_cfg = cfg.get("training", {})
    args.T_max = training_cfg.get("total_steps", getattr(args, "T_max", 0))
    args.learn_start = training_cfg.get("warmup_steps", getattr(args, "learn_start", 20000))
    args.evaluation_interval = training_cfg.get("evaluation_interval", getattr(args, "evaluation_interval", 100000))
    args.reward_noise_std = training_cfg.get("reward_noise_std", getattr(args, "reward_noise_std", 0.0))
    args.reward_scale = training_cfg.get("reward_scale", getattr(args, "reward_scale", 1.0))

    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", "./logs/atc")
    args.log_interval = logging_cfg.get("log_interval", getattr(args, "log_interval", args.evaluation_interval))
    args.save_tb = logging_cfg.get("save_tb", getattr(args, "save_tb", False))
    args.save_video = logging_cfg.get("save_video", getattr(args, "save_video", False))
    args.save_model = logging_cfg.get("save_model", getattr(args, "save_model", True))

    device_cfg = cfg.get("device") or training_cfg.get("device") or env_cfg.get("device")
    if device_cfg:
        args.disable_cuda = str(device_cfg).lower() == "cpu"

    return args


def _default_bbf_args() -> Namespace:
    """Default arguments for BBF."""
    args = Namespace()

    # Environment
    args.game = 'BankHeist'
    args.seed = 8231
    args.history_length = 4

    # Training
    args.T_max = 102000
    args.batch_size = 32
    args.learning_rate = 1e-4
    args.critic_ema_decay = 0.995
    args.norm_clip = 10

    # BBF-specific
    args.hiddens = 2048
    args.scale_width = 4
    args.atoms = 51
    args.V_min = -10
    args.V_max = 10
    args.initial_discount = 0.97
    args.final_discount = 0.997
    args.initial_n = 10
    args.final_n = 3
    args.reset_every = 40000
    args.prefetch_cap = 1

    # Evaluation
    args.evaluation_interval = 10000
    args.evaluation_episodes = 10
    args.num_envs = 1
    args.render = False

    # Logging
    args.log_dir = './logs/bbf'
    args.use_wandb = False
    args.wandb_project = 'Atari-100k-BBF'

    # Device
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.disable_cuda = False

    return args


def _build_bbf_args(config: Dict[str, Any]) -> Namespace:
    """Build args namespace for BBF algorithm."""
    cfg = copy.deepcopy(config)
    args = _default_bbf_args()

    # Environment configuration
    env_cfg = cfg.get("environment", {})
    args.algorithm = "bbf"
    args.game = env_cfg.get("game") or env_cfg.get("name") or args.game
    args.seed = env_cfg.get("seed", args.seed)
    args.history_length = env_cfg.get("frame_stack", args.history_length)

    # Training configuration
    training_cfg = cfg.get("training", {})
    args.T_max = training_cfg.get("total_steps", args.T_max)
    args.batch_size = training_cfg.get("batch_size", args.batch_size)
    args.learning_rate = training_cfg.get("learning_rate", args.learning_rate)
    args.critic_ema_decay = training_cfg.get("critic_ema_decay", args.critic_ema_decay)
    args.norm_clip = training_cfg.get("norm_clip", args.norm_clip)
    args.reset_every = training_cfg.get("reset_every", args.reset_every)

    # Agent configuration
    agent_cfg = cfg.get("agent", {})
    args.hiddens = agent_cfg.get("hiddens", args.hiddens)
    args.scale_width = agent_cfg.get("scale_width", args.scale_width)
    args.atoms = agent_cfg.get("atoms", args.atoms)
    args.V_min = agent_cfg.get("v_min", args.V_min)
    args.V_max = agent_cfg.get("v_max", args.V_max)

    # BBF-specific configuration
    bbf_cfg = cfg.get("bbf", {})
    args.initial_discount = bbf_cfg.get("initial_discount", args.initial_discount)
    args.final_discount = bbf_cfg.get("final_discount", args.final_discount)
    args.initial_n = bbf_cfg.get("initial_n", args.initial_n)
    args.final_n = bbf_cfg.get("final_n", args.final_n)
    args.prefetch_cap = bbf_cfg.get("prefetch_cap", args.prefetch_cap)

    # Reward perturbations
    args.reward_noise_std = training_cfg.get("reward_noise_std", 0.0)
    args.reward_scale = training_cfg.get("reward_scale", 1.0)

    # Evaluation configuration
    args.evaluation_interval = training_cfg.get("evaluation_interval", args.evaluation_interval)
    args.evaluation_episodes = training_cfg.get("evaluation_episodes", args.evaluation_episodes)
    args.num_envs = training_cfg.get("num_envs", args.num_envs)
    args.render = training_cfg.get("render", args.render)

    # Logging configuration
    logging_cfg = cfg.get("logging", {})
    args.log_dir = logging_cfg.get("log_dir", args.log_dir)
    args.use_wandb = logging_cfg.get("use_wandb", args.use_wandb)
    args.wandb_project = logging_cfg.get("wandb_project", args.wandb_project)

    # Device configuration
    device_cfg = cfg.get("device") or training_cfg.get("device") or env_cfg.get("device")
    if device_cfg:
        args.disable_cuda = str(device_cfg).lower() == "cpu"
        args.device = torch.device('cpu' if args.disable_cuda else 'cuda')

    return args
