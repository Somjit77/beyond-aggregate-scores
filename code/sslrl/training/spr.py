"""Config-driven runner for SPR (Self-Predictive Representations) on Atari."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rlpyt.envs.atari.atari_env import AtariTrajInfo
from rlpyt.samplers.serial.sampler import SerialSampler
from rlpyt.utils.logging.context import logger_context

from sslrl.agents.spr_agent import SPRAgent
from sslrl.agents.spr_algos import SPRCategoricalDQN
from sslrl.models.spr_models import SPRCatDqnModel
from sslrl.utils.rlpyt_utils import MinibatchRlEvalCustom, OneToOneSerialEvalCollector
from sslrl.utils.spr_atari_envs import AtariEnv
from sslrl.utils.utils import set_config


def build_and_train(game: str = "pong", run_ID: int = 0, cuda_idx: int = 0, args=None):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = set_config(args, game)

    sampler = SerialSampler(
        EnvCls=AtariEnv,
        TrajInfoCls=AtariTrajInfo,
        env_kwargs=config["env"],
        eval_env_kwargs=config["eval_env"],
        batch_T=config['sampler']['batch_T'],
        batch_B=config['sampler']['batch_B'],
        max_decorrelation_steps=0,
        eval_CollectorCls=OneToOneSerialEvalCollector,
        eval_n_envs=config["sampler"]["eval_n_envs"],
        eval_max_steps=config['sampler']['eval_max_steps'],
        eval_max_trajectories=config["sampler"]["eval_max_trajectories"],
    )

    args.discount = config["algo"]["discount"]
    algo = SPRCategoricalDQN(
        optim_kwargs=config["optim"],
        jumps=args.jumps,
        reward_noise_std=args.reward_noise_std,
        reward_scale=args.reward_scale,
        **config["algo"],
    )
    agent = SPRAgent(ModelCls=SPRCatDqnModel, model_kwargs=config["model"], **config["agent"])

    name = "dqn_" + game
    base_log_dir = Path(getattr(args, "log_dir", "./logs/spr")).expanduser().resolve()
    if args.augmentation == ['none']:
        run_dir = base_log_dir / f"spr_no_aug-{game}-{args.seed}-noise-{args.reward_noise_std}-scale-{args.reward_scale}"
    else:
        run_dir = base_log_dir / f"spr-{game}-{args.seed}-noise-{args.reward_noise_std}-scale-{args.reward_scale}"
    run_dir.mkdir(parents=True, exist_ok=True)

    runner = MinibatchRlEvalCustom(
        algo=algo,
        agent=agent,
        sampler=sampler,
        n_steps=args.n_steps,
        affinity=dict(cuda_idx=cuda_idx),
        log_interval_steps=max(1, args.n_steps // max(1, args.num_logs)),
        seed=args.seed,
        final_eval_only=bool(args.final_eval_only),
        log_dir=str(run_dir),
    )

    with logger_context(str(run_dir), run_ID, name, dict(game=game), snapshot_mode="last", override_prefix=True):
        runner.train()


def train(args) -> None:
    cuda_idx = getattr(args, "cuda_idx", 0)
    build_and_train(game=args.game, cuda_idx=cuda_idx, args=args)


def run_from_config(config_path: str | Path) -> None:
    from sslrl.config import build_args, load_config

    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
