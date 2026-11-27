"""Config-driven runner for ATC / UL (also known as ATC) on Atari."""

from __future__ import annotations

import copy
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import torch

try:  # Optional dependency chain
    from rlpyt.envs.atari.atari_env import AtariTrajInfo
    from rlpyt.samplers.parallel.cpu.collectors import CpuResetCollector
    from rlpyt.samplers.serial.sampler import SerialSampler
    from rlpyt.runners.minibatch_rl import MinibatchRlEval
    from rlpyt.ul.agents.atari_dqn_agent import AtariDqnAgent
    from rlpyt.ul.algos.rl_with_ul.dqn_with_ul import DqnUl
    from rlpyt.ul.envs.atari import AtariEnv84
    from rlpyt.utils.launching.affinity import affinity_from_code
    from rlpyt.utils.logging.context import logger_context
    from rlpyt.ul.experiments.rl_with_ul.configs.atari_dqn_ul import configs
    from rlpyt.envs.base import EnvStep
except ModuleNotFoundError as exc:  # pragma: no cover - optional
    raise ModuleNotFoundError(
        "ATC pipeline requires rlpyt and associated UL modules."
    ) from exc

from sslrl.utils.atari_envs import Env


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(f"[{timestamp}] {message}")


class AtariEnv84WithRewardMod(AtariEnv84):
    """Apply reward noise/scale during training only."""

    def __init__(self, reward_noise_std=0.0, reward_scale=1.0, training_mode=True, **kwargs):
        super().__init__(**kwargs)
        self.reward_noise_std = reward_noise_std
        self.reward_scale = reward_scale
        self.training_mode = training_mode

    def step(self, action):  # type: ignore[override]
        env_step = super().step(action)
        if not self.training_mode:
            return env_step

        reward = env_step.reward
        if self.reward_noise_std > 0:
            reward += np.random.normal(0, self.reward_noise_std)
        reward = self.reward_scale * reward
        if (
            self.reward_scale == 1.0
            and self.reward_noise_std == 0.0
            and self._clip_reward
        ):
            reward = np.sign(reward)
        return EnvStep(env_step.observation, reward, env_step.done, env_step.env_info)


class MetricsRecorder:
    """Mirror Rainbow-style metrics for UL."""

    def __init__(self, args, agent, results_dir, val_states):
        self.args = args
        self.agent = agent
        self.results_dir = results_dir
        self.val_states = val_states
        self.metrics = {
            "steps": [],
            "rewards": [],
            "Qs": [],
            "best_avg_reward": -float("inf"),
        }
        self.train_metrics = {"episodes": [], "rewards": []}
        self._episode_counter = 0

    def record_training_trajs(self, traj_infos):
        for info in traj_infos:
            reward = info.get("GameScore", info.get("Return", 0.0))
            self._episode_counter += 1
            self.train_metrics["episodes"].append(self._episode_counter)
            self.train_metrics["rewards"].append(reward)

    def record_evaluation(self, itr: int, total_steps: int, eval_traj_infos):
        if itr == 0 or not eval_traj_infos:
            return
        rewards = [info.get("GameScore", info.get("Return", 0.0)) for info in eval_traj_infos]
        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        qs = self._compute_qs()
        avg_q = float(np.mean(qs)) if qs else 0.0

        self.metrics["steps"].append(total_steps)
        self.metrics["rewards"].append(rewards)
        self.metrics["Qs"].append(qs)

        if avg_reward > self.metrics["best_avg_reward"]:
            self.metrics["best_avg_reward"] = avg_reward
            self._save_agent_snapshot()

        torch.save(self.metrics, os.path.join(self.results_dir, 'metrics.pth'))
        log(f"T = {total_steps} / {self.args.T_max} | Avg. reward: {avg_reward} | Avg. Q: {avg_q}")

    def _compute_qs(self):
        qs = []
        if not self.val_states:
            return qs
        prev_action = torch.tensor(0, dtype=torch.long, device=self.agent.device)
        prev_reward = torch.tensor(0.0, dtype=torch.float32, device=self.agent.device)
        with torch.no_grad():
            for state in self.val_states:
                obs = state.to(self.agent.device)
                q_values = self.agent(obs, prev_action, prev_reward)
                qs.append(float(q_values.max().item()))
        return qs

    def _save_agent_snapshot(self):
        torch.save(self.agent.state_dict(), os.path.join(self.results_dir, 'model.pth'))


class MinibatchRlEvalWithMetrics(MinibatchRlEval):
    def __init__(self, *args, metrics_recorder: MetricsRecorder | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._metrics_recorder = metrics_recorder

    def store_diagnostics(self, itr, traj_infos, opt_info):  # noqa: D401
        super().store_diagnostics(itr, traj_infos, opt_info)
        if self._metrics_recorder is not None:
            self._metrics_recorder.record_training_trajs(traj_infos)

    def log_diagnostics(self, itr, eval_traj_infos, eval_time, prefix='Diagnostics/'):
        if self._metrics_recorder is not None:
            total_steps = (itr + 1) * self.sampler.batch_size * getattr(self, 'world_size', 1)
            self._metrics_recorder.record_evaluation(itr, total_steps, eval_traj_infos)
        super().log_diagnostics(itr, eval_traj_infos, eval_time, prefix=prefix)


def build_validation_states(args):
    temp_args = copy.deepcopy(args)
    temp_args.device = torch.device('cpu')
    env = Env(temp_args)
    env.eval()
    action_space = env.action_space()
    val_states = []
    state, done = env.reset(), False
    while len(val_states) < args.evaluation_size:
        if done:
            state, done = env.reset(), False
        action = np.random.randint(0, action_space)
        next_state, _, done = env.step(action)
        val_states.append(state.cpu())
        state = next_state
    env.close()
    return val_states


def train(args) -> None:
    reward_noise_std = getattr(args, "reward_noise_std", 0.0)
    reward_scale = getattr(args, "reward_scale", 1.0)
    xid = (
        'atc-' + args.game + '-' + str(args.seed) +
        '-noise-' + str(reward_noise_std) +
        '-scale-' + str(reward_scale)
    )
    args.id = xid

    print(' ' * 26 + 'Options')
    for key, value in vars(args).items():
        print(' ' * 26 + f"{key}: {value}")

    base_log_dir = getattr(args, 'log_dir', 'results')
    results_dir = os.path.join(base_log_dir, args.id)
    os.makedirs(results_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available() and not getattr(args, 'disable_cuda', False):
        args.device = torch.device('cuda')
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.enabled = getattr(args, 'enable_cudnn', False)
    else:
        args.device = torch.device('cpu')

    slot_affinity_code = "0slt_1gpu_1cpu_0saf"
    affinity = affinity_from_code(slot_affinity_code)

    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"CUDA device count: {torch.cuda.device_count()}")
        log(f"Current CUDA device: {torch.cuda.current_device()}")
        log(f"CUDA device name: {torch.cuda.get_device_name()}")

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        affinity["cuda_idx"] = 0

    config = copy.deepcopy(configs["scaled_ddqn_ul"])
    config["env"]["game"] = args.game

    config["algo"]["min_steps_rl"] = args.learn_start
    config["algo"]["min_steps_ul"] = args.learn_start

    if args.reward_noise_std > 0 or args.reward_scale != 1.0:
        log(f"Reward modifications - noise std: {args.reward_noise_std}, scale: {args.reward_scale}")
        config["env"]["reward_noise_std"] = args.reward_noise_std
        config["env"]["reward_scale"] = args.reward_scale
        config["env"]["training_mode"] = True

    config["runner"]["n_steps"] = int(args.T_max)
    config["runner"]["log_interval_steps"] = int(args.evaluation_interval)

    log(f"Starting UL training for {args.game} with seed {args.seed}")

    total_steps = args.T_max
    eval_interval = args.evaluation_interval
    total_evaluations = total_steps // eval_interval
    log(f"Training will run for {total_steps:,} steps with evaluations every {eval_interval:,} steps")
    log(f"Total evaluations expected: {total_evaluations}")
    log(f"Learning will start after {args.learn_start:,} steps")

    estimated_minutes = total_steps / 1500
    estimated_hours = estimated_minutes / 60
    if estimated_hours > 1:
        log(f"Estimated training time: ~{estimated_hours:.1f} hours")
    else:
        log(f"Estimated training time: ~{estimated_minutes:.0f} minutes")

    log("Progress will be logged at each evaluation interval...")

    import time
    start_time = time.time()

    val_states = build_validation_states(args)

    if args.reward_noise_std > 0 or args.reward_scale != 1.0:
        EnvCls = AtariEnv84WithRewardMod
        eval_env_kwargs = config["env"].copy()
        eval_env_kwargs["training_mode"] = False
    else:
        EnvCls = AtariEnv84
        eval_env_kwargs = config["env"]

    sampler = SerialSampler(
        EnvCls=EnvCls,
        env_kwargs=config["env"],
        CollectorCls=CpuResetCollector,
        TrajInfoCls=AtariTrajInfo,
        eval_env_kwargs=eval_env_kwargs,
        **config["sampler"]
    )

    algo = DqnUl(optim_kwargs=config["optim"], **config["algo"])
    agent = AtariDqnAgent(model_kwargs=config["model"], **config["agent"])
    metrics_recorder = MetricsRecorder(args, agent, results_dir, val_states)

    runner = MinibatchRlEvalWithMetrics(
        algo=algo,
        agent=agent,
        sampler=sampler,
        affinity=affinity,
        seed=args.seed,
        metrics_recorder=metrics_recorder,
        **config["runner"]
    )

    name = config["env"]["game"]
    with logger_context(results_dir, str(args.seed), name, config):
        runner.train()

    torch.save(metrics_recorder.train_metrics, os.path.join(results_dir, 'train_metrics.pth'))


def run_from_config(config_path: str | Path) -> None:
    from sslrl.config import build_args, load_config

    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
