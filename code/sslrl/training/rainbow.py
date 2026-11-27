from __future__ import annotations

import bz2
from datetime import datetime
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import trange

from sslrl.agents.curl_rainbow_agent import Agent as CURLRainbowAgent
from sslrl.agents.rad_rainbow_agent import Agent as RADRainbowAgent
from sslrl.agents.rainbow_agent import Agent as RainbowAgent
from sslrl.agents.rainbow_ssl_agent import Agent as RainbowSSLAgent
from sslrl.agents.atc_rainbow_agent import Agent as ATCRainbowAgent
from sslrl.agents.barlow_twins_rainbow_agent import Agent as BarlowTwinsRainbowAgent
from sslrl.agents.vicreg_rainbow_agent import Agent as VICRegRainbowAgent
from sslrl.agents.rnd_rainbow_agent import Agent as RNDRainbowAgent
from sslrl.config import build_args, load_config
from sslrl.utils.atari_envs import Env
from sslrl.utils.evaluate_atari import test
from sslrl.utils.replay_memories import ReplayMemory


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(f"[{timestamp}] {message}")


def _load_memory(memory_path: Path, disable_bzip: bool) -> ReplayMemory:
    if disable_bzip:
        with memory_path.open('rb') as pickle_file:
            return pickle.load(pickle_file)
    with bz2.open(memory_path, 'rb') as zipped_pickle_file:
        return pickle.load(zipped_pickle_file)


def _save_memory(memory: ReplayMemory, memory_path: Path, disable_bzip: bool) -> None:
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    if disable_bzip:
        with memory_path.open('wb') as pickle_file:
            pickle.dump(memory, pickle_file)
        return
    with bz2.open(memory_path, 'wb') as zipped_pickle_file:
        pickle.dump(memory, zipped_pickle_file)


def _select_agent(args) -> type[RainbowAgent]:
    if getattr(args, 'algorithm', 'rainbow').startswith('rnd_rainbow'):
        return RNDRainbowAgent
    if getattr(args, 'algorithm', 'rainbow') == 'rad_rainbow':
        return RADRainbowAgent
    if args.ssl_type == 'curl':
        return CURLRainbowAgent
    if args.ssl_type == 'atc':
        return ATCRainbowAgent
    if args.ssl_type == 'barlow_twins':
        return BarlowTwinsRainbowAgent
    if args.ssl_type == 'vicreg':
        return VICRegRainbowAgent
    if args.ssl_type == 'none':
        return RainbowAgent
    return RainbowSSLAgent


def train(args) -> None:
    agent_cls = _select_agent(args)

    reward_noise_std = getattr(args, "reward_noise_std", 0.0)
    reward_scale = getattr(args, "reward_scale", 1.0)
    if getattr(args, 'algorithm', 'rainbow') == 'rainbow_coverage':
        xid = (
            f"rainbow-{args.game}-{args.seed}-"
            f"noise-{reward_noise_std}-scale-{reward_scale}"
        )
    elif getattr(args, 'algorithm', 'rainbow').startswith('rnd_rainbow'):
        xid = (
            f"{args.algorithm}-{args.game}-{args.seed}-"
            f"noise-{reward_noise_std}-scale-{reward_scale}"
        )
    elif getattr(args, 'algorithm', 'rainbow') == 'rad_rainbow':
        xid = (
            f"rad_rainbow-{args.game}-{args.seed}-"
            f"noise-{reward_noise_std}-scale-{reward_scale}"
        )
    elif args.ssl_type not in {None, 'none'}:
        xid = (
            f"rainbow-{args.ssl_type}-{args.game}-{args.seed}-"
            f"noise-{reward_noise_std}-scale-{reward_scale}"
        )
    else:
        xid = f"rainbow-{args.game}-{args.seed}-noise-{reward_noise_std}-scale-{reward_scale}"
    args.id = xid

    _log('Options')
    for key, value in vars(args).items():
        _log(f"  {key}: {value}")

    results_dir = Path(getattr(args, 'log_dir', './logs/rainbow')).expanduser().resolve() / args.id
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = {'steps': [], 'rewards': [], 'Qs': [], 'best_avg_reward': -float('inf')}
    train_metrics = {'episodes': [], 'rewards': []}

    # Opt-in state-visitation logging. Disabled by default, so runs that do not
    # request it are unaffected.
    coverage = None
    if getattr(args, 'log_coverage', False):
        from sslrl.utils.coverage import CoverageTracker
        coverage = CoverageTracker(
            args.game, results_dir,
            snapshot_interval=getattr(args, 'coverage_snapshot_interval', 1000),
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available() and not args.disable_cuda:
        args.device = torch.device('cuda')
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.enabled = getattr(args, 'enable_cudnn', False)
    else:
        args.device = torch.device('cpu')

    env = Env(args)
    env.train()
    action_space = env.action_space()

    agent = agent_cls(args, env)

    memory_path: Optional[Path] = Path(args.memory) if getattr(args, 'memory', None) else None
    if args.model is not None and not args.evaluate:
        if memory_path is None:
            raise ValueError('Cannot resume training without memory save path.')
        if not memory_path.exists():
            raise ValueError(f'Could not find memory file at {memory_path}.')
        mem = _load_memory(memory_path, args.disable_bzip_memory)
    else:
        mem = ReplayMemory(args, args.memory_capacity)

    priority_weight_increase = (1 - args.priority_weight) / max(args.T_max - args.learn_start, 1)

    val_mem = ReplayMemory(args, args.evaluation_size)
    T, done = 0, True
    while T < args.evaluation_size:
        if done:
            state, done = env.reset(), False
        next_state, _, done = env.step(np.random.randint(0, action_space))
        val_mem.append(state, -1, 0.0, done)
        state = next_state
        T += 1

    if args.evaluate:
        agent.eval()
        avg_reward, avg_Q = test(args, 0, agent, val_mem, metrics, str(results_dir), evaluate=True)
        _log(f"Avg. reward: {avg_reward} | Avg. Q: {avg_Q}")
        env.close()
        return

    agent.train()
    done = True
    episodes = 0
    reward_episode = 0.0

    for T in trange(1, args.T_max + 1):
        if done:
            state, done = env.reset(), False
            episodes += 1
            train_metrics['episodes'].append(episodes)
            train_metrics['rewards'].append(reward_episode)
            reward_episode = 0.0

        if T % args.replay_frequency == 0:
            agent.reset_noise()

        action = agent.act(state)
        next_state, reward, done = env.step(action)
        # reward_episode accumulates the raw extrinsic reward and is what gets
        # reported; every modification below affects only the replay signal.
        reward_episode += reward
        reward_noise_std = getattr(args, 'reward_noise_std', 0.0)
        reward_scale = getattr(args, 'reward_scale', 1.0)
        if reward_noise_std > 0:
            reward += np.random.normal(0, reward_noise_std)
        reward *= reward_scale
        if (
            args.reward_clip > 0
            and np.isclose(reward_noise_std, 0.0)
            and np.isclose(reward_scale, 1.0)
        ):
            reward = max(min(reward, args.reward_clip), -args.reward_clip)
        if coverage is not None:
            coverage.observe(next_state, ale=getattr(env, 'ale', None), step=T)
        # Intrinsic exploration bonus, added after extrinsic clipping so that the
        # extrinsic component entering replay is identical to the baseline's.
        if hasattr(agent, 'intrinsic_reward'):
            reward += agent.intrinsic_reward(next_state)
        mem.append(state, action, reward, done)

        if T >= args.learn_start:
            mem.priority_weight = min(mem.priority_weight + priority_weight_increase, 1)

            if T % args.replay_frequency == 0:
                agent.learn(mem)
                if hasattr(agent, 'update_rnd'):
                    agent.update_rnd(mem)
                if hasattr(agent, 'update_momentum_net'):
                    agent.update_momentum_net()

            if T % args.evaluation_interval == 0:
                agent.eval()
                avg_reward, avg_Q = test(args, T, agent, val_mem, metrics, str(results_dir))
                _log(f"T = {T} / {args.T_max} | Avg. reward: {avg_reward} | Avg. Q: {avg_Q}")
                agent.train()
                if memory_path is not None:
                    _save_memory(mem, memory_path, args.disable_bzip_memory)

            if T % args.target_update == 0:
                agent.update_target_net()

            if getattr(args, 'checkpoint_interval', 0) and T % args.checkpoint_interval == 0:
                agent.save(str(results_dir), 'checkpoint.pth')

        state = next_state

    env.close()
    if coverage is not None:
        coverage.save()
        _log(f"Coverage: {coverage.n_states} distinct states, {coverage.n_rooms} rooms")
    torch.save(train_metrics, results_dir / 'train_metrics.pth')


def run_from_config(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
