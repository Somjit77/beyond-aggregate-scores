"""Rainbow-family training on Procgen with explicit train / held-out level sets.

Separate from sslrl/training/rainbow.py because the evaluation protocol differs:
Procgen is evaluated on *three disjoint level sets* rather than on the single
distribution the agent trains on. The agent, replay buffer, and optimisation
settings are the same Rainbow code used for Atari, so the auxiliary-objective
comparison remains a within-backbone comparison.

Evaluation protocol
-------------------
  train        levels the agent trains on -- measures fitting
  validation   disjoint levels -- the ONLY split any design choice may consult
  test         disjoint, unbounded levels -- evaluated once, at the end

``--eval-test`` must be passed explicitly for the test split to be touched at
all, so it cannot be consulted by accident during development. Training-set
performance is always reported alongside held-out performance, because a
held-out score is uninterpretable without knowing how well the agent fit the
training levels.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from sslrl.agents.rainbow_agent import Agent as RainbowAgent
from sslrl.agents.curl_rainbow_agent import Agent as CURLRainbowAgent
from sslrl.agents.rad_rainbow_agent import Agent as RADRainbowAgent
from sslrl.agents.rainbow_ssl_agent import Agent as RainbowSSLAgent
from sslrl.agents.barlow_twins_rainbow_agent import Agent as BarlowTwinsRainbowAgent
from sslrl.agents.vicreg_rainbow_agent import Agent as VICRegRainbowAgent
from sslrl.agents.atc_rainbow_agent import Agent as ATCRainbowAgent
from sslrl.environments.procgen_env import LEVEL_SPLITS, ProcgenEnv
from sslrl.utils.replay_memories import ReplayMemory


def _log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def _base_name(args) -> str:
    name = getattr(args, "algorithm", "procgen_rainbow")
    return name[len("procgen_"):] if name.startswith("procgen_") else name


def _select_agent(args):
    """Mirror of sslrl.training.rainbow._select_agent, keyed on the Atari name."""
    base = _base_name(args)
    ssl_type = getattr(args, "ssl_type", "none")
    if base == "rad_rainbow":
        return RADRainbowAgent
    if ssl_type == "curl":
        return CURLRainbowAgent
    if ssl_type == "atc":
        return ATCRainbowAgent
    if ssl_type == "barlow_twins":
        return BarlowTwinsRainbowAgent
    if ssl_type == "vicreg":
        return VICRegRainbowAgent
    if ssl_type in {None, "none"}:
        return RainbowAgent
    return RainbowSSLAgent


@torch.no_grad()
def evaluate_split(args, agent, split: str, episodes: int) -> dict:
    """Mean undiscounted extrinsic return over complete episodes on one split."""
    env = ProcgenEnv(args, split=split)
    env.eval()
    agent.eval()
    returns: list[float] = []
    state = env.reset()
    current = 0.0
    steps = 0
    max_steps = int(getattr(args, "procgen_eval_max_steps", 200_000))
    while len(returns) < episodes and steps < max_steps:
        action = agent.act_e_greedy(state, epsilon=0.001)
        state, reward, done = env.step(action)
        current += reward
        steps += 1
        if done:
            returns.append(current)
            current = 0.0
            # Reset the frame stack so frames never leak across episodes.
            state = env.reset()
    env.close()
    agent.train()
    if not returns:
        return {"split": split, "episodes": 0, "mean_return": float("nan")}
    arr = np.asarray(returns, dtype=float)
    return {
        "split": split,
        "episodes": len(arr),
        "mean_return": float(arr.mean()),
        "std_return": float(arr.std(ddof=0)),
        "sem_return": float(arr.std(ddof=0) / max(np.sqrt(len(arr)), 1.0)),
    }


def train(args) -> None:
    args.seed = getattr(args, "runs", 0)
    args.obs_resolution = int(getattr(args, "procgen_resolution", 64))
    agent_cls = _select_agent(args)

    ssl_tag = getattr(args, "ssl_type", "none")
    ssl_tag = "" if ssl_tag in {None, "none"} or _base_name(args) != "rainbow_ssl" else f"-{ssl_tag}"
    xid = (
        f"{args.algorithm}{ssl_tag}-{args.game}-{args.seed}"
        f"-levels{LEVEL_SPLITS['train']['num_levels']}"
        f"-{getattr(args, 'procgen_distribution_mode', 'easy')}"
    )
    args.id = xid
    results_dir = Path(getattr(args, "log_dir", "./logs/procgen")).expanduser().resolve() / xid
    results_dir.mkdir(parents=True, exist_ok=True)

    _log("Options")
    for key, value in sorted(vars(args).items()):
        _log(f"  {key}: {value}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not getattr(args, "disable_cuda", False):
        args.device = torch.device("cuda")
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.enabled = getattr(args, "enable_cudnn", False)
    else:
        args.device = torch.device("cpu")

    env = ProcgenEnv(args, split="train")
    env.train()
    action_space = env.action_space()
    _log(f"Procgen {args.game}: {action_space} actions, obs channels {env.channels}")
    _log(f"Agent class: {agent_cls.__module__} | ssl_type={getattr(args, 'ssl_type', 'none')}")

    agent = agent_cls(args, env)
    mem = ReplayMemory(args, args.memory_capacity)
    priority_weight_increase = (1 - args.priority_weight) / max(args.T_max - args.learn_start, 1)

    # Validation memory for the Q-value diagnostic, drawn from TRAIN levels only.
    val_mem = ReplayMemory(args, args.evaluation_size)
    state = env.reset()
    for _ in range(args.evaluation_size):
        next_state, _, done = env.step(np.random.randint(0, action_space))
        val_mem.append(state, -1, 0.0, done)
        state = next_state if not done else env.reset()

    history: list[dict] = []
    agent.train()
    state = env.reset()
    episode_return = 0.0
    episode_returns: list[float] = []

    for T in trange(1, args.T_max + 1):
        if T % args.replay_frequency == 0:
            agent.reset_noise()

        action = agent.act(state)
        next_state, reward, done = env.step(action)
        episode_return += reward  # raw extrinsic return, reported as-is

        stored = reward * getattr(args, "reward_scale", 1.0)
        if args.reward_clip > 0:
            stored = max(min(stored, args.reward_clip), -args.reward_clip)
        mem.append(state, action, stored, done)

        if done:
            episode_returns.append(episode_return)
            episode_return = 0.0
            state = env.reset()
        else:
            state = next_state

        if T >= args.learn_start:
            mem.priority_weight = min(mem.priority_weight + priority_weight_increase, 1)
            if T % args.replay_frequency == 0:
                agent.learn(mem)
                if hasattr(agent, "update_momentum_net"):
                    agent.update_momentum_net()
            if T % args.evaluation_interval == 0:
                # Train and validation only. The test split is never touched here.
                record = {
                    "step": T,
                    "train_episodes_seen": len(episode_returns),
                    "rolling_train_return": float(np.mean(episode_returns[-50:])) if episode_returns else float("nan"),
                }
                for split in ("train", "validation"):
                    record[split] = evaluate_split(args, agent, split, getattr(args, "evaluation_episodes", 10))
                history.append(record)
                _log(
                    f"T={T}/{args.T_max} "
                    f"train={record['train']['mean_return']:.2f} "
                    f"val={record['validation']['mean_return']:.2f}"
                )
                (results_dir / "procgen_metrics.json").write_text(json.dumps(history, indent=2))
            if T % args.target_update == 0:
                agent.update_target_net()

    # Final held-out evaluation, opt-in only.
    final = {"history": history}
    if getattr(args, "eval_test", False):
        _log("Evaluating the held-out TEST split (once, at the end)")
        final["test"] = evaluate_split(args, agent, "test", getattr(args, "test_episodes", 100))
        final["train_final"] = evaluate_split(args, agent, "train", getattr(args, "test_episodes", 100))
        _log(f"TEST mean return {final['test']['mean_return']:.2f} "
             f"| TRAIN mean return {final['train_final']['mean_return']:.2f}")
    (results_dir / "procgen_final.json").write_text(json.dumps(final, indent=2))
    env.close()
    _log(f"Done. Results in {results_dir}")
