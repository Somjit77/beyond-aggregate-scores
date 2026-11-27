"""Config-driven training loop for the DrQ Atari baseline.

The network lives in ``sslrl.models.drq_atari`` and the agent (RL logic, replay
buffer, augmentations) in ``sslrl.agents.drq_atari_agent``. This module holds
only the outer training loop and config entry points.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

try:  # Optional dependency for visual preprocessing
    import cv2
except ImportError:  # pragma: no cover - optional
    cv2 = None

import numpy as np
import torch
from tqdm import trange

from sslrl.agents.drq_atari_agent import DrQAgent, set_seeds
from sslrl.utils.atari_envs import Env


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(f"[{timestamp}] {message}")


def train(args) -> None:
    log_dir = Path(getattr(args, "log_dir", "./logs/drq")).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    results_dir = log_dir / f"drq-{args.game}-{args.seed}-noise-{args.reward_noise_std}-scale-{args.reward_scale}"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = {'steps': [], 'rewards': [], 'best_avg_reward': -float('inf')}
    train_metrics = {'episodes': [], 'rewards': []}

    set_seeds(args.seed)

    env = Env(args)
    env.train()

    agent = DrQAgent(
        env=env,
        seed=args.seed,
        learning_rate=args.lr,
        adam_eps=args.adam_eps,
        batch_size=args.batch_size,
        discount_factor=args.discount,
        buffer_size=args.buffer_size,
        target_update_freq=args.target_update_freq,
        num_aug=args.num_aug,
        intensity_scale=args.intensity_scale,
        exploration_steps=args.exploration_steps,
        n_step=args.n_step,
        device=getattr(args, 'device', 'cuda' if torch.cuda.is_available() else 'cpu'),
        exploration_start=getattr(args, 'exploration_start', 1.0),
        exploration_end=getattr(args, 'exploration_end', 0.05),
    )

    state, done = env.reset(), False
    episodes = 0
    reward_episode = 0.0

    for T in trange(1, args.train_steps + 1):
        if done:
            state, done = env.reset(), False
            episodes += 1
            train_metrics['episodes'].append(episodes)
            train_metrics['rewards'].append(reward_episode)
            reward_episode = 0.0

        action = agent.select_action(state)
        next_state, reward, done = env.step(action)
        reward_episode += reward

        # Add reward noise first, then apply scaling, matching every other
        # pipeline (rainbow/bbf/atc/spr/playvirtual and the DMC SAC loop). The
        # reverse order leaves the noise unscaled, so the noise-to-signal ratio
        # would shrink with reward_scale instead of staying fixed.
        noise_std = getattr(args, "reward_noise_std", 0.0)
        scaled_reward = reward
        if noise_std > 0:
            scaled_reward += np.random.normal(0, noise_std)
        scaled_reward *= getattr(args, "reward_scale", 1.0)

        reward_clip = getattr(args, "reward_clip", 1.0)
        if (
            reward_clip > 0
            and np.isclose(noise_std, 0.0)
            and np.isclose(getattr(args, "reward_scale", 1.0), 1.0)
        ):
            scaled_reward = float(np.clip(scaled_reward, -reward_clip, reward_clip))

        agent.buffer.add(state, action, scaled_reward, next_state, done)

        if len(agent.buffer) >= args.min_replay_size:
            agent.update()

        state = next_state

        if T % args.eval_freq == 0:
            eval_env = Env(args)
            eval_env.eval()
            avg_reward = agent.evaluate(eval_env, 10)
            eval_env.close()

            metrics['steps'].append(T)
            metrics['rewards'].append(avg_reward)
            log(f"T = {T} / {args.train_steps} | Avg. reward: {avg_reward}")

            if avg_reward > metrics['best_avg_reward']:
                metrics['best_avg_reward'] = avg_reward
                torch.save(
                    {
                        'online_network': agent.online_network.state_dict(),
                        'target_network': agent.target_network.state_dict(),
                        'optimizer': agent.optimizer.state_dict(),
                        'exploration_rate': agent.exploration_rate,
                    },
                    results_dir / 'best_model.pt',
                )

            torch.save(metrics, results_dir / 'metrics.pth')
            torch.save(train_metrics, results_dir / 'train_metrics.pth')

    env.close()

    torch.save(
        {
            'online_network': agent.online_network.state_dict(),
            'target_network': agent.target_network.state_dict(),
            'optimizer': agent.optimizer.state_dict(),
            'exploration_rate': agent.exploration_rate,
        },
        results_dir / 'final_model.pt',
    )


def run_from_config(config_path: str | Path) -> None:
    from sslrl.config import build_args, load_config

    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
