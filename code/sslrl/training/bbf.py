"""BBF (Bigger, Better, Faster) training script.

This module implements the training loop for the BBF algorithm,
using the standard Atari environment wrapper for consistency with Rainbow.
"""

from __future__ import annotations

import locale
from datetime import datetime
from pathlib import Path

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - fallback when gymnasium unavailable
    import gym  # type: ignore
import numpy as np
import torch
import tqdm

from sslrl.agents.bbf_agent import BBFAgent
from sslrl.config import build_args, load_config
from sslrl.utils.atari_envs import Env
from sslrl.utils.bbf_utils import PrioritizedReplay_nSteps_Sqrt, RandomShiftsAug
from sslrl.utils.utils import set_seed_everywhere

locale.getpreferredencoding = lambda: "UTF-8"

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def _log(message: str) -> None:
    """Log message with timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def evaluate_bbf(args, agent, step, metrics, max_episode_steps=27000):
    """Evaluate BBF agent over multiple episodes.

    Args:
        args: Configuration arguments
        agent: BBF agent to evaluate
        step: Current training step
        metrics: Dictionary to store metrics
        max_episode_steps: Maximum steps per episode

    Returns:
        tuple: (avg_reward, std_reward) across evaluation episodes
    """
    agent.online_net.eval()

    eval_env = Env(args)
    eval_env.eval()  # Disable life-loss termination for fair evaluation

    episode_rewards = []

    for ep_idx in range(args.evaluation_episodes):
        state = eval_env.reset()
        episode_reward = 0
        done = False
        episode_steps = 0

        while not done and episode_steps < max_episode_steps:
            with torch.no_grad():
                action = agent.act(state, epsilon=0.0)

            state, reward, done = eval_env.step(action)
            episode_reward += reward
            episode_steps += 1

        episode_rewards.append(episode_reward)
        _log(f"  Eval episode {ep_idx + 1}: reward={episode_reward}, steps={episode_steps}")

    eval_env.close()
    agent.online_net.train()

    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    metrics['steps'].append(step)
    metrics['rewards'].append(avg_reward)

    return avg_reward, std_reward


def linearly_decaying_epsilon(decay_period, step, warmup_steps, epsilon):
    """Linear epsilon decay schedule."""
    steps_left = decay_period + warmup_steps - step
    bonus = (1.0 - epsilon) * steps_left / decay_period
    bonus = np.clip(bonus, 0., 1. - epsilon)
    return epsilon + bonus


def train(args) -> None:
    """Main training loop for BBF."""
    # Extract hyperparameters
    env_name = getattr(args, 'game', 'BankHeist')
    seed = getattr(args, 'seed', 8231)
    batch_size = getattr(args, 'batch_size', 32)
    total_steps = getattr(args, 'T_max', 102000)
    reset_every = getattr(args, 'reset_every', 40000)
    schedule_max_step = reset_every // 4
    prefetch_cap = getattr(args, 'prefetch_cap', 1)
    reward_noise_std = getattr(args, 'reward_noise_std', 0.0)
    reward_scale = getattr(args, 'reward_scale', 1.0)

    args.id = f"bbf-{env_name}-seed{seed}-noise-{reward_noise_std}-scale-{reward_scale}"

    _log('BBF Training Configuration')
    _log(f"  Environment: {env_name}")
    _log(f"  Seed: {seed}")
    _log(f"  Total steps: {total_steps}")
    _log(f"  Batch size: {batch_size}")
    _log(f"  Eval interval: {args.evaluation_interval}")
    _log(f"  Reward noise std: {reward_noise_std}")
    _log(f"  Reward scale: {reward_scale}")

    # Create results directory
    results_dir = Path(getattr(args, 'log_dir', './logs/bbf')).expanduser().resolve() / args.id
    results_dir.mkdir(parents=True, exist_ok=True)
    _log(f"  Results directory: {results_dir}")

    # Set device
    if torch.cuda.is_available() and not getattr(args, 'disable_cuda', False):
        args.device = torch.device('cuda')
        torch.cuda.manual_seed(seed)
    else:
        args.device = torch.device('cpu')

    # Set random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed_everywhere(seed)

    # Set Env() required attributes with defaults
    if not hasattr(args, 'max_episode_length'):
        args.max_episode_length = 27000
    if not hasattr(args, 'history_length'):
        args.history_length = 4

    # Initialize WandB
    use_wandb = WANDB_AVAILABLE and getattr(args, 'use_wandb', True)
    if use_wandb:
        wandb.init(
            project=getattr(args, 'wandb_project', 'Atari-100k-BBF'),
            name=f"BBF-{env_name}-seed{seed}-noise-{reward_noise_std}-scale-{reward_scale}",
            config=vars(args),
            reinit=False
        )

    # Setup environment
    env = Env(args)
    env.train()
    action_space = env.action_space()

    # Initialize agent
    class EnvWrapper:
        """Minimal wrapper for BBFAgent initialization."""
        def action_space(self):
            return action_space

    agent = BBFAgent(args, EnvWrapper())
    agent.schedule_max_step = schedule_max_step
    agent.reset_every = reset_every

    # Initialize replay memory and augmentation
    memory = PrioritizedReplay_nSteps_Sqrt(
        total_steps + 5,
        total_steps=schedule_max_step,
        prefetch_cap=prefetch_cap
    )
    crop_aug = RandomShiftsAug(pad=4)

    # Initialize metrics
    metrics = {
        'steps': [],
        'rewards': [],
        'best_avg_reward': -float('inf')
    }

    # Training loop
    step = 0
    done = True
    episode_reward = 0.0
    progress_bar = tqdm.tqdm(total=total_steps)

    while step < total_steps:
        if done:
            state = env.reset()
            done = False
            if episode_reward > 0:
                _log(f"Step {step}: Episode reward = {episode_reward}")
                if use_wandb:
                    wandb.log({'episode_reward': episode_reward, 'step': step})
            episode_reward = 0.0

        progress_bar.update(1)
        len_memory = len(memory)

        # Select action
        epsilon = linearly_decaying_epsilon(2001, len_memory, 2000, 0.0)
        action = agent.act(state, epsilon=epsilon)

        # Environment step
        next_state, reward, done = env.step(action)
        episode_reward += reward

        # Apply reward modifications (noise and scaling)
        modified_reward = reward
        if reward_noise_std > 0:
            modified_reward += np.random.normal(0, reward_noise_std)
        modified_reward *= reward_scale

        # Store transition (reward clipped for storage only if no modifications)
        if np.isclose(reward_noise_std, 0.0) and np.isclose(reward_scale, 1.0):
            modified_reward = np.clip(modified_reward, -1, 1)

        memory.push(
            state.unsqueeze(0).cpu(),
            torch.tensor([modified_reward], dtype=torch.float),
            torch.tensor(action, dtype=torch.int64),
            torch.tensor([done], dtype=torch.bool)
        )
        memory.priority[len_memory] = memory.max_priority()

        # Optimization
        if len_memory > 2000:
            for _ in range(2):
                batch = memory.sample(agent.get_current_n(), batch_size, agent.grad_step, crop_aug)
                states_b, next_states_b, rewards_b, actions_b, c_flag_b, idxs, is_w = batch

                train_metrics = agent.learn(states_b, next_states_b, rewards_b, actions_b, c_flag_b, idxs, is_w)
                memory.set_priority(idxs, train_metrics['batched_loss'], train_metrics['same_traj'])
                agent.update_target_net()

                if use_wandb:
                    wandb.log({
                        'loss': train_metrics['loss'],
                        'dqn_loss': train_metrics['dqn_loss'],
                        'recon_loss': train_metrics['recon_loss'],
                        'gamma': train_metrics['gamma'],
                        'n_step': train_metrics['n_step'],
                        'lr': agent.optimizer.param_groups[0]['lr'],
                        'step': step,
                    })

                agent.grad_step += 1

        # Periodic evaluation
        if step > 0 and step % args.evaluation_interval == 0:
            _log(f"Running evaluation at step {step}")
            avg_reward, std_reward = evaluate_bbf(args, agent, step, metrics)
            _log(f"Evaluation: Avg reward = {avg_reward:.2f} ± {std_reward:.2f}")

            if use_wandb:
                wandb.log({
                    'eval/avg_reward': avg_reward,
                    'eval/std_reward': std_reward,
                    'step': step
                })

            # Save best model
            if avg_reward > metrics['best_avg_reward']:
                metrics['best_avg_reward'] = avg_reward
                best_model_dir = results_dir / 'best_model'
                best_model_dir.mkdir(parents=True, exist_ok=True)
                agent.save(str(best_model_dir), f'{env_name}_best.pth')
                _log(f"New best model saved with avg reward: {avg_reward:.2f}")

            torch.save(metrics, results_dir / 'metrics.pth')

        # Checkpoint
        if (step + 1) % 10000 == 0:
            checkpoint_dir = results_dir / 'checkpoints'
            checkpoint_dir.mkdir(exist_ok=True)
            agent.save(str(checkpoint_dir), f'bbf_step_{step+1}.pth')
            _log(f"Checkpoint saved at step {step+1}")

        # Periodic reset
        if agent.grad_step > 0 and agent.grad_step % reset_every == 0:
            _log(f'Resetting at step {step}, grad_step {agent.grad_step}')
            agent.hard_reset()

        state = next_state
        step += 1

    # Final save
    progress_bar.close()
    final_checkpoint_dir = results_dir / 'checkpoints'
    final_checkpoint_dir.mkdir(exist_ok=True)
    agent.save(str(final_checkpoint_dir), f'{env_name}_final.pth')
    _log("Training completed!")

    env.close()
    if use_wandb:
        wandb.finish()


def run_from_config(config_path: str | Path) -> None:
    """Run BBF training from a YAML config file."""
    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
