"""Config-driven runner for RAD / CURL SAC on DMControl."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

# Optional dmcontrol stack imports
try:
    import dmc2gym
    import gym
except ImportError:  # pragma: no cover - optional dependency
    dmc2gym = None
    gym = None

# Compatibility shim for deprecated numpy aliases in older deps (e.g., dmc2gym).
if not hasattr(np, "int"):  # pragma: no cover - numpy >=1.24+
    np.int = int  # type: ignore[attr-defined]


def _patch_time_limit():
    """Ensure gym.wrappers.TimeLimit can handle old 4-tuple step outputs."""
    if gym is None:
        return
    try:
        from gym.wrappers.time_limit import TimeLimit
    except Exception:  # pragma: no cover - gym not available or wrapper missing
        return

    if getattr(TimeLimit, "_sslrl_patched", False):
        return

    def _compat_step(self, action):
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 4:
            obs, reward, done, info = result
            terminated, truncated = bool(done), False
        else:
            obs, reward, terminated, truncated, info = result

        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            truncated = True

        if truncated:
            info = dict(info)
            info["TimeLimit.truncated"] = True

        if isinstance(result, tuple) and len(result) == 4:
            return obs, reward, terminated or truncated, info
        return obs, reward, terminated, truncated, info

    TimeLimit.step = _compat_step  # type: ignore[assignment]
    TimeLimit._sslrl_patched = True


class StepAPICompatibilityWrapper(gym.Wrapper if gym else object):
    """Converts newer 5-tuple step API to old 4-tuple expected by training loop."""

    def __init__(self, env):
        if gym:
            super().__init__(env)
        else:
            self.env = env

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            return result[0]
        return result

    def step(self, action):
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
            return obs, reward, done, info
        return result

from tqdm import tqdm

from sslrl.agents.make_agent import make_agent
from sslrl.models.model_utils import center_crop_image
from sslrl.utils import data_augmentations as rad_augs
from sslrl.utils.evaluate_dmc import eval_mode, run_evaluation
from sslrl.utils.logger import Logger
from sslrl.utils.replay_buffers import ReplayBuffer
from sslrl.utils.utils import FrameStack, make_log_directory, set_seed_everywhere
from sslrl.utils.video_recorder import VideoRecorder


def _evaluate(env, agent, video, num_episodes, logger, step, args):
    all_rewards = []

    def run_eval(sample_stochastically: bool = True):
        prefix = 'stochastic_' if sample_stochastically else ''
        start_time = time.time()
        for episode in range(num_episodes):
            obs = env.reset()
            video.init(enabled=(episode == 0))
            done = False
            episode_reward = 0.0

            while not done:
                # optional data augmentation for evaluation
                if args.encoder_type == 'pixel' and 'crop' in args.data_augs:
                    obs = center_crop_image(obs, args.image_size)
                if args.encoder_type == 'pixel' and 'translate' in args.data_augs:
                    obs = center_crop_image(obs, args.pre_transform_image_size)
                    obs = rad_augs.center_translate(obs, args.image_size)

                with eval_mode(agent):
                    if sample_stochastically:
                        action = agent.sample_action(obs / 255.0)
                    else:
                        action = agent.select_action(obs / 255.0)

                obs, reward, done, _ = env.step(action)
                video.record(env)
                episode_reward += reward

            all_rewards.append(episode_reward)

        logger.log(f'eval/{prefix}eval_time', time.time() - start_time, step)
        logger.log(f'eval/{prefix}mean_episode_reward', float(np.mean(all_rewards)), step)
        logger.log(f'eval/{prefix}best_episode_reward', float(np.max(all_rewards)), step)

    run_eval(sample_stochastically=False)
    logger.dump(step)


def _run_training_loop(env, agent, agent_type, action_repeat, replay_buffer, args, logger, video_recorder, model_dir, buffer_dir):
    episode = 0
    episode_step = 0
    episode_reward = 0.0
    done = True
    env_step = 0
    train_step = 0

    progress = tqdm(
        total=args.num_train_steps,
        desc=f"{args.domain_name}-{args.task_name}-{agent_type}",
        leave=True,
        dynamic_ncols=True,
    )

    while env_step < args.num_train_steps:
        train_step += 1
        prev_env_step = env_step
        env_step += action_repeat
        progress.update(min(action_repeat, max(args.num_train_steps - prev_env_step, 0)))

        if done:
            observation = env.reset()
            done = False
            episode_reward = 0.0
            episode_step = 0
            episode += 1
            episode_start = time.time()

        if train_step < args.init_steps:
            action = env.action_space.sample()
        else:
            with eval_mode(agent):
                action = agent.sample_action(observation)

        if train_step >= args.init_steps:
            if agent_type in {'rad_sac', 'sac_images', 'rnd_sac', 'sacae', 'spr_dmc', 'atc_sac', 'barlow_twins_sac', 'vicreg_sac', 'bbf_sac', 'playvirtual_sac', 'reward_pred_sac', 'next_state_pred_sac', 'drq_sac'}:
                agent.update(replay_buffer, logger, train_step, env_step=env_step)
            else:
                if agent_type in {'sac'}:
                    batch = replay_buffer.sample_proprio()
                else:
                    batch = replay_buffer.sample_cpc()
                agent.update(*batch, env_step=env_step, train_step=train_step, logger=logger)

        next_observation, reward, done_flag, _ = env.step(action)
        max_steps = getattr(env, "_max_episode_steps", None) or getattr(getattr(env, "env", None), "_max_episode_steps", None)
        if max_steps is None and hasattr(env, "spec") and getattr(env.spec, "max_episode_steps", None):
            max_steps = env.spec.max_episode_steps
        done_bool = 0 if (max_steps is not None and episode_step + 1 == max_steps) else float(done_flag)

        # Match the Atari pipelines: add reward noise first, then apply scaling.
        scaled_reward = reward
        noise_std = getattr(args, "reward_noise_std", 0.0)
        if noise_std > 0:
            scaled_reward += np.random.normal(0, noise_std)
        scaled_reward *= getattr(args, "reward_scale", 1.0)
        # Intrinsic exploration bonus (RND control only). Added to the replay reward
        # after extrinsic noise/scaling; episode_reward and evaluation stay extrinsic.
        if hasattr(agent, "intrinsic_reward"):
            scaled_reward += agent.intrinsic_reward(next_observation)

        replay_buffer.add(observation, action, scaled_reward, next_observation, done_bool)

        episode_reward += reward
        episode_step += 1
        observation = next_observation

        if done_flag:
            logger.log('train/duration', time.time() - episode_start, env_step)
            logger.log('train/episode_reward', episode_reward, env_step)
            logger.log('train/episode', episode, env_step)
            logger.dump(env_step)

            if args.backup_every_n_episodes > 0 and episode % args.backup_every_n_episodes == 0:
                agent.save(model_dir=model_dir, env_step=env_step)
                replay_buffer.save(save_dir=buffer_dir)
            done = True
        else:
            done = False

        if env_step % args.eval_freq == 0:
            logger.log('eval/episode', episode, env_step)
            run_evaluation(
                env,
                agent,
                agent_type,
                args.num_eval_episodes,
                logger,
                env_step,
                video_recorder,
                record_video=args.save_video,
                crop_size=args.image_size,
            )

    progress.close()
    return env_step, episode


def train(args) -> None:
    if dmc2gym is None:
        raise ModuleNotFoundError(
            "dmc2gym is required to run RAD/CURL-SAC training. "
            "Install it via 'pip install dmc2gym' or provide a mock in tests."
        )

    # dmc2gym expects older gym API with env_specs; provide compatibility shim.
    if gym is not None and not hasattr(gym.envs.registry, "env_specs"):
        class _Registry(dict):
            """Shim to provide env_specs attribute expected by older dmc2gym."""
            pass
        reg = _Registry(gym.envs.registry)
        reg.env_specs = reg  # type: ignore[attr-defined]
        gym.envs.registry = reg

    # Default logging frequency if missing
    if not hasattr(args, "log_every_n_train_steps"):
        args.log_every_n_train_steps = getattr(args, "log_interval", 1)
    if not hasattr(args, "backup_every_n_episodes"):
        args.backup_every_n_episodes = 0

    _patch_time_limit()

    num_runs = getattr(args, "runs", 1)
    base_seed = getattr(args, "seed", 0)

    for run_idx in range(num_runs):
        run_seed = base_seed + run_idx
        set_seed_everywhere(run_seed)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        log_dir, video_dir, model_dir, buffer_dir = make_log_directory(
            domain=args.domain_name,
            task=args.task_name,
            seed=run_seed,
            batch_size=args.batch_size,
            agent_name=args.agent,
            work_dir=args.work_dir,
            reward_noise_std=getattr(args, "reward_noise_std", 0.0),
            reward_scale=getattr(args, "reward_scale", 1.0),
        )

        logger = Logger(log_dir, use_tb=args.save_tb, print_to_console=False)
        video_recorder = VideoRecorder(video_dir)

        pixel_obs = args.agent != 'sac'
        env = dmc2gym.make(
            domain_name=args.domain_name,
            task_name=args.task_name,
            seed=run_seed,
            visualize_reward=False,
            from_pixels=pixel_obs,
            height=args.pre_transform_image_size if pixel_obs else args.image_size,
            width=args.pre_transform_image_size if pixel_obs else args.image_size,
            frame_skip=args.action_repeat,
        )
        env.seed(run_seed)

        env = StepAPICompatibilityWrapper(env)

        if args.agent != 'sac':
            env = FrameStack(env, k=args.frame_stack)

        action_shape = env.action_space.shape
        if args.agent in {'curl_sac', 'rad_sac', 'sac_images', 'rnd_sac', 'sacae', 'spr_dmc', 'atc_sac', 'barlow_twins_sac', 'vicreg_sac', 'bbf_sac', 'playvirtual_sac','reward_pred_sac', 'next_state_pred_sac', 'drq_sac'}:
            pre_aug_shape = (3 * args.frame_stack, args.pre_transform_image_size, args.pre_transform_image_size)
            obs_shape = (3 * args.frame_stack, args.image_size, args.image_size)
        elif args.agent == 'sac':
            obs_shape = env.observation_space.shape
            pre_aug_shape = obs_shape
        else:
            obs_shape = env.observation_space.shape
            pre_aug_shape = obs_shape

        replay_buffer = ReplayBuffer(
            obs_shape=pre_aug_shape,
            action_shape=action_shape,
            capacity=args.replay_buffer_capacity,
            batch_size=args.batch_size,
            device=device,
            image_size=args.image_size,
            pre_image_size=args.pre_transform_image_size,
        )

        agent_cfg = copy.deepcopy(args)
        agent = make_agent(obs_shape=obs_shape, action_shape=action_shape, args=agent_cfg, device=device)

        _run_training_loop(
            env=env,
            agent=agent,
            agent_type=args.agent,
            action_repeat=args.action_repeat,
            replay_buffer=replay_buffer,
            args=args,
            logger=logger,
            video_recorder=video_recorder,
            model_dir=model_dir,
            buffer_dir=buffer_dir,
        )

        env.close()
        logger.close()
        video_recorder.close()


def run_from_config(config_path: str | Path) -> None:
    from sslrl.config import build_args, load_config

    cfg = load_config(config_path)
    args = build_args(cfg)
    train(args)
