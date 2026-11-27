import os
import random
import time
from collections import deque
from typing import Optional

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - fallback for environments without gymnasium
    import gym  # type: ignore
import numpy as np
import scipy.linalg as sp_la
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.util.shape import view_as_windows
from torch import distributions as pyd

try:  # Optional dependencies (used only in Atari/RLPyt runners)
    import cv2
except ImportError:  # pragma: no cover - optional
    cv2 = None

try:
    from rlpyt.experiments.configs.atari.dqn.atari_dqn import configs
except ImportError:  # pragma: no cover - optional
    configs = {}

class AtariWrapper(gym.Wrapper):
    def __init__(self, env, seed, image_size=84):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255,
                                                shape=(image_size, image_size, 1),
                                                dtype=np.uint8)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self._get_obs(obs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        done = done or truncated
        return self._get_obs(obs), reward, done, info


    def _get_obs(self, obs):
        if cv2 is None:
            raise ModuleNotFoundError("cv2 is required for Atari preprocessing")
        obs = obs[0]
        obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        obs = cv2.resize(
            obs,
            (self.observation_space.shape[0], self.observation_space.shape[1]),
            interpolation=cv2.INTER_AREA,
        )
        obs = np.expand_dims(obs, -1)
        return obs
    
class eval_mode(object):
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args):
        for model, state in zip(self.models, self.prev_states):
            model.train(state)
        return False



def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def make_dir(dir_path):
    os.makedirs(dir_path, exist_ok=True)
    return dir_path

def tie_weights(src, trg):
    assert type(src) == type(trg)
    trg.weight = src.weight
    trg.bias = src.bias


def to_np(t):
    if t is None:
        return None
    elif t.nelement() == 0:
        return np.array([])
    else:
        return t.cpu().detach().numpy()


def weight_init(m):
    """Custom weight init for Conv2D and Linear layers using Kaiming initialization.

    Kaiming/He initialization is faster than orthogonal and well-suited for ReLU networks.
    """
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight.data, mode='fan_in', nonlinearity='relu')
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        nn.init.kaiming_normal_(m.weight.data, mode='fan_in', nonlinearity='relu')
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)

def mlp(input_dim, hidden_dim, output_dim, hidden_depth, output_mod=None):
    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
        mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
        for i in range(hidden_depth - 1):
            mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        mods.append(nn.Linear(hidden_dim, output_dim))
    if output_mod is not None:
        mods.append(output_mod)
    trunk = nn.Sequential(*mods)
    return trunk


def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(tau * param.data +
                                (1 - tau) * target_param.data)

def make_log_directory(domain, task, seed, agent_name, batch_size, work_dir,
                       reward_noise_std: Optional[float] = None,
                       reward_scale: Optional[float] = None):
    """Construct and create log/model/video directories.

    For DMC (SAC/CURL/RAD) we avoid verbose batch/seed suffixes and organize as:
        {work_dir}/{domain}-{task}/seed-{seed}/noise-{noise}-scale-{scale}
    """
    if reward_scale is None:
        reward_scale = 1.0
    base_dir = os.path.join(work_dir, f"{domain}-{task}", f"seed-{seed}")
    exp_dir = os.path.join(base_dir, f"noise-{reward_noise_std}-scale-{reward_scale}")
    result_dir = make_dir(exp_dir)
    video_dir = make_dir(os.path.join(result_dir, 'video'))
    model_dir = make_dir(os.path.join(result_dir, 'model'))
    buffer_dir = make_dir(os.path.join(result_dir, 'buffer'))

    return result_dir, video_dir, model_dir, buffer_dir


class FrameStack(object):
    """Lightweight frame-stacker that works with both gym and gymnasium wrappers."""
    def __init__(self, env, k):
        self.env = env
        self._k = k
        self._frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.action_space = env.action_space
        # Detect channel-last pixel observations and normalize to channel-first stacking.
        self._channel_last = len(shp) == 3 and shp[-1] in (1, 3)
        if self._channel_last:
            c = shp[-1]
            h, w = shp[0], shp[1]
            stacked_shape = (c * k, h, w)
            dtype = env.observation_space.dtype
        else:
            stacked_shape = ((shp[0] * k,) + shp[1:])
            dtype = env.observation_space.dtype
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=stacked_shape,
            dtype=dtype,
        )

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        if isinstance(obs, tuple) and len(obs) == 2:  # gymnasium API returns (obs, info)
            obs, _ = obs
        if self._channel_last:
            obs = np.transpose(obs, (2, 0, 1))
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs()

    def step(self, action):
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            obs, reward, done, info = result
        if self._channel_last:
            obs = np.transpose(obs, (2, 0, 1))
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)

    def close(self):
        """Delegate close to the wrapped environment if available."""
        close_fn = getattr(self.env, "close", None)
        if callable(close_fn):
            close_fn()

class TanhTransform(pyd.transforms.Transform):
    domain = pyd.constraints.real
    codomain = pyd.constraints.interval(-1.0, 1.0)
    bijective = True
    sign = +1

    def __init__(self, cache_size=1):
        super().__init__(cache_size=cache_size)

    @staticmethod
    def atanh(x):
        return 0.5 * (x.log1p() - (-x).log1p())

    def __eq__(self, other):
        return isinstance(other, TanhTransform)

    def _call(self, x):
        return x.tanh()

    def _inverse(self, y):
        # We do not clamp to the boundary here as it may degrade the performance of certain algorithms.
        # one should use `cache_size=1` instead
        return self.atanh(y)

    def log_abs_det_jacobian(self, x, y):
        # We use a formula that is more numerically stable, see details in the following link
        # https://github.com/tensorflow/probability/commit/ef6bb176e0ebd1cf6e25c6b5cecdd2428c22963f#diff-e120f70e92e6741bca649f04fcd907b7
        return 2. * (math.log(2.) - x - F.softplus(-2. * x))

class SquashedNormal(pyd.transformed_distribution.TransformedDistribution):
    def __init__(self, loc, scale):
        self.loc = loc
        self.scale = scale

        self.base_dist = pyd.Normal(loc, scale)
        transforms = [TanhTransform()]
        super().__init__(self.base_dist, transforms)

    @property
    def mean(self):
        mu = self.loc
        for tr in self.transforms:
            mu = tr(mu)
        return


#SPR utils
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class dummy_context_mgr:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def set_config(args, game):
    # TODO: Use Hydra to manage configs
    config = configs['ernbw']
    config['env']['game'] = game
    config["env"]["grayscale"] = args.grayscale
    config["env"]["num_img_obs"] = args.framestack
    config["eval_env"]["game"] = config["env"]["game"]
    config["eval_env"]["grayscale"] = args.grayscale
    config["eval_env"]["num_img_obs"] = args.framestack
    config['env']['imagesize'] = args.imagesize
    config['eval_env']['imagesize'] = args.imagesize
    config['env']['seed'] = args.seed
    has_reward_perturbation = (
        not np.isclose(args.reward_noise_std, 0.0)
        or not np.isclose(args.reward_scale, 1.0)
    )
    clip_reward = False if has_reward_perturbation else args.clip_reward
    config['env']['clip_reward'] = clip_reward
    config['env']['reward_noise_std'] = args.reward_noise_std
    config['env']['reward_scale'] = args.reward_scale

    config['eval_env']['seed'] = args.seed
    config['eval_env']['clip_reward'] = clip_reward
    config["model"]["dueling"] = bool(args.dueling)
    config["algo"]["min_steps_learn"] = args.min_steps_learn
    config["algo"]["n_step_return"] = args.n_step
    config["algo"]["batch_size"] = args.batch_size
    config["algo"]["learning_rate"] = 0.0001
    config['algo']['replay_ratio'] = args.replay_ratio
    config['algo']['target_update_interval'] = args.target_update_interval
    config['algo']['target_update_tau'] = args.target_update_tau
    config['algo']['eps_steps'] = args.eps_steps
    config["algo"]["clip_grad_norm"] = args.max_grad_norm
    config['algo']['pri_alpha'] = 0.5
    config['algo']['pri_beta_steps'] = int(10e4)
    config['optim']['eps'] = 0.00015
    config["sampler"]["eval_max_trajectories"] = 10
    config["sampler"]["eval_n_envs"] = 10
    config["sampler"]["eval_max_steps"] = 10*28000  # 28k is just a safe ceiling
    config['sampler']['batch_B'] = args.batch_b
    config['sampler']['batch_T'] = args.batch_t

    config['agent']['eps_init'] = args.eps_init
    config['agent']['eps_final'] = args.eps_final
    config["model"]["noisy_nets_std"] = args.noisy_nets_std

    if args.noisy_nets:
        config['agent']['eps_eval'] = 0.001

    # New SPR Arguments
    config["model"]["imagesize"] = args.imagesize
    config["model"]["jumps"] = args.jumps
    config["model"]["dynamics_blocks"] = args.dynamics_blocks
    config["model"]["spr"] = args.spr
    config["model"]["noisy_nets"] = args.noisy_nets
    config["model"]["momentum_encoder"] = args.momentum_encoder
    config["model"]["shared_encoder"] = args.shared_encoder
    config["model"]["local_spr"] = args.local_spr
    config["model"]["global_spr"] = args.global_spr
    config["model"]["distributional"] = args.distributional
    config["model"]["renormalize"] = args.renormalize
    config["model"]["norm_type"] = args.norm_type
    config["model"]["augmentation"] = args.augmentation
    config["model"]["q_l1_type"] = args.q_l1_type
    config["model"]["dropout"] = args.dropout
    config["model"]["time_offset"] = args.time_offset
    config["model"]["aug_prob"] = args.aug_prob
    config["model"]["target_augmentation"] = args.target_augmentation
    config["model"]["eval_augmentation"] = args.eval_augmentation
    config["model"]["classifier"] = args.classifier
    config["model"]["final_classifier"] = args.final_classifier
    config['model']['momentum_tau'] = args.momentum_tau
    config["model"]["dqn_hidden_size"] = args.dqn_hidden_size
    config["model"]["model_rl"] = args.model_rl_weight
    config["model"]["residual_tm"] = args.residual_tm
    config["algo"]["model_rl_weight"] = args.model_rl_weight
    config["algo"]["reward_loss_weight"] = args.reward_loss_weight
    config["algo"]["model_spr_weight"] = args.model_spr_weight
    config["algo"]["t0_spr_loss_weight"] = args.t0_spr_loss_weight
    config["algo"]["time_offset"] = args.time_offset
    config["algo"]["distributional"] = args.distributional
    config["algo"]["delta_clip"] = args.delta_clip
    config["algo"]["prioritized_replay"] = args.prioritized_replay

    return config
