"""
Environment wrappers for SSL-RL algorithms.
"""

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - fallback when gymnasium missing
    import gym  # type: ignore
import numpy as np
from collections import deque
from typing import Tuple, Optional, Union

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: OpenCV (cv2) not available. Some environment features may be limited.")


class FrameStackWrapper(gym.Wrapper):
    """Frame stacking wrapper."""
    
    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        self.k = k
        self.frames = deque([], maxlen=k)
        
        # Update observation space
        low = np.repeat(self.observation_space.low[np.newaxis, ...], k, axis=0)
        high = np.repeat(self.observation_space.high[np.newaxis, ...], k, axis=0)
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.observation_space.dtype
        )
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_observation(), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        return np.concatenate(list(self.frames), axis=0)


class NoopResetWrapper(gym.Wrapper):
    """Sample initial states by taking random number of no-ops on reset."""
    
    def __init__(self, env: gym.Env, noop_max: int = 30):
        super().__init__(env)
        self.noop_max = noop_max
        self.override_num_noops = None
        self.noop_action = 0
        assert env.unwrapped.get_action_meanings()[0] == 'NOOP'
    
    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        if self.override_num_noops is not None:
            noops = self.override_num_noops
        else:
            noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)
        assert noops > 0
        
        obs = None
        info = {}
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        
        return obs, info


class MaxAndSkipWrapper(gym.Wrapper):
    """Return only every `skip`-th frame and max pool over the last observations."""
    
    def __init__(self, env: gym.Env, skip: int = 4):
        super().__init__(env)
        self._skip = skip
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=np.uint8)
    
    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        
        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if i == self._skip - 2:
                self._obs_buffer[0] = obs
            if i == self._skip - 1:
                self._obs_buffer[1] = obs
            total_reward += reward
            if terminated or truncated:
                break
        
        # Max pooling over the last 2 observations
        max_frame = self._obs_buffer.max(axis=0)
        
        return max_frame, total_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class EpisodicLifeWrapper(gym.Wrapper):
    """Make end-of-life == end-of-episode, but only reset on true game over."""
    
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        
        # Check current lives
        lives = self.env.unwrapped.ale.lives()
        if lives < self.lives and lives > 0:
            # Lost a life
            terminated = True
        self.lives = lives
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            # No-op step to advance from terminal/lost life state
            obs, _, _, _, info = self.env.step(0)
        
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class FireResetWrapper(gym.Wrapper):
    """Take action on reset for environments that are fixed until firing."""
    
    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == 'FIRE'
        assert len(env.unwrapped.get_action_meanings()) >= 3
    
    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(1)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, _, _, info = self.env.step(2)
        return obs, info


class WarpFrameWrapper(gym.ObservationWrapper):
    """Warp frames to 84x84 as done in the Nature paper and later work."""
    
    def __init__(self, env: gym.Env, width: int = 84, height: int = 84, grayscale: bool = True):
        super().__init__(env)
        self.width = width
        self.height = height
        self.grayscale = grayscale
        
        if self.grayscale:
            num_colors = 1
        else:
            num_colors = 3
        
        new_space = gym.spaces.Box(
            low=0, high=255,
            shape=(num_colors, self.height, self.width),
            dtype=np.uint8
        )
        
        self.observation_space = new_space
    
    def observation(self, frame):
        if self.grayscale:
            if HAS_CV2:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                # Fallback grayscale conversion using numpy
                frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        
        if HAS_CV2:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        else:
            # Fallback resize using numpy (simple nearest neighbor)
            from scipy.ndimage import zoom
            h, w = frame.shape[:2] if self.grayscale else frame.shape[1:3]
            zoom_factors = (self.height/h, self.width/w)
            if len(frame.shape) == 3 and not self.grayscale:
                zoom_factors = (1,) + zoom_factors
            try:
                frame = zoom(frame, zoom_factors, order=1)
            except ImportError:
                # If scipy not available, just crop/pad
                if self.grayscale:
                    if h > self.height or w > self.width:
                        frame = frame[:self.height, :self.width]
                    else:
                        padded = np.zeros((self.height, self.width), dtype=frame.dtype)
                        padded[:h, :w] = frame
                        frame = padded
                else:
                    if h > self.height or w > self.width:
                        frame = frame[:, :self.height, :self.width]
                    else:
                        padded = np.zeros((frame.shape[0], self.height, self.width), dtype=frame.dtype)
                        padded[:, :h, :w] = frame
                        frame = padded
        
        if self.grayscale:
            frame = np.expand_dims(frame, axis=0)
        else:
            frame = np.transpose(frame, (2, 0, 1))
        
        return frame


class ClipRewardWrapper(gym.RewardWrapper):
    """Clip rewards to {-1, 0, 1}."""
    
    def reward(self, reward):
        return np.sign(reward)


class ScaleRewardWrapper(gym.RewardWrapper):
    """Scale rewards by a constant factor."""
    
    def __init__(self, env: gym.Env, scale: float = 1.0):
        super().__init__(env)
        self.scale = scale
    
    def reward(self, reward):
        return reward * self.scale


class NormalizeObservationWrapper(gym.ObservationWrapper):
    """Normalize observations to [0, 1]."""
    
    def observation(self, observation):
        return observation.astype(np.float32) / 255.0


class AtariWrapper:
    """Complete Atari preprocessing wrapper."""
    
    def __init__(self, env_name: str, seed: int = 0, image_size: int = 84,
                 clip_rewards: bool = True, frame_stack: int = 4):
        
        import ale_py
        gym.register_envs(ale_py)
        
        env = gym.make(env_name)
        env.seed(seed)
        
        # Apply wrappers in order
        env = NoopResetWrapper(env, noop_max=30)
        env = MaxAndSkipWrapper(env, skip=4)
        env = EpisodicLifeWrapper(env)
        
        if 'FIRE' in env.unwrapped.get_action_meanings():
            env = FireResetWrapper(env)
        
        env = WarpFrameWrapper(env, width=image_size, height=image_size)
        
        if clip_rewards:
            env = ClipRewardWrapper(env)
        
        env = NormalizeObservationWrapper(env)
        env = FrameStackWrapper(env, k=frame_stack)
        
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
    
    def step(self, action):
        return self.env.step(action)
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
    
    def render(self, mode='human'):
        return self.env.render(mode)
    
    def close(self):
        return self.env.close()
    
    def seed(self, seed=None):
        return self.env.seed(seed)


class DMCWrapper:
    """DMControl Suite environment wrapper."""
    
    def __init__(self, domain_name: str, task_name: str, seed: int = 0,
                 image_size: int = 84, frame_stack: int = 3, action_repeat: int = 4):
        
        try:
            import dmc2gym
        except ImportError:
            raise ImportError("Please install dmc2gym: pip install dmc2gym")
        
        # Special camera handling for quadruped
        camera_id = 2 if domain_name == 'quadruped' else 0
        
        env = dmc2gym.make(
            domain_name=domain_name,
            task_name=task_name,
            seed=seed,
            visualize_reward=False,
            from_pixels=True,
            height=image_size,
            width=image_size,
            frame_skip=action_repeat,
            camera_id=camera_id
        )
        
        env = NormalizeObservationWrapper(env)
        env = FrameStackWrapper(env, k=frame_stack)
        
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
    
    def step(self, action):
        return self.env.step(action)
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
    
    def render(self, mode='human'):
        return self.env.render(mode)
    
    def close(self):
        return self.env.close()
    
    def seed(self, seed=None):
        return self.env.seed(seed)


def make_env(config) -> Union[AtariWrapper, DMCWrapper]:
    """Environment factory function."""
    env_name = config.environment.name
    
    # Check if it's an Atari environment
    if any(game in env_name.lower() for game in ['alien', 'pong', 'breakout', 'qbert', 'seaquest']):
        return AtariWrapper(
            env_name=env_name,
            seed=config.environment.seed,
            image_size=config.environment.image_size,
            frame_stack=config.environment.frame_stack
        )
    
    # Otherwise assume it's DMC
    else:
        if '_' in env_name:
            domain_name, task_name = env_name.split('_', 1)
        else:
            domain_name = env_name
            task_name = 'easy'  # Default task
        
        return DMCWrapper(
            domain_name=domain_name,
            task_name=task_name,
            seed=config.environment.seed,
            image_size=config.environment.image_size,
            frame_stack=config.environment.frame_stack,
            action_repeat=config.environment.action_repeat
        )
