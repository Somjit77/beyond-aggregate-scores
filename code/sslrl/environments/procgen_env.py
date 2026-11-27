"""Procgen environment wrapper with explicit train / validation / test level sets.

Procgen provides a benchmark with *explicit held-out contexts*: levels are
procedurally generated and addressed by integer id, so disjoint level sets can be
specified exactly. This is what the Atari and DMC suites cannot provide, since
neither has any context variation to hold out.

Protocol
--------
Three disjoint level sets, fixed here so they cannot drift:

  train       num_levels=200,  start_level=0        levels [0, 200)
  validation  num_levels=200,  start_level=500000   levels [500000, 500200)
  test        num_levels=0,    start_level=1000000  unbounded, disjoint from both

``num_levels=0`` means "sample from the full distribution", which Procgen offsets
by ``start_level``; combined with start_level=1000000 this gives an effectively
unbounded held-out set that cannot overlap the train or validation ranges.

Hyperparameters and design choices are selected on *validation* only. The test
set is evaluated once, at the end. Nothing is tuned on the test levels.

Observations are 64x64 RGB. To keep the agent interface identical to the Atari
pipeline (which supplies a stack of grayscale frames as a single tensor), the
wrapper converts to grayscale and stacks ``history_length`` frames by default.
Set ``procgen_grayscale: false`` to feed RGB instead, in which case the channel
count becomes 3 * history_length.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is optional on this path
    cv2 = None

# Rec. 601 luminance weights, matching cv2.COLOR_RGB2GRAY. Used so that the
# Procgen path has no hard cv2 dependency: on this cluster `module load opencv`
# swaps the loaded Python from 3.10 to 3.11, which is incompatible with the
# cp310 Procgen wheel, so the Procgen venv deliberately ships without cv2.
_RGB2GRAY = np.array([0.299, 0.587, 0.114], dtype=np.float32)

LEVEL_SPLITS = {
    "train": {"num_levels": 200, "start_level": 0},
    "validation": {"num_levels": 200, "start_level": 500_000},
    "test": {"num_levels": 0, "start_level": 1_000_000},
}


class ProcgenEnv:
    """Single-stream Procgen env exposing the same API as sslrl.utils.atari_envs.Env."""

    def __init__(self, args, split: str = "train"):
        from procgen import ProcgenGym3Env  # imported lazily: separate venv

        if split not in LEVEL_SPLITS:
            raise ValueError(f"split must be one of {sorted(LEVEL_SPLITS)}, got {split!r}")
        self.split = split
        self.device = args.device
        self.window = args.history_length
        self.grayscale = bool(getattr(args, "procgen_grayscale", True))
        self.resolution = int(getattr(args, "procgen_resolution", 64))
        self.game = getattr(args, "game", "coinrun")

        levels = LEVEL_SPLITS[split]
        self._env = ProcgenGym3Env(
            num=1,
            env_name=self.game,
            num_levels=levels["num_levels"],
            start_level=levels["start_level"],
            distribution_mode=str(getattr(args, "procgen_distribution_mode", "easy")),
            rand_seed=int(args.seed),
            use_backgrounds=bool(getattr(args, "procgen_use_backgrounds", True)),
        )
        self._n_actions = self._env.ac_space.eltype.n
        self.state_buffer: deque = deque([], maxlen=self.window)
        self.training = True
        self._last_reward = 0.0
        self._episode_done = False

    # -- observation handling -------------------------------------------------
    def _frame(self) -> torch.Tensor:
        _, obs, _ = self._env.observe()
        rgb = np.asarray(obs["rgb"][0])
        if self.resolution != rgb.shape[0]:
            if cv2 is None:
                raise ModuleNotFoundError(
                    f"resizing {rgb.shape[0]} -> {self.resolution} needs cv2; "
                    "run at the native Procgen resolution (64) or install opencv"
                )
            rgb = cv2.resize(rgb, (self.resolution, self.resolution), interpolation=cv2.INTER_AREA)
        if self.grayscale:
            frame = (rgb.astype(np.float32) @ _RGB2GRAY)
            return torch.from_numpy(frame).to(self.device).div_(255)
        frame = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.float32)
        return torch.from_numpy(frame).to(self.device).div_(255)

    def _zero_frame(self) -> torch.Tensor:
        shape = (self.resolution, self.resolution) if self.grayscale else (3, self.resolution, self.resolution)
        return torch.zeros(*shape, device=self.device)

    def _stacked(self) -> torch.Tensor:
        frames = list(self.state_buffer)
        if self.grayscale:
            return torch.stack(frames, 0)
        return torch.cat(frames, 0)

    # -- gym-like API ---------------------------------------------------------
    def reset(self) -> torch.Tensor:
        # gym3 envs auto-reset on episode end; there is no explicit reset call.
        for _ in range(self.window):
            self.state_buffer.append(self._zero_frame())
        self.state_buffer.append(self._frame())
        self._episode_done = False
        return self._stacked()

    def step(self, action):
        self._env.act(np.array([int(action)], dtype=np.int32))
        reward, _, first = self._env.observe()
        self.state_buffer.append(self._frame())
        # gym3 reports `first=True` on the step that begins a new episode, which
        # is the step *after* termination. Treat it as the terminal flag.
        done = bool(first[0])
        self._last_reward = float(reward[0])
        return self._stacked(), self._last_reward, done

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def action_space(self) -> int:
        return self._n_actions

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def render(self) -> None:  # pragma: no cover - parity with the Atari wrapper
        pass

    @property
    def channels(self) -> int:
        return self.window if self.grayscale else 3 * self.window
