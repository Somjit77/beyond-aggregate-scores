"""Pixel SAC with Random Network Distillation (RND) intrinsic motivation, for DMC.

Category-validation control on DMC, mirroring sslrl/agents/rnd_rainbow_agent.py. It is a
reward bonus, not a representation objective, and not part of the controlled comparison.

The RND networks, observation normalisation, intrinsic-return normalisation and beta
(int_coeff / ext_coeff = 0.5) are imported from the Atari agent, so the two ports cannot
diverge. Differences forced by the DMC pixel pipeline:
  * input: the most recent RGB frame (3 channels) of the 84x84 centre-cropped observation
    that the SAC encoder sees; the Atari reference input is one grayscale frame.
  * the predictor trains on the SAC update's own minibatch (next observations), so no
    extra replay sampling is added.

Reward handling: the bonus is added only to the reward stored in replay
(sslrl/training/sac.py). Reported training return and every evaluation use the
unmodified extrinsic reward. Deviations shared with the Atari port: the bonus is computed
at insertion time, and there is a single critic (no separate intrinsic value head).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import optim

from sslrl.agents.pixel_sac_agent import soft_update_params
from sslrl.agents.rnd_rainbow_agent import (
    EXT_COEFF,
    INT_COEFF,
    INT_GAMMA,
    OBS_CLIP,
    _conv_trunk,
    _Predictor,
    _RewardForwardFilter,
    _RunningMeanStd,
    _Target,
)
from sslrl.agents.sac_images_agent import SACImagesAgent
from sslrl.models.model_utils import center_crop_image


class RNDSACAgent(SACImagesAgent):
    """Pixel-SAC baseline (identical config) plus an RND exploration bonus."""

    def __init__(self, *args, rnd_beta=INT_COEFF / EXT_COEFF, rnd_learning_rate=1e-4,
                 rnd_obs_norm_warmup=1000, **kwargs):
        self.rnd_predictor = None  # PixelSacAgent.__init__ calls self.train() before RND exists
        super().__init__(*args, **kwargs)
        if self.encoder_type != "pixel":
            raise ValueError("RNDSACAgent requires pixel observations")
        self.rnd_beta = float(rnd_beta)
        self.rnd_warmup = int(rnd_obs_norm_warmup)
        self.rnd_channels = 3
        res = self.image_size
        with torch.no_grad():
            n_flat = int(_conv_trunk(self.rnd_channels)(torch.zeros(1, self.rnd_channels, res, res)).numel())
        self.rnd_target = _Target(self.rnd_channels, n_flat).to(self.device)
        self.rnd_predictor = _Predictor(self.rnd_channels, n_flat).to(self.device)
        for p in self.rnd_target.parameters():
            p.requires_grad = False
        self.rnd_target.eval()
        self.rnd_optimiser = optim.Adam(self.rnd_predictor.parameters(), lr=float(rnd_learning_rate))
        self._obs_rms = _RunningMeanStd(shape=(self.rnd_channels, res, res))
        self._ret_rms = _RunningMeanStd(shape=())
        self._rff = _RewardForwardFilter(INT_GAMMA)
        self._obs_seen = 0
        self.last_intrinsic_raw = 0.0
        self.last_intrinsic_scaled = 0.0
        self.train()

    def train(self, training=True):
        super().train(training)
        if getattr(self, "rnd_predictor", None) is not None:
            self.rnd_predictor.train(training)

    # -- helpers ----------------------------------------------------------------
    def _normalise_obs(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self._obs_rms.mean, dtype=torch.float32, device=x.device)
        std = torch.as_tensor(self._obs_rms.std, dtype=torch.float32, device=x.device)
        return torch.clamp((x - mean) / (std + 1e-8), -OBS_CLIP, OBS_CLIP)

    @torch.no_grad()
    def raw_novelty(self, frames01: torch.Tensor) -> torch.Tensor:
        """Per-sample predictor error for a batch of last RGB frames in [0, 1]."""
        z = self._normalise_obs(frames01)
        return ((self.rnd_predictor(z) - self.rnd_target(z)) ** 2).mean(dim=1)

    def _last_frame01(self, obs_np: np.ndarray) -> np.ndarray:
        if obs_np.shape[-1] != self.image_size:
            obs_np = center_crop_image(obs_np, self.image_size)
        return np.ascontiguousarray(obs_np[-self.rnd_channels:], dtype=np.float32) / 255.0

    # -- intrinsic reward (insertion time) ------------------------------------------
    @torch.no_grad()
    def intrinsic_reward(self, next_obs_np: np.ndarray) -> float:
        frame = self._last_frame01(next_obs_np)
        self._obs_rms.update(frame[None])
        self._obs_seen += 1
        x = torch.from_numpy(frame).to(self.device).unsqueeze(0)
        err = float(self.raw_novelty(x).item())
        self.last_intrinsic_raw = err
        # Normalise by the running std of the DISCOUNTED intrinsic return, as in the reference.
        self._ret_rms.update(np.array([self._rff.update(err)]))
        if self._obs_seen <= self.rnd_warmup:
            self.last_intrinsic_scaled = 0.0
            return 0.0
        scaled = self.rnd_beta * err / (float(self._ret_rms.std) + 1e-8)
        self.last_intrinsic_scaled = float(scaled)
        return float(scaled)

    # -- update -------------------------------------------------------------------
    def update_rnd(self, next_obs: torch.Tensor, logger, step) -> None:
        if self._obs_seen <= self.rnd_warmup:
            return
        z = self._normalise_obs(next_obs[:, -self.rnd_channels:] / 255.0)
        with torch.no_grad():
            target = self.rnd_target(z)
        loss = ((self.rnd_predictor(z) - target) ** 2).mean()
        self.rnd_optimiser.zero_grad(set_to_none=True)
        loss.backward()
        self.rnd_optimiser.step()
        if step % self.log_interval == 0:
            logger.log("train_rnd/predictor_loss", loss, step)
            logger.log("train_rnd/last_intrinsic_scaled", self.last_intrinsic_scaled, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        """PixelSacAgent.update unchanged, plus one RND predictor step on the same minibatch."""
        log_step = step if env_step is None else env_step
        obs, action, reward, next_obs, not_done = replay_buffer.sample_rad(self.augs_funcs)
        if log_step % self.log_interval == 0:
            logger.log("train/batch_reward", reward.mean(), log_step)
        self.update_critic(obs, action, reward, next_obs, not_done, logger, log_step)
        if step % self.actor_update_freq == 0:
            self.update_actor_and_alpha(obs, logger, log_step)
        if step % self.critic_target_update_freq == 0:
            soft_update_params(self.critic.Q1, self.critic_target.Q1, self.critic_tau)
            soft_update_params(self.critic.Q2, self.critic_target.Q2, self.critic_tau)
            soft_update_params(self.critic.encoder, self.critic_target.encoder, self.encoder_tau)
            self._after_target_update()
        self.update_rnd(next_obs, logger, log_step)
