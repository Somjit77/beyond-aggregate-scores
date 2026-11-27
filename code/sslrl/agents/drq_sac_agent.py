from __future__ import annotations

import torch
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import PixelSacAgent, soft_update_params


def random_shift(imgs: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ (v1) random shift: pad by repeating boundary pixels, then random crop.

    Matches Yarats et al. (2021) "Image Augmentation Is All You Need" and the
    Atari DrQ shift in ``sslrl/training/drq.py``: ``ReplicationPad2d(pad)`` +
    an independent random ``h x w`` crop per image in the batch.
    """
    n, c, h, w = imgs.shape
    padded = F.pad(imgs, (pad, pad, pad, pad), mode="replicate")
    top = torch.randint(0, 2 * pad + 1, (n,), device=imgs.device)
    left = torch.randint(0, 2 * pad + 1, (n,), device=imgs.device)
    return torch.stack([
        padded[i, :, top[i]:top[i] + h, left[i]:left[i] + w]
        for i in range(n)
    ])


class DrQSacAgent(PixelSacAgent):
    """DrQ (v1) for DMControl pixel observations.

    A standard SAC agent (inherited from :class:`PixelSacAgent`) regularized
    with the DrQ image-augmentation scheme: an independent random shift is
    applied to the observations, and the Q targets / critic loss are averaged
    over ``K`` target augmentations and ``M`` critic augmentations
    (``K = M = 2`` in the paper). Uses the same replicate-pad random shift as
    the Atari DrQ so the two domains share identical augmentation semantics.

    Everything else (Gaussian SAC actor, double-Q critic, tied encoder,
    automatic temperature tuning, soft target updates) is inherited unchanged
    from ``PixelSacAgent``.
    """

    def __init__(self, *args, shift_pad: int = 4, drq_k: int = 2, drq_m: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.shift_pad = shift_pad
        self.drq_k = drq_k
        self.drq_m = drq_m

    def _augment(self, obs: torch.Tensor) -> torch.Tensor:
        # ``obs`` arrives in [0, 255]; the encoder normalizes internally, so we
        # keep the same range and only shift the pixels.
        return random_shift(obs, pad=self.shift_pad)

    def update_critic(self, obs, action, reward, next_obs, not_done, logger, step):
        # --- DrQ target: average over K next-state views. Following the authors'
        # reference update_critic, the first view is the raw next_obs and the
        # remaining K-1 views are independently augmented.
        with torch.no_grad():
            target_q = 0.0
            for k in range(self.drq_k):
                next_obs_k = next_obs if k == 0 else self._augment(next_obs)
                _, policy_action, log_pi, _ = self.actor(next_obs_k)
                target_q1, target_q2 = self.critic_target(next_obs_k, policy_action)
                target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
                target_q = target_q + (reward + not_done * self.discount * target_v)
            target_q = target_q / self.drq_k

        # --- DrQ critic loss: sum MSE over M current-state views (raw obs first,
        # then augmented), matching the authors' reference (loss is summed, not
        # averaged, over the M views).
        critic_loss = 0.0
        for m in range(self.drq_m):
            obs_m = obs if m == 0 else self._augment(obs)
            current_q1, current_q2 = self.critic(
                obs_m, action, detach_encoder=self.detach_encoder
            )
            critic_loss = critic_loss + F.mse_loss(current_q1, target_q) + F.mse_loss(
                current_q2, target_q
            )

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", critic_loss, step)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(logger, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        log_step = step if env_step is None else env_step
        obs, action, reward, next_obs, not_done = replay_buffer.sample_rad(self.augs_funcs)

        if log_step % self.log_interval == 0:
            logger.log("train/batch_reward", reward.mean(), log_step)

        self.update_critic(obs, action, reward, next_obs, not_done, logger, log_step)

        if step % self.actor_update_freq == 0:
            # DrQ trains the actor on an augmented view of the observation too.
            self.update_actor_and_alpha(self._augment(obs), logger, log_step)

        if step % self.critic_target_update_freq == 0:
            soft_update_params(self.critic.Q1, self.critic_target.Q1, self.critic_tau)
            soft_update_params(self.critic.Q2, self.critic_target.Q2, self.critic_tau)
            soft_update_params(self.critic.encoder, self.critic_target.encoder, self.encoder_tau)
