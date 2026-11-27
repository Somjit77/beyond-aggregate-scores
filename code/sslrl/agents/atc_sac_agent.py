import os

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

from sslrl.agents.pixel_sac_agent import PixelSacAgent, soft_update_params, weight_init
from sslrl.models.rainbow import ContrastModel
from sslrl.utils.data_augmentations import random_shift


IGNORE_INDEX = -100


class ATCProjection(nn.Module):
    """Projection head used by the ATC contrastive objective."""

    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.projection = nn.Linear(input_dim, latent_dim)
        self.apply(weight_init)

    def forward(self, x):
        return self.projection(x)


class ATCSACAgent(PixelSacAgent):
    """Pixel SAC with an auxiliary temporal contrastive ATC objective."""

    def __init__(
        self,
        *args,
        min_steps_ul=50000,
        ul_delta_T=3,
        ul_batch_B=None,
        ul_batch_T=16,
        ul_random_shift_prob=0.1,
        ul_random_shift_pad=4,
        ul_latent_size=256,
        ul_anchor_hidden_sizes=512,
        ul_learning_rate=1e-3,
        ul_clip_grad_norm=10.0,
        ul_target_update_tau=0.01,
        ul_target_update_interval=1,
        ul_update_schedule="constant_1",
        atc_loss_weight=1.0,
        **kwargs,
    ):
        self.min_steps_ul = int(min_steps_ul)
        self.ul_delta_T = int(ul_delta_T)
        self.ul_batch_B = None if ul_batch_B is None else int(ul_batch_B)
        self.ul_batch_T = int(ul_batch_T)
        self.ul_random_shift_prob = float(ul_random_shift_prob)
        self.ul_random_shift_pad = int(ul_random_shift_pad)
        self.ul_latent_size = int(ul_latent_size)
        self.ul_anchor_hidden_sizes = ul_anchor_hidden_sizes
        self.ul_learning_rate = float(ul_learning_rate)
        self.ul_clip_grad_norm = ul_clip_grad_norm
        self.ul_target_update_tau = float(ul_target_update_tau)
        self.ul_target_update_interval = max(1, int(ul_target_update_interval))
        self.ul_update_schedule = ul_update_schedule
        self.atc_loss_weight = float(atc_loss_weight)
        self.ul_update_counter = 0

        self.atc_projector = None
        self.atc_target_encoder = None
        self.atc_target_projector = None
        self.atc_contrast = None
        self.atc_optimizer = None
        self.c_e_loss = None

        super().__init__(*args, use_decoder=False, **kwargs)

        if self.encoder_type != "pixel":
            raise ValueError("ATCSACAgent requires pixel observations")
        if self.ul_delta_T < 1:
            raise ValueError("ul_delta_T must be at least 1")

        feature_dim = self.critic.encoder.feature_dim
        self.atc_projector = ATCProjection(feature_dim, self.ul_latent_size).to(self.device)
        self.atc_target_encoder = self._build_target_encoder().to(self.device)
        self.atc_target_projector = ATCProjection(feature_dim, self.ul_latent_size).to(self.device)
        self.atc_target_projector.load_state_dict(self.atc_projector.state_dict())
        for param in self.atc_target_projector.parameters():
            param.requires_grad = False

        self.atc_contrast = ContrastModel(
            latent_size=self.ul_latent_size,
            anchor_hidden_sizes=self.ul_anchor_hidden_sizes,
        ).to(self.device)
        self.c_e_loss = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

        self.atc_optimizer = torch.optim.Adam(self.atc_parameters(), lr=self.ul_learning_rate)
        self.train()

    def _build_target_encoder(self):
        import copy

        target_encoder = copy.deepcopy(self.critic.encoder)
        for param in target_encoder.parameters():
            param.requires_grad = False
        return target_encoder

    def atc_parameters(self):
        for param in self.critic.encoder.parameters():
            yield param
        for param in self.atc_projector.parameters():
            yield param
        for param in self.atc_contrast.parameters():
            yield param

    def train(self, training=True):
        super().train(training)
        if self.atc_projector is not None:
            self.atc_projector.train(training)
        if self.atc_contrast is not None:
            self.atc_contrast.train(training)
        if self.atc_target_encoder is not None:
            self.atc_target_encoder.train(False)
        if self.atc_target_projector is not None:
            self.atc_target_projector.train(False)

    def _center_crop(self, images):
        if images.shape[-1] == self.image_size:
            return images
        height = images.shape[-2]
        width = images.shape[-1]
        top = (height - self.image_size) // 2
        left = (width - self.image_size) // 2
        return images[..., top:top + self.image_size, left:left + self.image_size]

    def _augment_atc_images(self, images):
        images = self._center_crop(images)
        if self.ul_random_shift_prob <= 0:
            return images
        if torch.rand((), device=images.device).item() >= self.ul_random_shift_prob:
            return images
        return random_shift(images, pad=self.ul_random_shift_pad)

    def _num_atc_updates(self, step):
        if self.atc_loss_weight <= 0.0 or step < self.min_steps_ul:
            return 0
        if isinstance(self.ul_update_schedule, str) and self.ul_update_schedule.startswith("constant_"):
            return max(0, int(self.ul_update_schedule.split("_", 1)[1]))
        return 1

    def _update_atc_target(self):
        soft_update_params(self.critic.encoder, self.atc_target_encoder, self.ul_target_update_tau)
        soft_update_params(self.atc_projector, self.atc_target_projector, self.ul_target_update_tau)

    def _valid_atc_pairs(self, not_done_seq):
        valid = torch.cumprod(not_done_seq[: self.ul_delta_T].squeeze(-1), dim=0)[-1]
        return valid.bool()

    def _compute_atc_loss(self, obs_seq, not_done_seq):
        anchor_obs = self._augment_atc_images(obs_seq[0])
        positive_obs = self._augment_atc_images(obs_seq[self.ul_delta_T])
        valid = self._valid_atc_pairs(not_done_seq)

        if not valid.any():
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero, zero, valid

        anchor_latent = self.atc_projector(self.critic.encoder(anchor_obs, detach=False))
        with torch.no_grad():
            positive_latent = self.atc_target_projector(self.atc_target_encoder(positive_obs))

        logits = self.atc_contrast(anchor_latent, positive_latent)
        labels = torch.arange(anchor_latent.shape[0], dtype=torch.long, device=self.device)
        labels = labels.masked_fill(~valid, IGNORE_INDEX)

        loss = self.c_e_loss(logits, labels)
        predictions = logits.detach().argmax(dim=1)
        accuracy = (predictions[valid] == labels[valid]).float().mean()
        return loss, accuracy, logits.detach(), valid

    def _optimize_atc(self, replay_buffer, logger, step):
        try:
            obs_seq, _, _, not_done_seq = replay_buffer.sample_sequence(
                self.ul_delta_T,
                batch_size=self.ul_batch_B,
            )
        except ValueError:
            return

        loss, accuracy, _, valid = self._compute_atc_loss(obs_seq, not_done_seq)
        if not valid.any():
            if step % self.log_interval == 0:
                logger.log("train_atc/valid_pairs", valid.float().sum(), step)
            return

        self.atc_optimizer.zero_grad()
        weighted_loss = self.atc_loss_weight * loss
        weighted_loss.backward()

        if self.ul_clip_grad_norm is not None and self.ul_clip_grad_norm > 0:
            grad_norm = clip_grad_norm_(list(self.atc_parameters()), self.ul_clip_grad_norm)
        else:
            grad_norm = torch.tensor(0.0, device=self.device)

        self.atc_optimizer.step()
        self.ul_update_counter += 1

        if self.ul_update_counter % self.ul_target_update_interval == 0:
            self._update_atc_target()

        if step % self.log_interval == 0:
            logger.log("train_atc/loss", loss, step)
            logger.log("train_atc/weighted_loss", weighted_loss, step)
            logger.log("train_atc/accuracy", accuracy, step)
            logger.log("train_atc/grad_norm", grad_norm, step)
            logger.log("train_atc/valid_pairs", valid.float().sum(), step)

    def update(self, replay_buffer, logger, step, env_step=None):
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

        for _ in range(self._num_atc_updates(step)):
            self._optimize_atc(replay_buffer, logger, log_step)

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        torch.save(
            {
                "atc_projector": self.atc_projector.state_dict(),
                "atc_target_encoder": self.atc_target_encoder.state_dict(),
                "atc_target_projector": self.atc_target_projector.state_dict(),
                "atc_contrast": self.atc_contrast.state_dict(),
                "atc_optimizer": self.atc_optimizer.state_dict(),
                "ul_update_counter": self.ul_update_counter,
            },
            os.path.join(model_dir, f"atc_sac_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        state = torch.load(os.path.join(model_dir, f"atc_sac_{step}.pt"))
        self.atc_projector.load_state_dict(state["atc_projector"])
        self.atc_target_encoder.load_state_dict(state["atc_target_encoder"])
        self.atc_target_projector.load_state_dict(state["atc_target_projector"])
        self.atc_contrast.load_state_dict(state["atc_contrast"])
        self.atc_optimizer.load_state_dict(state["atc_optimizer"])
        self.ul_update_counter = state.get("ul_update_counter", 0)
