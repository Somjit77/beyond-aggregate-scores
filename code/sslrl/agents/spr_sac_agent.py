from __future__ import annotations

import copy
import os

import torch
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import PixelSacAgent, soft_update_params
from sslrl.models.spr_dmc import (
    MLPTransitionModel,
    SPRAugmentation,
    build_classifier,
    build_final_classifier,
    maybe_no_grad,
    normalized_mse,
)


class SPRDMCAgent(PixelSacAgent):
    """SAC image agent with Atari-style SPR defaults and sequence loss structure."""

    def __init__(
        self,
        *args,
        jumps=5,
        augmentation=None,
        aug_prob=1.0,
        target_augmentation=1,
        eval_augmentation=0,
        momentum_tau=0.01,
        momentum_encoder=1,
        shared_encoder=0,
        local_spr=0,
        global_spr=1,
        classifier="q_l1",
        final_classifier="linear",
        q_l1_type=None,
        reward_loss_weight=0.0,
        model_rl_weight=0.0,
        model_spr_weight=5.0,
        t0_spr_loss_weight=0.0,
        dynamics_blocks=0,
        residual_tm=0.0,
        norm_type="bn",
        renormalize=True,
        time_offset=0,
        **kwargs,
    ):
        self.jumps = int(jumps)
        self.augmentation = list(augmentation or ["shift", "intensity"])
        self.aug_prob = float(aug_prob)
        self.target_augmentation = int(target_augmentation)
        self.eval_augmentation = int(eval_augmentation)
        self.momentum_tau = float(momentum_tau)
        self.momentum_encoder = bool(momentum_encoder)
        self.shared_encoder = bool(shared_encoder)
        self.local_spr = bool(local_spr)
        self.global_spr = bool(global_spr)
        self.classifier = classifier
        self.final_classifier = final_classifier
        self.q_l1_type = list(q_l1_type or ["value", "advantage"])
        self.reward_loss_weight = float(reward_loss_weight)
        self.model_rl_weight = float(model_rl_weight)
        self.model_spr_weight = float(model_spr_weight)
        self.t0_spr_loss_weight = float(t0_spr_loss_weight)
        self.dynamics_blocks = int(dynamics_blocks)
        self.residual_tm = bool(residual_tm)
        self.norm_type = norm_type
        self.renormalize = bool(renormalize)
        self.time_offset = int(time_offset)

        self.spr_transform = None
        self.transition_model = None
        self.target_encoder = None
        self.global_classifier = None
        self.global_target_classifier = None
        self.global_final_classifier = None
        self.spr_enabled = False

        super().__init__(*args, **kwargs)

        if self.momentum_encoder and self.shared_encoder:
            raise ValueError("SPRDMCAgent does not support momentum_encoder with shared_encoder")
        if self.jumps < 1:
            raise ValueError("SPRDMCAgent requires jumps >= 1")
        if self.time_offset != 0:
            raise NotImplementedError("SPRDMCAgent currently supports only time_offset=0")
        if self.local_spr:
            raise NotImplementedError("SPRDMCAgent currently supports only global SPR")
        if self.model_rl_weight != 0.0:
            raise NotImplementedError("model_rl_weight is not supported for spr_dmc on SAC")
        if not self.global_spr:
            raise ValueError("SPRDMCAgent requires global_spr=1")

        self.spr_enabled = any(
            weight > 0.0
            for weight in (self.model_spr_weight, self.t0_spr_loss_weight, self.reward_loss_weight)
        )

        self.spr_transform = SPRAugmentation(
            self.image_size,
            self.augmentation,
            aug_prob=self.aug_prob,
        ).to(self.device)

        feature_dim = self.critic.encoder.feature_dim
        transition_hidden_dim = max(self.hidden_dim, feature_dim)
        self.transition_model = MLPTransitionModel(
            feature_dim,
            self.action_shape[0],
            transition_hidden_dim,
            hidden_layers=max(1, self.dynamics_blocks + 1),
            residual=self.residual_tm,
            renormalize_latents=self.renormalize,
        ).to(self.device)

        self.target_encoder = self._build_target_encoder().to(self.device)
        self.global_classifier, classifier_dim = build_classifier(
            self.classifier,
            feature_dim,
            q_l1_type=self.q_l1_type,
        )
        self.global_classifier = self.global_classifier.to(self.device)
        self.global_target_classifier = self._build_target_classifier(self.global_classifier).to(self.device)
        self.global_final_classifier = build_final_classifier(
            self.final_classifier,
            classifier_dim,
        ).to(self.device)

        extra_params = [
            self.transition_model.parameters(),
            self.global_classifier.parameters(),
            self.global_final_classifier.parameters(),
        ]
        if not self.momentum_encoder and not self.shared_encoder:
            extra_params.append(self.target_encoder.parameters())
            if self.global_target_classifier is not self.global_classifier:
                extra_params.append(self.global_target_classifier.parameters())
        self._rebuild_critic_optimizer(*extra_params)

        self.train()

    def _build_target_encoder(self):
        if self.momentum_encoder:
            target_encoder = copy.deepcopy(self.critic.encoder)
            for param in target_encoder.parameters():
                param.requires_grad = False
            return target_encoder
        if self.shared_encoder:
            return self.critic.encoder
        return copy.deepcopy(self.critic.encoder)

    def _build_target_classifier(self, classifier_module):
        if self.momentum_encoder:
            target_classifier = copy.deepcopy(classifier_module)
            for param in target_classifier.parameters():
                param.requires_grad = False
            return target_classifier
        if self.shared_encoder:
            return classifier_module
        return copy.deepcopy(classifier_module)

    def train(self, training=True):
        super().train(training)
        if self.transition_model is not None:
            self.transition_model.train(training)
        if self.global_classifier is not None:
            self.global_classifier.train(training)
        if self.global_final_classifier is not None:
            self.global_final_classifier.train(training)
        if self.global_target_classifier is not None and self.global_target_classifier is not self.global_classifier:
            self.global_target_classifier.train(training and not self.momentum_encoder)
        if self.target_encoder is not None and self.target_encoder is not self.critic.encoder:
            self.target_encoder.train(training and not self.momentum_encoder)

    def _center_crop_sequence(self, obs_seq):
        if obs_seq.shape[-1] == self.image_size:
            return obs_seq
        height = obs_seq.shape[-2]
        width = obs_seq.shape[-1]
        top = (height - self.image_size) // 2
        left = (width - self.image_size) // 2
        return obs_seq[..., top:top + self.image_size, left:left + self.image_size]

    def _apply_spr_augmentation(self, obs_seq, augment=True):
        obs_seq = self._center_crop_sequence(obs_seq)
        return self.spr_transform(obs_seq, augment=augment)

    def _encode_online(self, obs):
        return self.critic.encoder(obs * 255.0, detach=False)

    def _encode_target(self, obs):
        return self.target_encoder(obs * 255.0, detach=False)

    def _sequence_masks(self, not_done_seq):
        batch_size = not_done_seq.shape[1]
        masks = torch.ones((self.jumps + 1, batch_size), device=not_done_seq.device)
        masks[1:] = torch.cumprod(not_done_seq.squeeze(-1), dim=0)
        return masks

    def _compute_spr_losses(self, obs_seq, action_seq, reward_seq, not_done_seq):
        augmented_obs = self._apply_spr_augmentation(obs_seq, augment=True)
        target_obs = self._apply_spr_augmentation(
            obs_seq,
            augment=bool(self.target_augmentation),
        )

        latent = self._encode_online(augmented_obs[0])
        predicted_latents = [latent]
        predicted_rewards = []

        for jump in range(self.jumps):
            latent, reward_prediction = self.transition_model(latent, action_seq[jump])
            predicted_latents.append(latent)
            predicted_rewards.append(reward_prediction)

        predicted_latents = torch.stack(predicted_latents, dim=0)
        batch_size = predicted_latents.shape[1]

        flat_predicted = predicted_latents.view(-1, predicted_latents.shape[-1])
        global_predictions = self.global_classifier(flat_predicted)
        global_predictions = self.global_final_classifier(global_predictions)
        global_predictions = global_predictions.view(self.jumps + 1, batch_size, -1)

        with maybe_no_grad(self.momentum_encoder):
            flat_target_obs = target_obs.view(-1, *target_obs.shape[-3:])
            target_latents = self._encode_target(flat_target_obs)
            global_targets = self.global_target_classifier(target_latents)
        global_targets = global_targets.view(self.jumps + 1, batch_size, -1)

        spr_losses = normalized_mse(global_predictions, global_targets)
        masks = self._sequence_masks(not_done_seq)

        t0_spr_loss = (spr_losses[0] * masks[0]).mean()
        future_mask = masks[1:]
        future_denom = future_mask.sum().clamp_min(1.0)
        model_spr_loss = (spr_losses[1:] * future_mask).sum() / future_denom

        reward_loss = torch.tensor(0.0, device=self.device)
        if self.reward_loss_weight > 0.0 and predicted_rewards:
            predicted_rewards = torch.stack(predicted_rewards, dim=0)
            reward_losses = F.mse_loss(predicted_rewards, reward_seq, reduction="none").mean(dim=-1)
            reward_loss = (reward_losses * future_mask).sum() / future_denom

        return t0_spr_loss, model_spr_loss, reward_loss

    def _update_momentum_targets(self):
        if not self.momentum_encoder:
            return
        soft_update_params(self.critic.encoder, self.target_encoder, self.momentum_tau)
        if self.global_target_classifier is not self.global_classifier:
            soft_update_params(self.global_classifier, self.global_target_classifier, self.momentum_tau)

    def update_critic(
        self,
        obs,
        action,
        reward,
        next_obs,
        not_done,
        logger,
        step,
        spr_obs_seq=None,
        spr_action_seq=None,
        spr_reward_seq=None,
        spr_not_done_seq=None,
    ):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, policy_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
            target_q = reward + (not_done * self.discount * target_v)

        current_q1, current_q2 = self.critic(obs, action, detach_encoder=self.detach_encoder)
        q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        total_loss = q_loss

        t0_spr_loss = torch.tensor(0.0, device=self.device)
        model_spr_loss = torch.tensor(0.0, device=self.device)
        reward_prediction_loss = torch.tensor(0.0, device=self.device)
        if self.spr_enabled:
            t0_spr_loss, model_spr_loss, reward_prediction_loss = self._compute_spr_losses(
                spr_obs_seq,
                spr_action_seq,
                spr_reward_seq,
                spr_not_done_seq,
            )
            total_loss = total_loss + self.t0_spr_loss_weight * t0_spr_loss
            total_loss = total_loss + self.model_spr_weight * model_spr_loss
            total_loss = total_loss + self.reward_loss_weight * reward_prediction_loss

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", total_loss, step)
            logger.log("train_critic/q_loss", q_loss, step)
            if self.spr_enabled:
                logger.log("train_spr/t0_loss", t0_spr_loss, step)
                logger.log("train_spr/model_loss", model_spr_loss, step)
                logger.log("train_spr/reward_loss", reward_prediction_loss, step)

        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.critic_optimizer.step()
        self._update_momentum_targets()
        self.critic.log(logger, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        log_step = step if env_step is None else env_step
        if self.encoder_type == "pixel":
            spr_obs_seq, spr_action_seq, spr_reward_seq, spr_not_done_seq, idxs = replay_buffer.sample_sequence(
                self.jumps,
                return_idxs=True,
            )
            obs, action, reward, next_obs, not_done = replay_buffer.sample_rad(
                self.augs_funcs,
                idxs=idxs,
            )
        else:
            raise ValueError("SPRDMCAgent only supports pixel observations")

        if log_step % self.log_interval == 0:
            logger.log("train/batch_reward", reward.mean(), log_step)

        self.update_critic(
            obs,
            action,
            reward,
            next_obs,
            not_done,
            logger,
            log_step,
            spr_obs_seq=spr_obs_seq,
            spr_action_seq=spr_action_seq,
            spr_reward_seq=spr_reward_seq,
            spr_not_done_seq=spr_not_done_seq,
        )

        if step % self.actor_update_freq == 0:
            self.update_actor_and_alpha(obs, logger, log_step)

        if step % self.critic_target_update_freq == 0:
            soft_update_params(self.critic.Q1, self.critic_target.Q1, self.critic_tau)
            soft_update_params(self.critic.Q2, self.critic_target.Q2, self.critic_tau)
            soft_update_params(self.critic.encoder, self.critic_target.encoder, self.encoder_tau)
            self._after_target_update()

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        torch.save(
            {
                "transition_model": self.transition_model.state_dict(),
                "target_encoder": None if self.target_encoder is self.critic.encoder else self.target_encoder.state_dict(),
                "global_classifier": self.global_classifier.state_dict(),
                "global_target_classifier": None
                if self.global_target_classifier is self.global_classifier
                else self.global_target_classifier.state_dict(),
                "global_final_classifier": self.global_final_classifier.state_dict(),
            },
            os.path.join(model_dir, f"spr_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        spr_state = torch.load(os.path.join(model_dir, f"spr_{step}.pt"))
        self.transition_model.load_state_dict(spr_state["transition_model"])
        if self.target_encoder is not self.critic.encoder and spr_state["target_encoder"] is not None:
            self.target_encoder.load_state_dict(spr_state["target_encoder"])
        self.global_classifier.load_state_dict(spr_state["global_classifier"])
        if self.global_target_classifier is not self.global_classifier and spr_state["global_target_classifier"] is not None:
            self.global_target_classifier.load_state_dict(spr_state["global_target_classifier"])
        self.global_final_classifier.load_state_dict(spr_state["global_final_classifier"])
