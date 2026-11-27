from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import PixelSacAgent, soft_update_params
from sslrl.models.bbf import DQN_Conv, MLP, renormalize as bbf_renormalize
from sslrl.utils.bbf_utils import RandomShiftsAug
from sslrl.utils.utils import set_seed_everywhere, weight_init as bbf_weight_init


def normalized_bbf_mse(prediction, target):
    prediction = F.normalize(prediction.float(), p=2.0, dim=-1, eps=1e-5)
    target = F.normalize(target.float(), p=2.0, dim=-1, eps=1e-5)
    return F.mse_loss(prediction, target, reduction="none").sum(dim=-1)


class BBFSACAgent(PixelSacAgent):
    """SAC image agent carrying BBF representation-learning components into DMC."""

    def __init__(
        self,
        *args,
        jumps=5,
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
        bbf_shift_pad=4,
        bbf_noise_scale=0.05,
        bbf_noise_clip=2.0,
        reset_every=40000,
        bbf_reset_alpha=0.5,
        bbf_optimizer_weight_decay=0.1,
        bbf_optimizer_eps=1.5e-4,
        seed=None,
        **kwargs,
    ):
        self.jumps = int(jumps)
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
        self.bbf_shift_pad = int(bbf_shift_pad)
        self.bbf_noise_scale = float(bbf_noise_scale)
        self.bbf_noise_clip = float(bbf_noise_clip)
        self.reset_every = int(reset_every)
        self.bbf_reset_alpha = float(bbf_reset_alpha)
        self.bbf_optimizer_weight_decay = float(bbf_optimizer_weight_decay)
        self.bbf_optimizer_eps = float(bbf_optimizer_eps)
        self.seed = None if seed is None else int(seed)

        self.bbf_aug = None
        self.transition_model = None
        self.online_projection = None
        self.online_prediction = None
        self.reward_predictor = None
        self.target_encoder = None
        self.target_projection = None
        self.spr_enabled = False
        self.grad_step = 0

        super().__init__(*args, **kwargs)

        if self.encoder_type != "bbf_impala":
            raise ValueError("BBFSACAgent requires encoder_type='bbf_impala'")
        if self.shared_encoder:
            raise NotImplementedError("BBFSACAgent does not support shared_encoder")
        if not self.momentum_encoder:
            raise NotImplementedError("BBFSACAgent requires momentum_encoder=1")
        if self.jumps < 1:
            raise ValueError("BBFSACAgent requires jumps >= 1")
        if self.time_offset != 0:
            raise NotImplementedError("BBFSACAgent currently supports only time_offset=0")
        if self.local_spr:
            raise NotImplementedError("BBFSACAgent currently supports only global BBF targets")
        if not self.global_spr:
            raise ValueError("BBFSACAgent requires global_spr=1")
        if self.model_rl_weight != 0.0:
            raise NotImplementedError("model_rl_weight is not supported for bbf_sac on SAC")
        if self.dynamics_blocks != 0 or self.residual_tm:
            raise NotImplementedError("BBFSACAgent uses the BBF transition model, not SPR dynamics settings")
        if self.classifier != "q_l1" or self.final_classifier != "linear":
            raise NotImplementedError("BBFSACAgent does not use SPR classifier heads")
        if self.norm_type != "bn" or not self.renormalize:
            raise NotImplementedError("BBFSACAgent uses the BBF latent normalization path")

        self.spr_enabled = any(
            weight > 0.0
            for weight in (self.model_spr_weight, self.t0_spr_loss_weight, self.reward_loss_weight)
        )

        self.bbf_aug = RandomShiftsAug(self.bbf_shift_pad).to(self.device)

        with torch.no_grad():
            dummy_obs = torch.zeros(1, *self.obs_shape, device=self.device)
            conv_latent = self.critic.encoder.forward_conv_map(dummy_obs)
        self.latent_channels = int(conv_latent.shape[1])
        self.latent_height = int(conv_latent.shape[2])
        self.latent_width = int(conv_latent.shape[3])
        self.aux_dim = int(self.hidden_dim)
        self.flat_latent_dim = int(conv_latent[0].numel())

        self.transition_model = self._build_transition_model().to(self.device)
        self.online_projection = self._build_projection_head().to(self.device)
        self.online_prediction = self._build_prediction_head().to(self.device)
        if self.reward_loss_weight > 0.0:
            self.reward_predictor = self._build_reward_predictor().to(self.device)
        self.target_encoder = self._build_target_encoder().to(self.device)
        self.target_projection = self._build_target_projection().to(self.device)

        extra_params = [
            self.transition_model.parameters(),
            self.online_projection.parameters(),
            self.online_prediction.parameters(),
        ]
        if self.reward_predictor is not None:
            extra_params.append(self.reward_predictor.parameters())
        self._rebuild_critic_optimizer(*extra_params)

        self.train()

    def _build_transition_model(self):
        return nn.Sequential(
            DQN_Conv(
                self.latent_channels + self.action_shape[0],
                self.latent_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            DQN_Conv(
                self.latent_channels,
                self.latent_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

    def _build_projection_head(self):
        return MLP(
            self.flat_latent_dim,
            out_hiddens=self.aux_dim,
            med_hiddens=self.aux_dim,
            layers=1,
        )

    def _build_prediction_head(self):
        return MLP(
            self.aux_dim,
            out_hiddens=self.aux_dim,
            layers=1,
            last_init=bbf_weight_init,
        )

    def _build_reward_predictor(self):
        module = nn.Sequential(
            nn.Linear(self.aux_dim, self.aux_dim),
            nn.ReLU(),
            nn.Linear(self.aux_dim, 1),
        )
        module.apply(bbf_weight_init)
        return module

    def _freeze_module(self, module):
        for param in module.parameters():
            param.requires_grad = False

    def _rebuild_critic_optimizer(self, *extra_parameter_groups):
        critic_group = self.critic_optimizer.param_groups[0]
        critic_parameters = list(self.critic.parameters())
        for param_group in extra_parameter_groups:
            critic_parameters.extend(list(param_group))
        self.critic_optimizer = torch.optim.AdamW(
            critic_parameters,
            lr=critic_group["lr"],
            betas=critic_group["betas"],
            weight_decay=self.bbf_optimizer_weight_decay,
            eps=self.bbf_optimizer_eps,
        )

    def _build_target_encoder(self):
        target_encoder = copy.deepcopy(self.critic.encoder)
        self._freeze_module(target_encoder)
        return target_encoder

    def _build_target_projection(self):
        target_projection = copy.deepcopy(self.online_projection)
        self._freeze_module(target_projection)
        return target_projection

    def train(self, training=True):
        super().train(training)
        if self.transition_model is not None:
            self.transition_model.train(training)
        if self.online_projection is not None:
            self.online_projection.train(training)
        if self.online_prediction is not None:
            self.online_prediction.train(training)
        if self.reward_predictor is not None:
            self.reward_predictor.train(training)
        if self.target_encoder is not None:
            self.target_encoder.train(False)
        if self.target_projection is not None:
            self.target_projection.train(False)

    def _center_crop_pixels(self, obs):
        if obs.shape[-1] == self.image_size:
            return obs
        height = obs.shape[-2]
        width = obs.shape[-1]
        top = (height - self.image_size) // 2
        left = (width - self.image_size) // 2
        return obs[..., top:top + self.image_size, left:left + self.image_size]

    def _apply_bbf_preprocessing(self, obs):
        obs = self._center_crop_pixels(obs.float())
        prefix_shape = obs.shape[:-3]
        obs = obs.reshape(-1, *obs.shape[-3:])
        obs = self.bbf_aug(obs)
        noise = 1.0 + self.bbf_noise_scale * torch.randn_like(obs).clamp(
            -self.bbf_noise_clip,
            self.bbf_noise_clip,
        )
        obs = obs * noise
        return obs.reshape(*prefix_shape, *obs.shape[-3:])

    def _encode_online_conv(self, obs):
        return self.critic.encoder.forward_conv_map(obs)

    def _encode_target_conv(self, obs):
        return self.target_encoder.forward_conv_map(obs)

    def _project_online(self, latents, predict=True):
        flat_latents = latents.reshape(latents.shape[0], -1)
        projected = self.online_projection(flat_latents)
        if predict:
            projected = self.online_prediction(projected)
        return projected

    def _project_target(self, latents):
        flat_latents = latents.reshape(latents.shape[0], -1)
        return self.target_projection(flat_latents)

    def _predict_future_latents(self, latent, action_seq):
        predicted_latents = []
        predicted_rewards = []
        for jump in range(self.jumps):
            tiled_action = action_seq[jump].unsqueeze(-1).unsqueeze(-1)
            tiled_action = tiled_action.expand(-1, -1, self.latent_height, self.latent_width)
            latent = self.transition_model(torch.cat([latent, tiled_action], dim=1))
            latent = bbf_renormalize(latent)
            predicted_latents.append(latent)
            if self.reward_predictor is not None:
                projected_latent = self._project_online(latent, predict=False)
                predicted_rewards.append(self.reward_predictor(projected_latent))
        return torch.stack(predicted_latents, dim=0), predicted_rewards

    def _same_traj_mask(self, not_done_seq):
        return torch.prod(not_done_seq.squeeze(-1), dim=0)

    def _compute_bbf_losses(self, processed_obs_seq, action_seq, reward_seq, not_done_seq):
        current_latent = self._encode_online_conv(processed_obs_seq[0])
        predicted_latents, predicted_rewards = self._predict_future_latents(current_latent, action_seq)
        batch_size = predicted_latents.shape[1]

        flat_predicted = predicted_latents.reshape(-1, *predicted_latents.shape[-3:])
        predicted_repr = self._project_online(flat_predicted, predict=True)
        predicted_repr = predicted_repr.reshape(self.jumps, batch_size, -1)

        with torch.no_grad():
            flat_target_obs = processed_obs_seq[1:].reshape(-1, *processed_obs_seq.shape[-3:])
            target_latents = self._encode_target_conv(flat_target_obs)
            target_repr = self._project_target(target_latents)
        target_repr = target_repr.reshape(self.jumps, batch_size, -1)

        same_traj = self._same_traj_mask(not_done_seq)
        model_losses = normalized_bbf_mse(predicted_repr, target_repr)
        model_loss = (model_losses.mean(dim=0) * same_traj).mean()

        t0_loss = torch.tensor(0.0, device=self.device)
        if self.t0_spr_loss_weight > 0.0:
            online_t0 = self._project_online(current_latent, predict=True)
            with torch.no_grad():
                target_t0 = self._project_target(self._encode_target_conv(processed_obs_seq[0]))
            t0_loss = normalized_bbf_mse(online_t0, target_t0).mean()

        reward_loss = torch.tensor(0.0, device=self.device)
        if self.reward_predictor is not None and predicted_rewards:
            predicted_rewards = torch.stack(predicted_rewards, dim=0)
            future_mask = torch.cumprod(not_done_seq.squeeze(-1), dim=0)
            reward_losses = F.mse_loss(predicted_rewards, reward_seq, reduction="none").squeeze(-1)
            reward_loss = (reward_losses * future_mask).sum() / future_mask.sum().clamp_min(1.0)

        return t0_loss, model_loss, reward_loss

    def _update_momentum_targets(self):
        soft_update_params(self.critic.encoder, self.target_encoder, self.momentum_tau)
        soft_update_params(self.online_projection, self.target_projection, self.momentum_tau)

    def _restore_optimizer_state(self, old_state, preserved_params):
        for param in preserved_params:
            if param in old_state:
                self.critic_optimizer.state[param] = copy.deepcopy(old_state[param])

    def _make_random_encoder(self):
        return type(self.critic.encoder)(
            self.obs_shape,
            self.encoder_feature_dim,
            self.num_layers,
            self.num_filters,
            output_logits=True,
        ).to(self.device)

    def _ema_reset_module(self, module, random_module, alpha):
        for param, random_param in zip(module.parameters(), random_module.parameters()):
            param.data.copy_(alpha * param.data + (1.0 - alpha) * random_param.data)

    def _ema_reset_encoder_backbone(self, encoder, random_encoder, alpha):
        self._ema_reset_module(encoder.impala, random_encoder.impala, alpha)

    def _full_reset_module(self, module, random_module):
        module.load_state_dict(random_module.state_dict())

    def hard_reset(self, logger=None, step=None):
        old_optimizer_state = {
            param: copy.deepcopy(state)
            for param, state in self.critic_optimizer.state.items()
        }

        random_encoder = self._make_random_encoder()
        random_transition = self._build_transition_model().to(self.device)
        random_projection = self._build_projection_head().to(self.device)
        random_prediction = self._build_prediction_head().to(self.device)
        random_reward_predictor = (
            self._build_reward_predictor().to(self.device) if self.reward_predictor is not None else None
        )

        self._ema_reset_encoder_backbone(self.critic.encoder, random_encoder, self.bbf_reset_alpha)
        self.critic_target.encoder.load_state_dict(self.critic.encoder.state_dict())
        self._ema_reset_module(self.transition_model, random_transition, self.bbf_reset_alpha)
        self._full_reset_module(self.online_projection, random_projection)
        self._full_reset_module(self.online_prediction, random_prediction)
        if self.reward_predictor is not None and random_reward_predictor is not None:
            self._full_reset_module(self.reward_predictor, random_reward_predictor)

        self._ema_reset_encoder_backbone(self.target_encoder, random_encoder, self.bbf_reset_alpha)
        self._full_reset_module(self.target_projection, random_projection)

        extra_params = [
            self.transition_model.parameters(),
            self.online_projection.parameters(),
            self.online_prediction.parameters(),
        ]
        if self.reward_predictor is not None:
            extra_params.append(self.reward_predictor.parameters())
        self._rebuild_critic_optimizer(*extra_params)
        preserved_params = list(self.critic.parameters()) + list(self.transition_model.parameters())
        self._restore_optimizer_state(old_optimizer_state, preserved_params)

        if self.seed is not None:
            set_seed_everywhere(self.seed)

        self.grad_step = 0

        if logger is not None and step is not None:
            logger.log("train_bbf_sac/hard_reset", 1.0, step)

    def update_critic(
        self,
        obs,
        action,
        reward,
        next_obs,
        not_done,
        logger,
        step,
        bbf_obs_seq=None,
        bbf_action_seq=None,
        bbf_reward_seq=None,
        bbf_not_done_seq=None,
    ):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, policy_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
            target_q = reward + (not_done * self.discount * target_v)

        current_q1, current_q2 = self.critic(obs, action, detach_encoder=self.detach_encoder)
        q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        total_loss = q_loss

        t0_loss = torch.tensor(0.0, device=self.device)
        model_loss = torch.tensor(0.0, device=self.device)
        reward_prediction_loss = torch.tensor(0.0, device=self.device)
        if self.spr_enabled:
            t0_loss, model_loss, reward_prediction_loss = self._compute_bbf_losses(
                bbf_obs_seq,
                bbf_action_seq,
                bbf_reward_seq,
                bbf_not_done_seq,
            )
            total_loss = total_loss + self.t0_spr_loss_weight * t0_loss
            total_loss = total_loss + self.model_spr_weight * model_loss
            total_loss = total_loss + self.reward_loss_weight * reward_prediction_loss

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", total_loss, step)
            logger.log("train_critic/q_loss", q_loss, step)
            if self.spr_enabled:
                logger.log("train_bbf_sac/t0_loss", t0_loss, step)
                logger.log("train_bbf_sac/model_loss", model_loss, step)
                logger.log("train_bbf_sac/reward_loss", reward_prediction_loss, step)

        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.critic_optimizer.step()
        self._update_momentum_targets()
        self.critic.log(logger, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        log_step = step if env_step is None else env_step
        if self.encoder_type != "bbf_impala":
            raise ValueError("BBFSACAgent only supports BBF IMPALA pixel observations")

        obs_seq, action_seq, reward_seq, not_done_seq = replay_buffer.sample_sequence(self.jumps)
        processed_obs_seq = self._apply_bbf_preprocessing(obs_seq)

        obs = processed_obs_seq[0]
        action = action_seq[0]
        reward = reward_seq[0]
        next_obs = processed_obs_seq[1]
        not_done = not_done_seq[0]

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
            bbf_obs_seq=processed_obs_seq,
            bbf_action_seq=action_seq,
            bbf_reward_seq=reward_seq,
            bbf_not_done_seq=not_done_seq,
        )

        if step % self.actor_update_freq == 0:
            self.update_actor_and_alpha(obs, logger, log_step)

        if step % self.critic_target_update_freq == 0:
            soft_update_params(self.critic.Q1, self.critic_target.Q1, self.critic_tau)
            soft_update_params(self.critic.Q2, self.critic_target.Q2, self.critic_tau)
            soft_update_params(self.critic.encoder, self.critic_target.encoder, self.encoder_tau)
            self._after_target_update()

        self.grad_step += 1
        if self.reset_every > 0 and self.grad_step > 0 and self.grad_step % self.reset_every == 0:
            self.hard_reset(logger=logger, step=log_step)

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        torch.save(
            {
                "transition_model": self.transition_model.state_dict(),
                "online_projection": self.online_projection.state_dict(),
                "online_prediction": self.online_prediction.state_dict(),
                "reward_predictor": None if self.reward_predictor is None else self.reward_predictor.state_dict(),
                "target_encoder": self.target_encoder.state_dict(),
                "target_projection": self.target_projection.state_dict(),
            },
            os.path.join(model_dir, f"bbf_sac_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        bbf_state = torch.load(os.path.join(model_dir, f"bbf_sac_{step}.pt"))
        self.transition_model.load_state_dict(bbf_state["transition_model"])
        self.online_projection.load_state_dict(bbf_state["online_projection"])
        self.online_prediction.load_state_dict(bbf_state["online_prediction"])
        if self.reward_predictor is not None and bbf_state["reward_predictor"] is not None:
            self.reward_predictor.load_state_dict(bbf_state["reward_predictor"])
        self.target_encoder.load_state_dict(bbf_state["target_encoder"])
        self.target_projection.load_state_dict(bbf_state["target_projection"])
