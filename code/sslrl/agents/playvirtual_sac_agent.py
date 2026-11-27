from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import soft_update_params, weight_init
from sslrl.agents.spr_sac_agent import SPRDMCAgent
from sslrl.models.spr_dmc import MLPTransitionModel, maybe_no_grad, normalized_mse, renormalize


class BackwardMLPTransitionModel(nn.Module):
    """Predicts the previous latent from the current latent and action."""

    def __init__(
        self,
        latent_dim,
        action_dim,
        hidden_dim,
        hidden_layers=2,
        residual=False,
        renormalize_latents=True,
    ):
        super().__init__()
        layers = []
        input_dim = latent_dim + action_dim
        for _ in range(max(1, hidden_layers)):
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, latent_dim))
        self.network = nn.Sequential(*layers)
        self.residual = residual
        self.renormalize_latents = renormalize_latents
        self.apply(weight_init)

    def forward(self, latent, action):
        previous_latent = self.network(torch.cat([latent, action], dim=-1))
        if self.residual:
            previous_latent = previous_latent + latent
        previous_latent = F.relu(previous_latent)
        if self.renormalize_latents:
            previous_latent = renormalize(previous_latent, dim=-1)
        return previous_latent


class PlayVirtualSACAgent(SPRDMCAgent):
    """Pixel SAC with PlayVirtual-style prediction and cycle-consistency losses."""

    def __init__(
        self,
        *args,
        fp=True,
        bp=False,
        bp_mode="gt",
        real_cycle=False,
        virtual_cycle=True,
        fp_weight=1.0,
        bp_weight=0.0,
        rc_weight=0.0,
        vc_weight=1.0,
        cycle_step=None,
        aug_num=2.0,
        space="y",
        aug_type="random",
        warmup=50000,
        bp_warm=False,
        **kwargs,
    ):
        self.forward_predict = bool(fp)
        self.backward_predict = bool(bp)
        self.bp_mode = bp_mode
        self.real_cycle = bool(real_cycle)
        self.virtual_cycle = bool(virtual_cycle)
        self.base_fp_weight = float(fp_weight)
        self.base_bp_weight = float(bp_weight)
        self.rc_weight = float(rc_weight)
        self.vc_weight = float(vc_weight)
        self.requested_cycle_step = cycle_step
        self.aug_num = max(1, int(float(aug_num)))
        self.space = str(space)
        self.aug_type = str(aug_type)
        self.warmup = int(warmup)
        self.bp_warm = bool(bp_warm)
        self.backward_transition_model = None

        super().__init__(*args, **kwargs)

        if self.encoder_type != "pixel":
            raise ValueError("PlayVirtualSACAgent requires encoder_type='pixel'")
        if self.model_rl_weight != 0.0:
            raise NotImplementedError("model_rl_weight is not supported for playvirtual_sac")
        if self.space not in {"y", "ygrad", "spr", "z", "mse"}:
            raise ValueError(f"Unsupported PlayVirtual latent space '{self.space}'")
        if self.bp_mode not in {"gt", "detach", "esti", "hybrid", "hybriddetach"}:
            raise ValueError(f"Unsupported backward-prediction mode '{self.bp_mode}'")
        if self.aug_type not in {"random", "nonaug", "hybrid"}:
            raise ValueError(f"Unsupported virtual-cycle action mode '{self.aug_type}'")

        self.cycle_step = int(self.requested_cycle_step or self.jumps)
        if self.cycle_step < 1:
            raise ValueError("PlayVirtualSACAgent requires cycle_step >= 1")

        self.fp_weight = self.base_fp_weight * self.jumps
        self.bp_weight = self.base_bp_weight * self.jumps
        self.sequence_horizon = max(self.jumps, self.cycle_step)

        feature_dim = self.critic.encoder.feature_dim
        hidden_dim = max(self.hidden_dim, feature_dim)
        hidden_layers = max(1, self.dynamics_blocks + 1)
        self.backward_transition_model = BackwardMLPTransitionModel(
            feature_dim,
            self.action_shape[0],
            hidden_dim,
            hidden_layers=hidden_layers,
            residual=self.residual_tm,
            renormalize_latents=self.renormalize,
        ).to(self.device)

        extra_params = [
            self.transition_model.parameters(),
            self.backward_transition_model.parameters(),
            self.global_classifier.parameters(),
            self.global_final_classifier.parameters(),
        ]
        if not self.momentum_encoder and not self.shared_encoder:
            extra_params.append(self.target_encoder.parameters())
            if self.global_target_classifier is not self.global_classifier:
                extra_params.append(self.global_target_classifier.parameters())
        self._rebuild_critic_optimizer(*extra_params)

        self.playvirtual_enabled = any(
            (
                self.forward_predict and self.fp_weight > 0.0,
                self.backward_predict and self.bp_weight > 0.0,
                self.real_cycle and self.rc_weight > 0.0,
                self.virtual_cycle and self.vc_weight > 0.0,
                self.reward_loss_weight > 0.0,
            )
        )
        self.train()

    def train(self, training=True):
        super().train(training)
        if self.backward_transition_model is not None:
            self.backward_transition_model.train(training)

    def _target_latents(self, target_obs_seq):
        flat_obs = target_obs_seq.reshape(-1, *target_obs_seq.shape[-3:])
        with maybe_no_grad(self.momentum_encoder):
            target_latents = self._encode_target(flat_obs)
        return target_latents.view(*target_obs_seq.shape[:2], -1)

    def _project_online(self, latents):
        flat_latents = latents.reshape(-1, latents.shape[-1])
        projected = self.global_classifier(flat_latents)
        projected = self.global_final_classifier(projected)
        return projected.view(*latents.shape[:-1], -1)

    def _project_target(self, target_latents):
        flat_latents = target_latents.reshape(-1, target_latents.shape[-1])
        with maybe_no_grad(self.momentum_encoder):
            projected = self.global_target_classifier(flat_latents)
        return projected.view(*target_latents.shape[:-1], -1)

    def _latent_loss(self, predicted_latents, target_latents):
        if self.space in {"y", "ygrad", "spr"}:
            predictions = self._project_online(predicted_latents)
            targets = self._project_target(target_latents)
            return normalized_mse(predictions, targets)
        if self.space == "z":
            return normalized_mse(predicted_latents, target_latents.detach())
        if self.space == "mse":
            losses = F.mse_loss(predicted_latents, target_latents.detach(), reduction="none")
            return losses.mean(dim=-1)
        raise ValueError(f"Unsupported PlayVirtual latent space '{self.space}'")

    @staticmethod
    def _masked_mean(losses, masks):
        return (losses * masks).sum() / masks.sum().clamp_min(1.0)

    def _roll_forward(self, initial_latent, action_seq, steps):
        latents = [initial_latent]
        reward_predictions = []
        latent = initial_latent
        for step in range(steps):
            latent, reward_prediction = self.transition_model(latent, action_seq[step])
            latents.append(latent)
            reward_predictions.append(reward_prediction)
        return latents, reward_predictions

    def _roll_backward(self, initial_latent, action_seq):
        latents = [initial_latent]
        latent = initial_latent
        for step in reversed(range(action_seq.shape[0])):
            latent = self.backward_transition_model(latent, action_seq[step])
            latents.append(latent)
        latents.reverse()
        return latents

    def _initial_backward_latent(self, augmented_obs, forward_latents):
        mode = self.bp_mode
        if mode == "esti":
            return forward_latents[-1]
        if mode == "hybrid" and torch.rand((), device=self.device) > 0.5:
            return forward_latents[-1]
        if mode == "hybriddetach":
            with torch.no_grad():
                if torch.rand((), device=self.device) > 0.5:
                    return forward_latents[-1].detach()
                return self._encode_online(augmented_obs[self.jumps]).detach()
        if mode == "detach":
            with torch.no_grad():
                return self._encode_online(augmented_obs[self.jumps]).detach()
        return self._encode_online(augmented_obs[self.jumps])

    def _cycle_loss(self, start_latent, target_latent, action_seq):
        latent = start_latent
        actions = []
        for step in range(self.cycle_step):
            latent, _ = self.transition_model(latent, action_seq[step])
            actions.append(action_seq[step])
        for action in reversed(actions):
            latent = self.backward_transition_model(latent, action)
        return self._latent_loss(latent, target_latent).mean()

    def _sample_virtual_actions(self, action_seq, batch_size, device):
        action_dim = self.action_shape[0]
        actions = []
        for step in range(self.cycle_step):
            if self.aug_type == "random":
                step_actions = torch.empty(
                    self.aug_num,
                    batch_size,
                    action_dim,
                    device=device,
                ).uniform_(-1.0, 1.0)
            elif self.aug_type == "nonaug":
                step_actions = action_seq[step].unsqueeze(0).expand(self.aug_num, -1, -1)
            elif self.aug_type == "hybrid":
                real_action = action_seq[step].unsqueeze(0)
                if self.aug_num == 1:
                    step_actions = real_action
                else:
                    random_actions = torch.empty(
                        self.aug_num - 1,
                        batch_size,
                        action_dim,
                        device=device,
                    ).uniform_(-1.0, 1.0)
                    step_actions = torch.cat([real_action, random_actions], dim=0)
            else:
                raise ValueError(f"Unsupported virtual-cycle action mode '{self.aug_type}'")
            actions.append(step_actions.reshape(self.aug_num * batch_size, action_dim).detach())
        return actions

    def _virtual_cycle_loss(self, initial_latent, target_latent, action_seq):
        batch_size = initial_latent.shape[0]
        expanded_latent = initial_latent.unsqueeze(0).expand(self.aug_num, -1, -1)
        expanded_latent = expanded_latent.reshape(self.aug_num * batch_size, -1)
        expanded_target = target_latent.unsqueeze(0).expand(self.aug_num, -1, -1)
        expanded_target = expanded_target.reshape(self.aug_num * batch_size, -1)

        latent = expanded_latent
        actions = self._sample_virtual_actions(action_seq, batch_size, initial_latent.device)
        for action in actions:
            latent, _ = self.transition_model(latent, action)
        for action in reversed(actions):
            latent = self.backward_transition_model(latent, action)

        losses = self._latent_loss(latent, expanded_target)
        return losses.view(self.aug_num, batch_size).mean(dim=0).mean()

    def _current_playvirtual_weights(self, step):
        if self.warmup > 0 and step < self.warmup:
            warm_weight = torch.exp(
                torch.tensor(
                    -5.0 * ((1.0 - float(step + 1) / float(self.warmup)) ** 2),
                    device=self.device,
                )
            ).item()
            vc_weight = self.vc_weight * warm_weight
            bp_weight = self.bp_weight * (1.0 - warm_weight) if self.bp_warm else self.bp_weight
        else:
            vc_weight = self.vc_weight
            bp_weight = 0.0 if self.bp_warm else self.bp_weight
        return {
            "fp": self.fp_weight,
            "bp": bp_weight,
            "real_cycle": self.rc_weight,
            "virtual_cycle": vc_weight,
            "reward": self.reward_loss_weight,
        }

    def _compute_playvirtual_losses(self, obs_seq, action_seq, reward_seq, not_done_seq):
        prediction_obs_seq = obs_seq[: self.jumps + 1]
        prediction_action_seq = action_seq[: self.jumps]
        prediction_reward_seq = reward_seq[: self.jumps]
        prediction_not_done_seq = not_done_seq[: self.jumps]

        augmented_obs = self._apply_spr_augmentation(prediction_obs_seq, augment=True)
        target_obs = self._apply_spr_augmentation(
            prediction_obs_seq,
            augment=bool(self.target_augmentation),
        )

        latent0 = self._encode_online(augmented_obs[0])
        target_latents = self._target_latents(target_obs)
        masks = self._sequence_masks(prediction_not_done_seq)

        zero = torch.tensor(0.0, device=self.device)
        forward_loss = zero
        backward_loss = zero
        reward_loss = zero
        real_cycle_loss = zero
        virtual_cycle_loss = zero

        needs_forward_rollout = (
            self.forward_predict
            or self.reward_loss_weight > 0.0
            or self.backward_predict
            or self.real_cycle
        )
        if needs_forward_rollout:
            forward_latents, reward_predictions = self._roll_forward(
                latent0,
                prediction_action_seq,
                self.jumps,
            )
        else:
            forward_latents, reward_predictions = [latent0], []

        if self.forward_predict:
            predicted_latents = torch.stack(forward_latents, dim=0)
            forward_losses = self._latent_loss(predicted_latents, target_latents)
            forward_loss = self._masked_mean(forward_losses[1:], masks[1:])

        if self.reward_loss_weight > 0.0 and reward_predictions:
            predicted_rewards = torch.stack(reward_predictions, dim=0)
            reward_losses = F.mse_loss(
                predicted_rewards,
                prediction_reward_seq,
                reduction="none",
            ).mean(dim=-1)
            reward_loss = self._masked_mean(reward_losses, masks[1:])

        if self.backward_predict:
            start_latent = self._initial_backward_latent(augmented_obs, forward_latents)
            backward_latents = self._roll_backward(start_latent, prediction_action_seq)
            backward_latents = torch.stack(backward_latents, dim=0)
            backward_losses = self._latent_loss(backward_latents, target_latents)
            backward_loss = self._masked_mean(backward_losses[:-1], masks[:-1])

        if self.real_cycle:
            real_cycle_loss = self._cycle_loss(
                latent0,
                target_latents[0],
                action_seq[: self.cycle_step],
            )

        if self.virtual_cycle:
            virtual_cycle_loss = self._virtual_cycle_loss(
                latent0,
                target_latents[0],
                action_seq[: self.cycle_step],
            )

        return {
            "forward": forward_loss,
            "backward": backward_loss,
            "reward": reward_loss,
            "real_cycle": real_cycle_loss,
            "virtual_cycle": virtual_cycle_loss,
        }

    def update_critic(
        self,
        obs,
        action,
        reward,
        next_obs,
        not_done,
        logger,
        step,
        pv_obs_seq=None,
        pv_action_seq=None,
        pv_reward_seq=None,
        pv_not_done_seq=None,
        log_step=None,
    ):
        log_step = step if log_step is None else log_step
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, policy_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
            target_q = reward + (not_done * self.discount * target_v)

        current_q1, current_q2 = self.critic(obs, action, detach_encoder=self.detach_encoder)
        q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        total_loss = q_loss

        pv_losses = {
            "forward": torch.tensor(0.0, device=self.device),
            "backward": torch.tensor(0.0, device=self.device),
            "reward": torch.tensor(0.0, device=self.device),
            "real_cycle": torch.tensor(0.0, device=self.device),
            "virtual_cycle": torch.tensor(0.0, device=self.device),
        }
        weights = self._current_playvirtual_weights(step)
        if self.playvirtual_enabled:
            pv_losses = self._compute_playvirtual_losses(
                pv_obs_seq,
                pv_action_seq,
                pv_reward_seq,
                pv_not_done_seq,
            )
            total_loss = total_loss + weights["fp"] * pv_losses["forward"]
            total_loss = total_loss + weights["bp"] * pv_losses["backward"]
            total_loss = total_loss + weights["reward"] * pv_losses["reward"]
            total_loss = total_loss + weights["real_cycle"] * pv_losses["real_cycle"]
            total_loss = total_loss + weights["virtual_cycle"] * pv_losses["virtual_cycle"]

        if log_step % self.log_interval == 0:
            logger.log("train_critic/loss", total_loss, log_step)
            logger.log("train_critic/q_loss", q_loss, log_step)
            if self.playvirtual_enabled:
                logger.log("train_playvirtual_sac/forward_loss", pv_losses["forward"], log_step)
                logger.log("train_playvirtual_sac/backward_loss", pv_losses["backward"], log_step)
                logger.log("train_playvirtual_sac/reward_loss", pv_losses["reward"], log_step)
                logger.log("train_playvirtual_sac/real_cycle_loss", pv_losses["real_cycle"], log_step)
                logger.log("train_playvirtual_sac/virtual_cycle_loss", pv_losses["virtual_cycle"], log_step)
                logger.log("train_playvirtual_sac/bp_weight", weights["bp"], log_step)
                logger.log("train_playvirtual_sac/vc_weight", weights["virtual_cycle"], log_step)

        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.critic_optimizer.step()
        self._update_momentum_targets()
        self.critic.log(logger, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        log_step = step if env_step is None else env_step
        if self.encoder_type != "pixel":
            raise ValueError("PlayVirtualSACAgent only supports pixel observations")

        pv_obs_seq, pv_action_seq, pv_reward_seq, pv_not_done_seq, idxs = replay_buffer.sample_sequence(
            self.sequence_horizon,
            return_idxs=True,
        )
        obs, action, reward, next_obs, not_done = replay_buffer.sample_rad(
            self.augs_funcs,
            idxs=idxs,
        )

        if log_step % self.log_interval == 0:
            logger.log("train/batch_reward", reward.mean(), log_step)

        self.update_critic(
            obs,
            action,
            reward,
            next_obs,
            not_done,
            logger,
            step,
            pv_obs_seq=pv_obs_seq,
            pv_action_seq=pv_action_seq,
            pv_reward_seq=pv_reward_seq,
            pv_not_done_seq=pv_not_done_seq,
            log_step=log_step,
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
                "backward_transition_model": self.backward_transition_model.state_dict(),
            },
            os.path.join(model_dir, f"playvirtual_sac_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        state = torch.load(os.path.join(model_dir, f"playvirtual_sac_{step}.pt"))
        self.backward_transition_model.load_state_dict(state["backward_transition_model"])
