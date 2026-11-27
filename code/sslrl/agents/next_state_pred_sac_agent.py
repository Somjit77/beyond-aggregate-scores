import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import PixelDecoder, PixelSacAgent, weight_init


class TransitionModel(nn.Module):
    """Predicts the next latent from the current latent and action."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.apply(weight_init)

    def forward(self, x):
        return self.trunk(x)


class NextStatePredictionSACAgent(PixelSacAgent):
    """Pixel SAC with an auxiliary next-observation prediction loss."""

    def __init__(
        self,
        *args,
        next_state_pred_weight=1.0,
        next_state_pred_latent_lambda=1e-6,
        next_state_pred_weight_lambda=1e-7,
        **kwargs,
    ):
        self.next_state_pred_weight = next_state_pred_weight
        self.next_state_pred_latent_lambda = next_state_pred_latent_lambda
        self.next_state_pred_weight_lambda = next_state_pred_weight_lambda
        self.next_state_prediction_enabled = False
        self.transition_model = None
        self.next_state_decoder = None
        super().__init__(*args, use_decoder=False, **kwargs)

        self.next_state_prediction_enabled = self.next_state_pred_weight > 0.0
        if self.next_state_prediction_enabled:
            action_dim = self.action_shape[0]
            feature_dim = self.critic.encoder.feature_dim
            self.transition_model = TransitionModel(
                feature_dim + action_dim,
                self.hidden_dim,
                feature_dim,
            ).to(self.device)
            self.next_state_decoder = PixelDecoder(
                self.obs_shape,
                self.encoder_feature_dim,
                num_layers=self.num_layers,
                num_filters=self.num_filters,
            ).to(self.device)
            self._rebuild_critic_optimizer(
                self.transition_model.parameters(),
                self.next_state_decoder.parameters(),
            )

        self.train()

    def train(self, training=True):
        super().train(training)
        if self.transition_model is not None:
            self.transition_model.train(training)
        if self.next_state_decoder is not None:
            self.next_state_decoder.train(training)

    def update_critic(self, obs, action, reward, next_obs, not_done, logger, step):
        if not self.next_state_prediction_enabled:
            return super().update_critic(obs, action, reward, next_obs, not_done, logger, step)

        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, policy_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
            target_q = reward + (not_done * self.discount * target_v)

        latent = self.critic.encoder(obs, detach=self.detach_encoder)
        current_q1 = self.critic.Q1(latent, action)
        current_q2 = self.critic.Q2(latent, action)
        self.critic.outputs["q1"] = current_q1
        self.critic.outputs["q2"] = current_q2
        q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        predicted_next_latent = self.transition_model(torch.cat([latent, action], dim=-1))
        predicted_next_obs = self.next_state_decoder(predicted_next_latent)
        target_next_obs = torch.clamp(next_obs / 255.0, 0.0, 1.0)

        recon_loss = F.mse_loss(predicted_next_obs, target_next_obs)
        latent_loss = self.next_state_pred_latent_lambda * predicted_next_latent.pow(2).mean()
        weight_reg = torch.tensor(0.0, device=self.device)
        if self.next_state_pred_weight_lambda > 0:
            weight_reg = sum(param.pow(2).sum() for param in self.transition_model.parameters())
            weight_reg = weight_reg + sum(param.pow(2).sum() for param in self.next_state_decoder.parameters())
            weight_reg = self.next_state_pred_weight_lambda * weight_reg

        prediction_loss = recon_loss + latent_loss + weight_reg
        total_loss = q_loss + self.next_state_pred_weight * prediction_loss

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", total_loss, step)
            logger.log("train_critic/q_loss", q_loss, step)
            logger.log("train_next_state/recon_loss", recon_loss, step)
            logger.log("train_next_state/latent_loss", latent_loss, step)
            if self.next_state_pred_weight_lambda > 0:
                logger.log("train_next_state/weight_reg", weight_reg, step)
            logger.log("train_next_state/total_loss", prediction_loss, step)

        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(logger, step)

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        if self.next_state_prediction_enabled:
            torch.save(
                {
                    "transition_model": self.transition_model.state_dict(),
                    "next_state_decoder": self.next_state_decoder.state_dict(),
                },
                os.path.join(model_dir, f"next_state_predictor_{step}.pt"),
            )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        if self.next_state_prediction_enabled:
            state = torch.load(os.path.join(model_dir, f"next_state_predictor_{step}.pt"))
            self.transition_model.load_state_dict(state["transition_model"])
            self.next_state_decoder.load_state_dict(state["next_state_decoder"])
