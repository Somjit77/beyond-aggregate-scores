import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.agents.pixel_sac_agent import PixelSacAgent, weight_init


class RewardPredictor(nn.Module):
    """Predicts the scalar reward from the critic latent and action."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(weight_init)

    def forward(self, x):
        return self.trunk(x)


class RewardPredictionSACAgent(PixelSacAgent):
    """Pixel SAC with an auxiliary reward-prediction loss."""

    def __init__(self, *args, reward_pred_weight=1.0, **kwargs):
        self.reward_pred_weight = reward_pred_weight
        self.reward_prediction_enabled = False
        self.reward_predictor = None
        super().__init__(*args, use_decoder=False, **kwargs)

        self.reward_prediction_enabled = self.reward_pred_weight > 0.0
        if self.reward_prediction_enabled:
            action_dim = self.action_shape[0]
            self.reward_predictor = RewardPredictor(
                self.critic.encoder.feature_dim + action_dim,
                self.hidden_dim,
            ).to(self.device)
            self._rebuild_critic_optimizer(self.reward_predictor.parameters())

        self.train()

    def train(self, training=True):
        super().train(training)
        if self.reward_predictor is not None:
            self.reward_predictor.train(training)

    def update_critic(self, obs, action, reward, next_obs, not_done, logger, step):
        if not self.reward_prediction_enabled:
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

        predicted_reward = self.reward_predictor(torch.cat([latent, action], dim=-1))
        reward_loss = F.mse_loss(predicted_reward, reward)
        total_loss = q_loss + self.reward_pred_weight * reward_loss

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", total_loss, step)
            logger.log("train_critic/q_loss", q_loss, step)
            logger.log("train_reward_pred/loss", reward_loss, step)
            logger.log("train_reward_pred/pred_mean", predicted_reward.mean(), step)
            logger.log("train_reward_pred/target_mean", reward.mean(), step)

        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(logger, step)

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        if self.reward_prediction_enabled:
            torch.save(
                self.reward_predictor.state_dict(),
                os.path.join(model_dir, f"reward_predictor_{step}.pt"),
            )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        if self.reward_prediction_enabled:
            state = torch.load(os.path.join(model_dir, f"reward_predictor_{step}.pt"))
            self.reward_predictor.load_state_dict(state)
