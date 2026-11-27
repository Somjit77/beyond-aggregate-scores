import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.models.encoder import make_encoder
from sslrl.models.model_utils import center_crop_image
from sslrl.utils.logger import Logger
import sslrl.utils.data_augmentations as rad


LOG_FREQ = 10000


def _compute_out_dim(input_size: int, num_layers: int) -> int:
    """Mirror encoder conv geometry for arbitrary square inputs."""
    size = input_size
    size = (size - 3) // 2 + 1
    for _ in range(num_layers - 1):
        size = (size - 3) // 1 + 1
    return size


def gaussian_logprob(noise, log_std):
    """Compute Gaussian log probability."""
    residual = (-0.5 * noise.pow(2) - log_std).sum(-1, keepdim=True)
    return residual - 0.5 * np.log(2 * np.pi) * noise.size(-1)


def squash(mu, pi, log_pi):
    """Apply the tanh squashing correction used in SAC."""
    mu = torch.tanh(mu)
    if pi is not None:
        pi = torch.tanh(pi)
    if log_pi is not None:
        log_pi -= torch.log(F.relu(1 - pi.pow(2)) + 1e-6).sum(-1, keepdim=True)
    return mu, pi, log_pi


def weight_init(module):
    """Custom weight init for linear and convolution layers."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight.data)
        module.bias.data.fill_(0.0)
    elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        assert module.weight.size(2) == module.weight.size(3)
        module.weight.data.fill_(0.0)
        module.bias.data.fill_(0.0)
        mid = module.weight.size(2) // 2
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(module.weight.data[:, :, mid, mid], gain)


def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)


class PixelDecoder(nn.Module):
    """Lightweight decoder used for SAC-AE reconstruction loss."""

    def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32):
        super().__init__()
        assert len(obs_shape) == 3
        self.num_layers = num_layers
        self.num_filters = num_filters
        self.out_dim = _compute_out_dim(obs_shape[-1], num_layers)

        self.fc = nn.Linear(feature_dim, num_filters * self.out_dim * self.out_dim)
        self.deconvs = nn.ModuleList()
        for _ in range(self.num_layers - 1):
            self.deconvs.append(nn.ConvTranspose2d(num_filters, num_filters, 3, stride=1))
        self.deconvs.append(
            nn.ConvTranspose2d(num_filters, obs_shape[0], 3, stride=2, output_padding=1)
        )
        self.apply(weight_init)

    def forward(self, h):
        h = self.fc(h)
        h = h.view(h.size(0), self.num_filters, self.out_dim, self.out_dim)
        h = F.relu(h)
        for deconv in self.deconvs[:-1]:
            h = F.relu(deconv(h))
        return torch.sigmoid(self.deconvs[-1](h))


class Actor(nn.Module):
    """MLP actor network for pixel SAC."""

    def __init__(
        self,
        obs_shape,
        action_shape,
        hidden_dim,
        encoder_type,
        encoder_feature_dim,
        log_std_min,
        log_std_max,
        num_layers,
        num_filters,
    ):
        super().__init__()

        self.encoder = make_encoder(
            encoder_type, obs_shape, encoder_feature_dim, num_layers, num_filters, output_logits=True
        )
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.trunk = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * action_shape[0]),
        )
        self.outputs = dict()
        self.apply(weight_init)

    def forward(self, obs, compute_pi=True, compute_log_pi=True, detach_encoder=False):
        obs = self.encoder(obs, detach=detach_encoder)
        mu, log_std = self.trunk(obs).chunk(2, dim=-1)

        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        self.outputs["mu"] = mu
        self.outputs["std"] = log_std.exp()

        if compute_pi:
            std = log_std.exp()
            noise = torch.randn_like(mu)
            pi = mu + noise * std
        else:
            pi = None

        if compute_log_pi:
            log_pi = gaussian_logprob(noise, log_std)
        else:
            log_pi = None

        mu, pi, log_pi = squash(mu, pi, log_pi)
        return mu, pi, log_pi, log_std

    def log(self, logger, step, log_freq=LOG_FREQ):
        if step % log_freq != 0:
            return
        for key, value in self.outputs.items():
            logger.log_histogram(f"train_actor/{key}_hist", value, step)
        logger.log_param("train_actor/fc1", self.trunk[0], step)
        logger.log_param("train_actor/fc2", self.trunk[2], step)
        logger.log_param("train_actor/fc3", self.trunk[4], step)


class QFunction(nn.Module):
    """MLP for a single Q-function."""

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)
        return self.trunk(torch.cat([obs, action], dim=1))


class Critic(nn.Module):
    """Double-Q critic with a shared pixel encoder."""

    def __init__(
        self,
        obs_shape,
        action_shape,
        hidden_dim,
        encoder_type,
        encoder_feature_dim,
        num_layers,
        num_filters,
    ):
        super().__init__()
        self.encoder = make_encoder(
            encoder_type, obs_shape, encoder_feature_dim, num_layers, num_filters, output_logits=True
        )
        self.Q1 = QFunction(self.encoder.feature_dim, action_shape[0], hidden_dim)
        self.Q2 = QFunction(self.encoder.feature_dim, action_shape[0], hidden_dim)
        self.outputs = dict()
        self.apply(weight_init)

    def forward(self, obs, action, detach_encoder=False):
        obs = self.encoder(obs, detach=detach_encoder)
        q1 = self.Q1(obs, action)
        q2 = self.Q2(obs, action)
        self.outputs["q1"] = q1
        self.outputs["q2"] = q2
        return q1, q2

    def log(self, logger, step, log_freq=LOG_FREQ):
        if step % log_freq != 0:
            return
        self.encoder.log(logger, step, log_freq)
        for key, value in self.outputs.items():
            logger.log_histogram(f"train_critic/{key}_hist", value, step)
        for idx in range(3):
            logger.log_param(f"train_critic/q1_fc{idx}", self.Q1.trunk[idx * 2], step)
            logger.log_param(f"train_critic/q2_fc{idx}", self.Q2.trunk[idx * 2], step)


AUG_TO_FUNC = {
    "crop": rad.random_crop,
    "shift": rad.random_shift,
    "grayscale": rad.random_grayscale,
    "cutout": rad.random_cutout,
    "cutout_color": rad.random_cutout_color,
    "flip": rad.random_flip,
    "rotate": rad.random_rotation,
    "rand_conv": rad.random_convolution,
    "color_jitter": rad.random_color_jitter,
    "translate": rad.random_translate,
    "no_aug": rad.no_aug,
    "identity": rad.no_aug,
}


def parse_aug_names(aug_spec):
    if isinstance(aug_spec, str):
        return [name for name in aug_spec.replace(",", "-").split("-") if name]
    if aug_spec:
        return list(aug_spec)
    return []


def build_aug_funcs(aug_spec, aug_to_func=None):
    aug_to_func = aug_to_func or AUG_TO_FUNC
    aug_funcs = {}
    aug_names = parse_aug_names(aug_spec) or ["no_aug"]
    for aug_name in aug_names:
        if aug_name not in aug_to_func:
            raise ValueError(f"Invalid data augmentation '{aug_name}'")
        aug_funcs[aug_name] = aug_to_func[aug_name]
    return aug_funcs


class PixelSacAgent(object):
    """Shared pixel-SAC implementation for DMC image agents."""

    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        pre_transform_image_size=None,
        hidden_dim=256,
        discount=0.99,
        init_temperature=0.01,
        alpha_lr=1e-3,
        alpha_beta=0.9,
        actor_lr=1e-3,
        actor_beta=0.9,
        actor_log_std_min=-10,
        actor_log_std_max=2,
        actor_update_freq=2,
        critic_lr=1e-3,
        critic_beta=0.9,
        critic_tau=0.005,
        critic_target_update_freq=2,
        encoder_type="pixel",
        encoder_feature_dim=50,
        encoder_lr=1e-3,
        encoder_tau=0.005,
        num_layers=4,
        num_filters=32,
        log_interval=10000,
        detach_encoder=False,
        latent_dim=128,
        data_augs="",
        use_decoder=False,
        decoder_lr=1e-3,
        decoder_update_every_n_train_steps=1,
        decoder_latent_lambda=1e-6,
        decoder_weight_lambda=1e-7,
    ):
        self.obs_shape = obs_shape
        self.action_shape = action_shape
        self.device = device
        self.discount = discount
        self.critic_tau = critic_tau
        self.encoder_tau = encoder_tau
        self.actor_update_freq = actor_update_freq
        self.critic_target_update_freq = critic_target_update_freq
        self.log_interval = log_interval
        self.image_size = obs_shape[-1]
        self.pre_image_size = pre_transform_image_size or self.image_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.detach_encoder = detach_encoder
        self.encoder_type = encoder_type
        self.encoder_feature_dim = encoder_feature_dim
        self.num_layers = num_layers
        self.num_filters = num_filters
        self.data_augs = data_augs
        self.use_decoder = use_decoder
        self.decoder_latent_lambda = decoder_latent_lambda
        self.decoder_weight_lambda = decoder_weight_lambda
        self.decoder_update_freq = decoder_update_every_n_train_steps
        self.augs_funcs = build_aug_funcs(self.data_augs)

        self.actor = Actor(
            obs_shape,
            action_shape,
            hidden_dim,
            encoder_type,
            encoder_feature_dim,
            actor_log_std_min,
            actor_log_std_max,
            num_layers,
            num_filters,
        ).to(device)
        self.critic = Critic(
            obs_shape,
            action_shape,
            hidden_dim,
            encoder_type,
            encoder_feature_dim,
            num_layers,
            num_filters,
        ).to(device)
        self.critic_target = Critic(
            obs_shape,
            action_shape,
            hidden_dim,
            encoder_type,
            encoder_feature_dim,
            num_layers,
            num_filters,
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor.encoder.copy_conv_weights_from(self.critic.encoder)

        if self.use_decoder:
            self.decoder = PixelDecoder(
                obs_shape, encoder_feature_dim, num_layers=num_layers, num_filters=num_filters
            ).to(device)
            self.decoder_optimizer = torch.optim.Adam(self.decoder.parameters(), lr=decoder_lr)
        else:
            self.decoder = None
            self.decoder_optimizer = None

        self.log_alpha = torch.tensor(np.log(init_temperature)).to(device)
        self.log_alpha.requires_grad = True
        self.target_entropy = -np.prod(action_shape)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, betas=(actor_beta, 0.999)
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, betas=(critic_beta, 0.999)
        )
        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=alpha_lr, betas=(alpha_beta, 0.999)
        )

        self.train()
        self.critic_target.train()

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)
        if self.decoder is not None:
            self.decoder.train(training)

    def _rebuild_critic_optimizer(self, *extra_parameter_groups):
        critic_group = self.critic_optimizer.param_groups[0]
        critic_parameters = list(self.critic.parameters())
        for param_group in extra_parameter_groups:
            critic_parameters.extend(list(param_group))
        self.critic_optimizer = torch.optim.Adam(
            critic_parameters,
            lr=critic_group["lr"],
            betas=critic_group["betas"],
        )

    def select_action(self, obs):
        if obs.shape[-1] != self.image_size:
            obs = center_crop_image(obs, self.image_size)
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
            mu, _, _, _ = self.actor(obs, compute_pi=False, compute_log_pi=False)
            return mu.cpu().data.numpy().flatten()

    def sample_action(self, obs):
        if obs.shape[-1] != self.image_size:
            obs = center_crop_image(obs, self.image_size)
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
            _, pi, _, _ = self.actor(obs, compute_log_pi=False)
            return pi.cpu().data.numpy().flatten()

    def update_critic(self, obs, action, reward, next_obs, not_done, logger, step):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, policy_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * log_pi
            target_q = reward + (not_done * self.discount * target_v)

        current_q1, current_q2 = self.critic(obs, action, detach_encoder=self.detach_encoder)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        if step % self.log_interval == 0:
            logger.log("train_critic/loss", critic_loss, step)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(logger, step)

    def update_actor_and_alpha(self, obs, logger, step):
        _, pi, log_pi, log_std = self.actor(obs, detach_encoder=True)
        actor_q1, actor_q2 = self.critic(obs, pi, detach_encoder=True)
        actor_q = torch.min(actor_q1, actor_q2)
        actor_loss = (self.alpha.detach() * log_pi - actor_q).mean()

        if step % self.log_interval == 0:
            logger.log("train_actor/loss", actor_loss, step)
            logger.log("train_actor/target_entropy", self.target_entropy, step)

        entropy = 0.5 * log_std.shape[1] * (1.0 + np.log(2 * np.pi)) + log_std.sum(dim=-1)
        if step % self.log_interval == 0:
            logger.log("train_actor/entropy", entropy.mean(), step)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.actor.log(logger, step)

        self.log_alpha_optimizer.zero_grad()
        alpha_loss = (self.alpha * (-log_pi - self.target_entropy).detach()).mean()
        if step % self.log_interval == 0:
            logger.log("train_alpha/loss", alpha_loss, step)
            logger.log("train_alpha/value", self.alpha, step)
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

    def _after_target_update(self):
        """Hook for subclasses that keep extra target networks."""

    def update(self, replay_buffer, logger, step, env_step=None):
        log_step = step if env_step is None else env_step
        if self.encoder_type == "pixel":
            obs, action, reward, next_obs, not_done = replay_buffer.sample_rad(self.augs_funcs)
        else:
            obs, action, reward, next_obs, not_done = replay_buffer.sample_proprio()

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

        if self.use_decoder and step % self.decoder_update_freq == 0:
            self.update_decoder(obs, logger, log_step)

    def update_decoder(self, obs, logger, step):
        if self.decoder is None:
            return

        latent = self.critic.encoder(obs, detach=False)
        rec_obs = self.decoder(latent)
        target_obs = torch.clamp(obs / 255.0, 0.0, 1.0)
        recon_loss = F.mse_loss(rec_obs, target_obs)
        latent_loss = self.decoder_latent_lambda * latent.pow(2).mean()
        weight_reg = torch.tensor(0.0, device=self.device)
        if self.decoder_weight_lambda > 0:
            weight_reg = sum(param.pow(2).sum() for param in self.decoder.parameters())
            weight_reg = self.decoder_weight_lambda * weight_reg
        decoder_loss = recon_loss + latent_loss + weight_reg

        self.decoder_optimizer.zero_grad()
        decoder_loss.backward()
        self.decoder_optimizer.step()

        if step % self.log_interval == 0:
            logger.log("train_decoder/recon_loss", recon_loss, step)
            logger.log("train_decoder/latent_loss", latent_loss, step)
            if self.decoder_weight_lambda > 0:
                logger.log("train_decoder/weight_reg", weight_reg, step)
            logger.log("train_decoder/total_loss", decoder_loss, step)

    def save(self, model_dir, step=None, env_step=None):
        step = step if step is not None else env_step
        if step is None:
            raise ValueError("A step or env_step value is required when saving the agent")
        torch.save(self.actor.state_dict(), os.path.join(model_dir, f"actor_{step}.pt"))
        torch.save(self.critic.state_dict(), os.path.join(model_dir, f"critic_{step}.pt"))

    def load(self, model_dir, step):
        self.actor.load_state_dict(torch.load(os.path.join(model_dir, f"actor_{step}.pt")))
        self.critic.load_state_dict(torch.load(os.path.join(model_dir, f"critic_{step}.pt")))
