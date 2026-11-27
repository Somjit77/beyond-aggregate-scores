import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from sslrl.agents.pixel_sac_agent import PixelSacAgent, build_aug_funcs, weight_init


def _off_diagonal(matrix):
    """Return the off-diagonal entries of a square matrix."""
    rows, cols = matrix.shape
    if rows != cols:
        raise ValueError("VICReg covariance matrix must be square")
    return matrix.flatten()[:-1].view(rows - 1, rows + 1)[:, 1:].flatten()


class VICRegProjector(nn.Module):
    """Small projection MLP used only by the auxiliary objective."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        self.apply(weight_init)

    def forward(self, latent):
        return self.net(latent)


class VICRegSACAgent(PixelSacAgent):
    """Pixel SAC with a VICReg representation-learning objective."""

    def __init__(
        self,
        *args,
        ssl_lambda=0.1,
        ssl_update_freq=1,
        ssl_warmup_steps=0,
        ssl_latent_dim=128,
        ssl_proj_dim=64,
        ssl_sim_coeff=25.0,
        ssl_std_coeff=25.0,
        ssl_cov_coeff=1.0,
        ssl_learning_rate=1e-3,
        ssl_grad_clip=10.0,
        ssl_data_augs="crop",
        **kwargs,
    ):
        self.ssl_lambda = float(ssl_lambda)
        self.ssl_update_freq = max(1, int(ssl_update_freq))
        self.ssl_warmup_steps = max(0, int(ssl_warmup_steps))
        self.ssl_sim_coeff = float(ssl_sim_coeff)
        self.ssl_std_coeff = float(ssl_std_coeff)
        self.ssl_cov_coeff = float(ssl_cov_coeff)
        self.ssl_grad_clip = ssl_grad_clip
        self.ssl_data_augs = ssl_data_augs
        self.ssl_projector = None

        super().__init__(*args, use_decoder=False, **kwargs)

        if self.encoder_type != "pixel":
            raise ValueError("VICRegSACAgent requires pixel observations")
        if ssl_latent_dim < 1 or ssl_proj_dim < 1:
            raise ValueError("SSL latent and projection dimensions must be positive")

        self.ssl_projector = VICRegProjector(
            self.critic.encoder.feature_dim,
            int(ssl_latent_dim),
            int(ssl_proj_dim),
        ).to(self.device)
        self.ssl_augs_funcs = build_aug_funcs(self.ssl_data_augs)
        self.ssl_optimizer = torch.optim.Adam(
            list(self.critic.encoder.parameters()) + list(self.ssl_projector.parameters()),
            lr=float(ssl_learning_rate),
        )
        self.train()

    def train(self, training=True):
        super().train(training)
        if self.ssl_projector is not None:
            self.ssl_projector.train(training)

    def compute_vicreg_loss(self, z1, z2):
        """Compute VICReg invariance, variance, and covariance terms."""
        if z1.shape != z2.shape:
            raise ValueError("VICReg views must have matching shapes")

        invariance_loss = F.mse_loss(z1, z2)
        std_z1 = torch.sqrt(z1.var(dim=0, unbiased=False) + 1e-4)
        std_z2 = torch.sqrt(z2.var(dim=0, unbiased=False) + 1e-4)
        variance_loss = 0.5 * (
            F.relu(1.0 - std_z1).mean() + F.relu(1.0 - std_z2).mean()
        )

        z1 = z1 - z1.mean(dim=0)
        z2 = z2 - z2.mean(dim=0)
        denominator = max(z1.shape[0] - 1, 1)
        covariance_z1 = z1.T @ z1 / denominator
        covariance_z2 = z2.T @ z2 / denominator
        feature_dim = max(z1.shape[1], 1)
        covariance_loss = (
            _off_diagonal(covariance_z1).pow(2).sum()
            + _off_diagonal(covariance_z2).pow(2).sum()
        ) / feature_dim

        total_loss = (
            self.ssl_sim_coeff * invariance_loss
            + self.ssl_std_coeff * variance_loss
            + self.ssl_cov_coeff * covariance_loss
        )
        return total_loss, invariance_loss, variance_loss, covariance_loss

    def _sample_ssl_views(self, replay_buffer):
        view1, _, _, _, _, indices = replay_buffer.sample_rad(
            self.ssl_augs_funcs,
            return_idxs=True,
        )
        view2, _, _, _, _ = replay_buffer.sample_rad(self.ssl_augs_funcs, idxs=indices)
        return view1, view2

    def _update_ssl(self, replay_buffer, logger, step):
        view1, view2 = self._sample_ssl_views(replay_buffer)
        z1 = self.ssl_projector(self.critic.encoder(view1, detach=False))
        z2 = self.ssl_projector(self.critic.encoder(view2, detach=False))
        ssl_loss, invariance, variance, covariance = self.compute_vicreg_loss(z1, z2)
        weighted_loss = self.ssl_lambda * ssl_loss

        self.ssl_optimizer.zero_grad()
        weighted_loss.backward()
        if self.ssl_grad_clip is not None and self.ssl_grad_clip > 0:
            grad_norm = clip_grad_norm_(
                list(self.critic.encoder.parameters()) + list(self.ssl_projector.parameters()),
                self.ssl_grad_clip,
            )
        else:
            grad_norm = torch.tensor(0.0, device=self.device)
        self.ssl_optimizer.step()

        if step % self.log_interval == 0:
            logger.log("train_vicreg/loss", ssl_loss, step)
            logger.log("train_vicreg/weighted_loss", weighted_loss, step)
            logger.log("train_vicreg/invariance_loss", invariance, step)
            logger.log("train_vicreg/variance_loss", variance, step)
            logger.log("train_vicreg/covariance_loss", covariance, step)
            logger.log("train_vicreg/grad_norm", grad_norm, step)

    def update(self, replay_buffer, logger, step, env_step=None):
        super().update(replay_buffer, logger, step, env_step=env_step)
        if (
            self.ssl_lambda > 0.0
            and step >= self.ssl_warmup_steps
            and step % self.ssl_update_freq == 0
        ):
            log_step = step if env_step is None else env_step
            self._update_ssl(replay_buffer, logger, log_step)

    def save(self, model_dir, step=None, env_step=None):
        super().save(model_dir, step=step, env_step=env_step)
        step = step if step is not None else env_step
        torch.save(
            {
                "projector": self.ssl_projector.state_dict(),
                "optimizer": self.ssl_optimizer.state_dict(),
            },
            os.path.join(model_dir, f"vicreg_sac_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        state = torch.load(
            os.path.join(model_dir, f"vicreg_sac_{step}.pt"),
            map_location=self.device,
        )
        self.ssl_projector.load_state_dict(state["projector"])
        self.ssl_optimizer.load_state_dict(state["optimizer"])
