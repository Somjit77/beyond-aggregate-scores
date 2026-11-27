import os

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

from sslrl.agents.pixel_sac_agent import PixelSacAgent, build_aug_funcs, weight_init


def _off_diagonal(matrix):
    """Return the off-diagonal entries of a square matrix."""
    rows, cols = matrix.shape
    if rows != cols:
        raise ValueError("Barlow Twins cross-correlation matrix must be square")
    return matrix.flatten()[:-1].view(rows - 1, rows + 1)[:, 1:].flatten()


class BarlowTwinsProjector(nn.Module):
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


class BarlowTwinsSACAgent(PixelSacAgent):
    """Pixel SAC with a Barlow Twins representation-learning objective."""

    def __init__(
        self,
        *args,
        ssl_lambda=0.1,
        ssl_update_freq=1,
        ssl_warmup_steps=0,
        ssl_latent_dim=128,
        ssl_proj_dim=64,
        ssl_lambda_bt=0.0051,
        ssl_learning_rate=1e-3,
        ssl_grad_clip=10.0,
        ssl_data_augs="crop",
        **kwargs,
    ):
        self.ssl_lambda = float(ssl_lambda)
        self.ssl_update_freq = max(1, int(ssl_update_freq))
        self.ssl_warmup_steps = max(0, int(ssl_warmup_steps))
        self.ssl_lambda_bt = float(ssl_lambda_bt)
        self.ssl_grad_clip = ssl_grad_clip
        self.ssl_data_augs = ssl_data_augs
        self.ssl_projector = None

        super().__init__(*args, use_decoder=False, **kwargs)

        if self.encoder_type != "pixel":
            raise ValueError("BarlowTwinsSACAgent requires pixel observations")
        if ssl_latent_dim < 1 or ssl_proj_dim < 1:
            raise ValueError("SSL latent and projection dimensions must be positive")

        self.ssl_projector = BarlowTwinsProjector(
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

    def compute_barlow_twins_loss(self, z1, z2):
        """Compute invariance and redundancy-reduction terms."""
        if z1.shape != z2.shape:
            raise ValueError("Barlow Twins views must have matching shapes")

        z1 = (z1 - z1.mean(dim=0)) / torch.sqrt(z1.var(dim=0, unbiased=False) + 1e-4)
        z2 = (z2 - z2.mean(dim=0)) / torch.sqrt(z2.var(dim=0, unbiased=False) + 1e-4)
        cross_correlation = z1.T @ z2 / max(z1.shape[0], 1)

        on_diag = (torch.diagonal(cross_correlation) - 1.0).pow(2).sum()
        off_diag = _off_diagonal(cross_correlation).pow(2).sum()
        return on_diag + self.ssl_lambda_bt * off_diag, on_diag, off_diag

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
        ssl_loss, on_diag, off_diag = self.compute_barlow_twins_loss(z1, z2)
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
            logger.log("train_barlow_twins/loss", ssl_loss, step)
            logger.log("train_barlow_twins/weighted_loss", weighted_loss, step)
            logger.log("train_barlow_twins/on_diag", on_diag, step)
            logger.log("train_barlow_twins/off_diag", off_diag, step)
            logger.log("train_barlow_twins/grad_norm", grad_norm, step)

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
            os.path.join(model_dir, f"barlow_twins_sac_{step}.pt"),
        )

    def load(self, model_dir, step):
        super().load(model_dir, step)
        state = torch.load(
            os.path.join(model_dir, f"barlow_twins_sac_{step}.pt"),
            map_location=self.device,
        )
        self.ssl_projector.load_state_dict(state["projector"])
        self.ssl_optimizer.load_state_dict(state["optimizer"])
