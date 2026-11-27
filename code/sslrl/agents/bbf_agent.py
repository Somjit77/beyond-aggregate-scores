"""BBF (Bigger, Better, Faster) DQN Agent"""

from __future__ import annotations

import copy
import os
from itertools import chain

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sslrl.models.bbf import BBF_DQN
from sslrl.utils.utils import set_seed_everywhere


class BBFAgent:
    """BBF Agent with SPR and distributional RL."""

    def __init__(self, args, env):
        self.args = args
        self.action_space = env.action_space()
        self.n_actions = self.action_space
        self.device = args.device

        # Model hyperparameters
        self.hiddens = getattr(args, 'hiddens', 2048)
        self.scale_width = getattr(args, 'scale_width', 4)
        self.n_atoms = getattr(args, 'atoms', 51)
        self.V_min = getattr(args, 'V_min', -10)
        self.V_max = getattr(args, 'V_max', 10)
        self.history_length = getattr(args, 'history_length', 4)

        # Training hyperparameters
        self.batch_size = args.batch_size
        self.lr = getattr(args, 'learning_rate', 1e-4)
        self.critic_ema_decay = getattr(args, 'critic_ema_decay', 0.995)
        self.norm_clip = getattr(args, 'norm_clip', 10)

        # BBF-specific: gamma scheduling
        self.initial_gamma = torch.tensor(1 - getattr(args, 'initial_discount', 0.97)).log()
        self.final_gamma = torch.tensor(1 - getattr(args, 'final_discount', 0.997)).log()

        # BBF-specific: n-step scheduling
        self.initial_n = getattr(args, 'initial_n', 10)
        self.final_n = getattr(args, 'final_n', 3)
        self.schedule_max_step = getattr(args, 'schedule_max_step', 10000)

        # Reset parameters
        self.reset_every = getattr(args, 'reset_every', 40000)

        # Initialize models
        self.online_net = BBF_DQN(
            n_actions=self.n_actions,
            hiddens=self.hiddens,
            scale_width=self.scale_width,
            n_atoms=self.n_atoms,
            Vmin=self.V_min,
            Vmax=self.V_max,
            in_channels=self.history_length,  # 4 grayscale frames (matching Atari 100K standard)
            device=self.device
        ).to(device=self.device)

        self.target_net = BBF_DQN(
            n_actions=self.n_actions,
            hiddens=self.hiddens,
            scale_width=self.scale_width,
            n_atoms=self.n_atoms,
            Vmin=self.V_min,
            Vmax=self.V_max,
            in_channels=self.history_length,  # 4 grayscale frames (matching Atari 100K standard)
            device=self.device
        ).to(device=self.device)

        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.train()
        for param in self.target_net.parameters():
            param.requires_grad = False

        # Setup optimizer with separate parameter groups
        perception_modules = [self.online_net.encoder_cnn, self.online_net.transition]
        actor_modules = [self.online_net.prediction, self.online_net.projection,
                        self.online_net.a, self.online_net.v]

        params_wm = []
        for module in perception_modules:
            for param in module.parameters():
                if param.requires_grad:
                    params_wm.append(param)

        params_ac = []
        for module in actor_modules:
            for param in module.parameters():
                if param.requires_grad:
                    params_ac.append(param)

        self.optimizer = torch.optim.AdamW(
            chain(params_wm, params_ac),
            lr=self.lr,
            weight_decay=0.1,
            eps=1.5e-4
        )

        self.grad_step = 0

    def act(self, state, epsilon=0.0):
        """Select action using epsilon-greedy policy."""
        if np.random.random() < epsilon:
            return np.random.randint(0, self.n_actions)
        with torch.no_grad():
            action = self.online_net.env_step(state.unsqueeze(0).unsqueeze(0))
            return action.cpu().item()

    def get_current_n(self):
        """Calculate current n-step based on schedule."""
        n = int(self.initial_n * (self.final_n / self.initial_n) **
                (min(self.grad_step, self.schedule_max_step) / self.schedule_max_step))
        return max(self.final_n, n)

    def learn(self, states, next_states, rewards, actions, c_flag, idxs, is_w):
        """Perform one optimization step."""
        self.online_net.train()
        self.target_net.train()

        n = self.get_current_n()
        mse = torch.nn.MSELoss(reduction='none')
        eps = 1e-8

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
            with torch.no_grad():
                # Encode target for SPR
                z = self.target_net.encode(states[:, 1:n+1])[0]

            terminal = 1 - c_flag

            # Forward pass
            q, max_action, _, z_pred = self.online_net(states[:, 0][:, None], actions[:, :n].long(), n)

            # Get next Q-values
            max_action = self.online_net.get_max_action(next_states[:, n-1][:, None])
            next_values = self.target_net.evaluate(next_states[:, n-1][:, None].contiguous(), max_action)

            # Prepare action for gathering Q-values
            action_gather = actions[:, 0, None].expand(self.batch_size, self.n_atoms)
            action_gather = action_gather[:, None]

            with torch.no_grad():
                # Compute gamma schedule
                gamma_step = 1 - torch.exp(
                    ((self.schedule_max_step - min(self.grad_step, self.schedule_max_step)) /
                     self.schedule_max_step) * (self.initial_gamma - self.final_gamma) + self.final_gamma
                )
                gammas_one = torch.ones(self.batch_size, n, 1, dtype=torch.float, device=self.device)
                gammas = gammas_one * gamma_step

                # Compute n-step returns
                returns = []
                for t in range(n):
                    ret = 0
                    for u in reversed(range(t, n)):
                        ret += torch.prod(c_flag[:, t+1:u+1], -2) * torch.prod(gammas[:, t:u], -2) * rewards[:, u+1]
                    returns.append(ret)
                returns = torch.stack(returns, 1)

            same_traj = (torch.prod(c_flag[:, :n], -2)).squeeze()

            returns = returns[:, 0]
            returns = returns + torch.prod(gammas[0, :n], -2).squeeze() * same_traj[:, None] * self.online_net.support[None, :]
            returns = returns.squeeze()

            next_values = next_values[:, 0]

            # Compute DQN loss (C51)
            log_probs = torch.log(q[:, 0].gather(-2, action_gather)[:, None] + eps).contiguous()
            dist = self.project_distribution(returns, next_values.squeeze(), self.online_net.support)
            loss = -(dist * (log_probs.squeeze())).sum(-1).view(self.batch_size, -1).sum(-1)
            dqn_loss = loss.clone().mean()

            batched_loss = loss.clone()

            # SPR loss (self-predictive representations)
            z = torch.nn.functional.normalize(z, 2, dim=-1, eps=1e-5)
            z_pred = torch.nn.functional.normalize(z_pred, 2, dim=-1, eps=1e-5)

            recon_loss = (mse(z_pred.contiguous().view(-1, self.hiddens),
                             z.contiguous().view(-1, self.hiddens))).sum(-1)
            recon_loss = 5 * (recon_loss.view(self.batch_size, -1).mean(-1)) * same_traj

            loss += recon_loss
            loss = (loss * is_w).mean()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=self.norm_clip)

        self.optimizer.step()
        self.optimizer.zero_grad()

        return {
            'loss': loss.item(),
            'dqn_loss': dqn_loss.item(),
            'recon_loss': recon_loss.mean().item(),
            'gamma': gamma_step.item(),
            'n_step': n,
            'batched_loss': batched_loss,
            'same_traj': same_traj
        }

    def project_distribution(self, supports, weights, target_support):
        """Project distribution for C51 (Categorical DQN)."""
        with torch.no_grad():
            v_min, v_max = target_support[0], target_support[-1]
            delta_z = (v_max - v_min) / (self.n_atoms - 1)
            clipped_support = supports.clip(v_min, v_max)
            numerator = (clipped_support[:, None] -
                        target_support[None, :, None].repeat_interleave(clipped_support.shape[0], 0)).abs()
            quotient = 1 - (numerator / delta_z)
            clipped_quotient = quotient.clip(0, 1)
            inner_prod = (clipped_quotient * weights[:, None]).sum(-1)
            return inner_prod.squeeze()

    def update_target_net(self, tau=None):
        """Update target network with EMA."""
        if tau is None:
            tau = self.critic_ema_decay
        with torch.no_grad():
            for param, param_target in zip(self.online_net.parameters(), self.target_net.parameters()):
                param_target.data = tau * param_target.data + (1.0 - tau) * param.data.clone()

    def hard_reset(self):
        """Periodic hard reset of network parameters."""
        print(f'Performing hard reset at grad_step {self.grad_step}')

        random_model = BBF_DQN(
            n_actions=self.n_actions,
            hiddens=self.hiddens,
            scale_width=self.scale_width,
            n_atoms=self.n_atoms,
            Vmin=self.V_min,
            Vmax=self.V_max,
            in_channels=self.history_length,  # 4 grayscale frames (matching Atari 100K standard)
            device=self.device
        ).to(device=self.device)

        self.online_net.hard_reset(random_model)
        self.target_net.hard_reset(random_model)

        # Reset random seed
        set_seed_everywhere(self.args.seed)

        # Rebuild optimizer
        actor_modules = [self.online_net.prediction, self.online_net.projection,
                        self.online_net.a, self.online_net.v]
        params_ac = []
        for module in actor_modules:
            for param in module.parameters():
                params_ac.append(param)

        perception_modules = [self.online_net.encoder_cnn, self.online_net.transition]
        params_wm = []
        for module in perception_modules:
            for param in module.parameters():
                params_wm.append(param)

        optimizer_aux = torch.optim.AdamW(params_wm, lr=self.lr, weight_decay=0.1, eps=1.5e-4)
        self._copy_optimizer_states(self.optimizer, optimizer_aux)
        self.optimizer = torch.optim.AdamW(chain(params_wm, params_ac), lr=self.lr, weight_decay=0.1, eps=1.5e-4)
        self._copy_optimizer_states(optimizer_aux, self.optimizer)

        self.grad_step = 0

    def _copy_optimizer_states(self, source, target):
        """Copy optimizer states from source to target."""
        for key, _ in zip(source.state_dict()['state'].keys(), target.state_dict()['state'].keys()):
            if key in source.state_dict()['state'] and key in target.state_dict()['state']:
                target.state_dict()['state'][key]['exp_avg_sq'] = copy.deepcopy(
                    source.state_dict()['state'][key]['exp_avg_sq'])
                target.state_dict()['state'][key]['exp_avg'] = copy.deepcopy(
                    source.state_dict()['state'][key]['exp_avg'])
                target.state_dict()['state'][key]['step'] = copy.deepcopy(
                    source.state_dict()['state'][key]['step'])

    def save(self, path, name='bbf_model.pth'):
        """Save model checkpoint."""
        torch.save({
            'online_net_state_dict': self.online_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'grad_step': self.grad_step,
        }, os.path.join(path, name))

    def load(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint['online_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.grad_step = checkpoint.get('grad_step', 0)

    def train(self):
        """Set models to training mode."""
        self.online_net.train()
        self.target_net.train()

    def eval(self):
        """Set models to evaluation mode."""
        self.online_net.eval()
        self.target_net.eval()
