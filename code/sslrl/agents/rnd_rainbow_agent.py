"""Rainbow with Random Network Distillation (RND) intrinsic motivation.

This agent is a *category-validation control*, not an auxiliary representation
objective in the paper's controlled comparison. It modifies the reward, not the
representation. RND supplies a directed exploration bonus, in contrast to the
NoisyNet parameter-space dithering the Rainbow backbone uses, so the
Rainbow-vs-RND contrast is the closest available analogue to the explicit
dithering reference (2^N episodes) against which bsuite scores its deep_sea
exploration experiment.

Hyperparameters and architecture are taken from the reference implementation
(openai/random-network-distillation, policies/cnn_policy_param_matched.py and
run_atari.py) and are NOT tuned here:

  policy_size 'normal'  -> enlargement = 2
  rep_size    = 512                      (output feature dimension)
  convfeat    = 16 * enlargement = 32
  target      conv(32,8,s4) conv(64,4,s2) conv(64,3,s1), leaky ReLU, then fc(512)
  predictor   same convs, then fc(512) ReLU, fc(512) ReLU, fc(512)
  obs norm    clip((x - mean) / std, -5, 5) with per-element running statistics
  int reward  divided by the running std of the DISCOUNTED intrinsic return
              (RewardForwardFilter, gamma = 0.99); NOT clipped
  int_coeff   = 1.0,  ext_coeff = 2.0
  predictor trained on all experience (proportion_of_exp_used = 1.0)
  RND networks see only the MOST RECENT frame, not the frame stack

Translation to a single-stream value function
--------------------------------------------
The reference uses PPO with two value heads and forms the advantage from
``ext_coeff * r_ext + int_coeff * r_int``. Rainbow has a single distributional
head, so the combined reward is divided through by ``ext_coeff`` to leave the
extrinsic scale identical to the baseline's:

    r_replay = r_ext + (int_coeff / ext_coeff) * r_int_normalised
             = r_ext + 0.5 * r_int_normalised

The 0.5 is therefore derived from the reference coefficients rather than chosen
here. LIMITATION: those coefficients were selected for PPO with separate
intrinsic and extrinsic value heads, at a far larger interaction budget. Reusing
the ratio under single-head Rainbow at 100k steps is a faithful translation, not
a setting validated in this regime, and no claim is made that it is optimal here.

Reward handling
---------------
The bonus is added ONLY to the reward written into the replay buffer, i.e. only
to the training signal. Reported training return (``reward_episode`` in
sslrl/training/rainbow.py) and every evaluation score
(sslrl.utils.evaluate_atari) use the unmodified extrinsic environment reward.

The bonus is computed at insertion time from the predictor as it then stands, so
a stored value is not recomputed as the predictor improves. The reference
recomputes intrinsic rewards per rollout; an off-policy replay buffer cannot
without re-scoring the buffer. This is a documented deviation.

Reference: Burda et al., "Exploration by Random Network Distillation", ICLR 2019.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn, optim

from sslrl.agents.rainbow_agent import Agent as RainbowAgent

# Reference constants (openai/random-network-distillation).
ENLARGEMENT = 2
REP_SIZE = 512
CONVFEAT = 16 * ENLARGEMENT          # 32
PRED_HIDDEN = 256 * ENLARGEMENT      # 512
INT_COEFF = 1.0
EXT_COEFF = 2.0
INT_GAMMA = 0.99                     # gamma used by the RewardForwardFilter
OBS_CLIP = 5.0


def _ortho(module: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    """init_scale=sqrt(2) in the reference corresponds to orthogonal init."""
    nn.init.orthogonal_(module.weight, gain=gain)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def _conv_trunk(in_channels: int) -> nn.Sequential:
    return nn.Sequential(
        _ortho(nn.Conv2d(in_channels, CONVFEAT, 8, stride=4)), nn.LeakyReLU(),
        _ortho(nn.Conv2d(CONVFEAT, CONVFEAT * 2, 4, stride=2)), nn.LeakyReLU(),
        _ortho(nn.Conv2d(CONVFEAT * 2, CONVFEAT * 2, 3, stride=1)), nn.LeakyReLU(),
        nn.Flatten(),
    )


class _Target(nn.Module):
    def __init__(self, in_channels: int, n_flat: int):
        super().__init__()
        self.trunk = _conv_trunk(in_channels)
        self.fc = _ortho(nn.Linear(n_flat, REP_SIZE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.trunk(x))


class _Predictor(nn.Module):
    def __init__(self, in_channels: int, n_flat: int):
        super().__init__()
        self.trunk = _conv_trunk(in_channels)
        self.head = nn.Sequential(
            _ortho(nn.Linear(n_flat, PRED_HIDDEN)), nn.ReLU(),
            _ortho(nn.Linear(PRED_HIDDEN, PRED_HIDDEN)), nn.ReLU(),
            _ortho(nn.Linear(PRED_HIDDEN, REP_SIZE)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


class _RunningMeanStd:
    """Welford running statistics, as used for obs and intrinsic-return norm."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)


class _RewardForwardFilter:
    """Discounted running sum of intrinsic reward (reference ppo_agent.py)."""

    def __init__(self, gamma: float):
        self.gamma = gamma
        self.rewems: float | None = None

    def update(self, rew: float) -> float:
        self.rewems = rew if self.rewems is None else self.rewems * self.gamma + rew
        return self.rewems


class Agent(RainbowAgent):
    """Rainbow backbone plus an RND exploration bonus on the replay reward."""

    def __init__(self, args, env):
        super().__init__(args, env)
        self.device = args.device
        # beta is derived from the reference coefficients, not tuned here.
        self.rnd_beta = float(getattr(args, "rnd_beta", INT_COEFF / EXT_COEFF))
        self.rnd_warmup = int(getattr(args, "rnd_obs_norm_warmup", 1000))
        resolution = int(getattr(args, "obs_resolution", 84))

        # The reference feeds only the most recent frame: [:, :, :, -1:]
        in_channels = 1
        with torch.no_grad():
            n_flat = int(_conv_trunk(in_channels)(torch.zeros(1, in_channels, resolution, resolution)).numel())

        self.rnd_target = _Target(in_channels, n_flat).to(self.device)
        self.rnd_predictor = _Predictor(in_channels, n_flat).to(self.device)
        for p in self.rnd_target.parameters():
            p.requires_grad = False
        self.rnd_target.eval()

        self.rnd_optimiser = optim.Adam(
            self.rnd_predictor.parameters(),
            lr=float(getattr(args, "rnd_learning_rate", 1e-4)),  # reference lr
            eps=args.adam_eps,
        )
        self._obs_rms = _RunningMeanStd(shape=(1, resolution, resolution))
        self._ret_rms = _RunningMeanStd(shape=())
        self._rff = _RewardForwardFilter(INT_GAMMA)
        self._obs_seen = 0
        self.last_intrinsic_raw = 0.0
        self.last_intrinsic_scaled = 0.0

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _last_frame(state: torch.Tensor) -> torch.Tensor:
        """Most recent frame of the stack, shaped (1, 1, H, W)."""
        return state[-1].unsqueeze(0).unsqueeze(0) if state.dim() == 3 else state[:, -1:]

    def _normalise_obs(self, obs: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self._obs_rms.mean, dtype=torch.float32, device=obs.device)
        std = torch.as_tensor(self._obs_rms.std, dtype=torch.float32, device=obs.device)
        return torch.clamp((obs - mean) / (std + 1e-8), -OBS_CLIP, OBS_CLIP)

    @torch.no_grad()
    def raw_novelty(self, state: torch.Tensor) -> float:
        x = self._normalise_obs(self._last_frame(state).to(self.device).float())
        return float(((self.rnd_predictor(x) - self.rnd_target(x)) ** 2).mean().item())

    # -- intrinsic reward -----------------------------------------------------
    @torch.no_grad()
    def intrinsic_reward(self, state: torch.Tensor) -> float:
        frame = self._last_frame(state).to(self.device).float()
        self._obs_rms.update(frame.detach().cpu().numpy())
        self._obs_seen += 1

        x = self._normalise_obs(frame)
        err = float(((self.rnd_predictor(x) - self.rnd_target(x)) ** 2).mean().item())
        self.last_intrinsic_raw = err

        # Normalise by the running std of the DISCOUNTED intrinsic return, as in
        # the reference: rews_int = buf_rews_int / sqrt(rff_rms_int.var)
        self._ret_rms.update(np.array([self._rff.update(err)]))

        if self._obs_seen <= self.rnd_warmup:
            # Running statistics are degenerate before this point.
            self.last_intrinsic_scaled = 0.0
            return 0.0

        scaled = self.rnd_beta * err / (float(self._ret_rms.std) + 1e-8)
        self.last_intrinsic_scaled = float(scaled)
        return float(scaled)

    def update_rnd(self, mem) -> float:
        """Train the predictor towards the frozen target on a replay minibatch.

        proportion_of_exp_used_for_predictor_update = 1.0 in the reference, so the
        whole minibatch is used.
        """
        if self._obs_seen <= self.rnd_warmup:
            return 0.0
        _, states, _, _, _, _, _ = mem.sample(self.batch_size)
        x = self._normalise_obs(self._last_frame(states.float().to(self.device)))
        with torch.no_grad():
            target = self.rnd_target(x)
        loss = ((self.rnd_predictor(x) - target) ** 2).mean()
        self.rnd_optimiser.zero_grad(set_to_none=True)
        loss.backward()
        self.rnd_optimiser.step()
        return float(loss.item())

    def train(self):
        super().train()
        self.rnd_predictor.train()

    def eval(self):
        super().eval()
        self.rnd_predictor.eval()
