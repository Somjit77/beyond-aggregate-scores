"""DrQ agent for Atari (Dueling DQN + n-step + random shift / intensity aug).

This is the RL logic for the Atari DrQ baseline. The network lives in
``sslrl.models.drq_atari`` and the outer training loop in
``sslrl.training.drq``. Per the DrQ paper, the Atari setting augments with
random shift **and** intensity (DMC uses shift only).
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from sslrl.models.drq_atari import DuelingQNetwork
from sslrl.utils.drq_augmentations import random_intensity, random_shift


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class NStepReplayBuffer:
    def __init__(self, capacity, observation_shape, n_step=3, gamma=0.99):
        self.capacity = capacity
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.idx = 0
        self.full = False
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffer = deque(maxlen=n_step)

    def _get_n_step_info(self):
        reward, next_observation, done = self.n_step_buffer[-1][-3:]

        for i in range(len(self.n_step_buffer) - 2, -1, -1):
            r, _, d = self.n_step_buffer[i][-3:]
            reward = r + self.gamma * reward * (1 - d)
            if d:
                done = True
                next_observation = self.n_step_buffer[i + 1][3]
                break

        return reward, next_observation, done

    def add(self, obs, action, reward, next_obs, done):
        self.n_step_buffer.append((obs, action, reward, next_obs, done))

        if len(self.n_step_buffer) < self.n_step:
            return

        obs = self.n_step_buffer[0][0]
        action = self.n_step_buffer[0][1]
        n_step_reward, n_step_next_obs, n_step_done = self._get_n_step_info()

        self.observations[self.idx] = obs.detach().mul(255).clamp(0, 255).to(
            dtype=torch.uint8, device='cpu'
        ).numpy()
        self.actions[self.idx] = action
        self.rewards[self.idx] = n_step_reward
        self.next_observations[self.idx] = n_step_next_obs.detach().mul(255).clamp(0, 255).to(
            dtype=torch.uint8, device='cpu'
        ).numpy()
        self.dones[self.idx] = n_step_done

        self.idx = (self.idx + 1) % self.capacity
        if self.idx == 0:
            self.full = True

    def sample(self, batch_size):
        upper = self.capacity if self.full else self.idx
        indices = np.random.randint(0, upper, size=batch_size)

        return (
            torch.ByteTensor(self.observations[indices]),
            torch.LongTensor(self.actions[indices]),
            torch.FloatTensor(self.rewards[indices]),
            torch.ByteTensor(self.next_observations[indices]),
            torch.FloatTensor(self.dones[indices]),
        )

    def __len__(self):
        return self.capacity if self.full else self.idx


class DrQAgent:
    def __init__(
        self,
        env,
        seed,
        learning_rate,
        adam_eps,
        batch_size,
        discount_factor,
        buffer_size,
        target_update_freq,
        num_aug,
        intensity_scale,
        exploration_steps,
        n_step,
        device,
        exploration_start: float = 1.0,
        exploration_end: float = 0.05,
    ):
        self.env = env
        self.batch_size = batch_size
        self.discount_factor = discount_factor
        self.target_update_freq = target_update_freq
        self.num_aug = num_aug
        self.intensity_scale = intensity_scale
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.exploration_start = exploration_start
        self.exploration_end = exploration_end
        self.exploration_steps = exploration_steps
        self.exploration_rate = exploration_start
        self.n_step = n_step

        set_seeds(seed)

        self.observation_shape = (4, 84, 84)
        self.num_actions = self.env.action_space()

        self.buffer = NStepReplayBuffer(buffer_size, self.observation_shape, n_step=n_step, gamma=discount_factor)

        self.online_network = DuelingQNetwork(self.num_actions).to(self.device)
        self.target_network = DuelingQNetwork(self.num_actions).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = optim.Adam(
            self.online_network.parameters(), lr=learning_rate, eps=adam_eps
        )
        self.steps = 0

    def _state_to_tensor(self, state) -> torch.Tensor:
        if isinstance(state, torch.Tensor):
            tensor = state.detach().to(self.device)
        else:
            tensor = torch.as_tensor(state, device=self.device)
        if tensor.dtype != torch.float32:
            tensor = tensor.float()
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor.unsqueeze(0)

    def select_action(self, state, evaluate: bool = False):
        if not evaluate and random.random() < self.exploration_rate:
            return random.randint(0, self.num_actions - 1)

        with torch.no_grad():
            state_tensor = self._state_to_tensor(state)
            q_values = self.online_network(state_tensor)
            return q_values.argmax().item()

    def update_exploration_rate(self):
        self.exploration_rate = max(
            self.exploration_end,
            self.exploration_start - (self.exploration_start - self.exploration_end)
            * (self.steps / self.exploration_steps),
        )

    def update(self):
        if len(self.buffer) < self.batch_size:
            return 0.0

        observations, actions, rewards, next_observations, dones = self.buffer.sample(self.batch_size)
        observations = observations.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_observations = next_observations.to(self.device)
        dones = dones.to(self.device)

        total_loss = 0.0

        for _ in range(self.num_aug):
            obs_aug = random_intensity(random_shift(observations), self.intensity_scale)
            next_obs_aug = random_intensity(random_shift(next_observations), self.intensity_scale)

            q_values = self.online_network(obs_aug.float() / 255.0)
            q_values = q_values.gather(1, actions)

            with torch.no_grad():
                next_actions = self.online_network(next_obs_aug.float() / 255.0).argmax(dim=1, keepdim=True)
                next_q_values = self.target_network(next_obs_aug.float() / 255.0)
                next_q_values = next_q_values.gather(1, next_actions)
                target_q_values = rewards + (1 - dones) * (self.discount_factor ** self.n_step) * next_q_values

            loss = F.smooth_l1_loss(q_values, target_q_values)
            total_loss += loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.online_network.parameters(), 10.0)
            self.optimizer.step()

        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        self.steps += 1
        self.update_exploration_rate()

        return total_loss / max(self.num_aug, 1)

    def evaluate(self, eval_env, num_episodes: int = 10):
        total_rewards = []

        for _ in range(num_episodes):
            state, done = eval_env.reset(), False
            episode_reward = 0.0

            while not done:
                action = self.select_action(state, evaluate=True)
                state, reward, done = eval_env.step(action)
                episode_reward += reward

            total_rewards.append(episode_reward)

        return float(np.mean(total_rewards)) if total_rewards else 0.0

    def act_e_greedy(self, state):
        return self.select_action(state, evaluate=False)

    def evaluate_q(self, state):
        with torch.no_grad():
            state_tensor = self._state_to_tensor(state)
            q_values = self.online_network(state_tensor)
            return q_values.max().item()
