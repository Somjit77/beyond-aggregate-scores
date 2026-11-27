from __future__ import division
import os
import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_
import torch.nn as nn
import torch.nn.functional as F
from sslrl.models.rainbow import ATC_DQN, UlEncoderModel, ContrastModel
from collections import deque
import copy
import random


IGNORE_INDEX = -100  # Mask contrast samples across episode boundary


def random_shift(imgs, pad, prob=1.0):
    """Apply random shift augmentation - simplified version"""
    if random.random() > prob:
        return imgs

    n, c, h, w = imgs.shape
    padded = F.pad(imgs, (pad, pad, pad, pad), mode='replicate')

    # Random crop back to original size
    crop_h = random.randint(0, 2 * pad)
    crop_w = random.randint(0, 2 * pad)

    return padded[:, :, crop_h:crop_h + h, crop_w:crop_w + w]


class Agent():
  def __init__(self, args, env):
    self.args = args
    self.action_space = env.action_space()
    self.atoms = args.atoms
    self.Vmin = args.V_min
    self.Vmax = args.V_max
    self.support = torch.linspace(args.V_min, args.V_max, self.atoms).to(device=args.device)
    self.delta_z = (args.V_max - args.V_min) / (self.atoms - 1)
    self.batch_size = args.batch_size
    self.n = args.multi_step
    self.discount = args.discount
    self.norm_clip = args.norm_clip
    self.coeff = 0.01 if args.game in ['pong', 'boxing', 'private_eye', 'freeway'] else 1.

    # ATC-specific parameters - matching rlpyt defaults
    self.ul_delta_T = getattr(args, 'ul_delta_T', 3)
    self.ul_batch_B = getattr(args, 'ul_batch_B', 32)
    self.ul_batch_T = getattr(args, 'ul_batch_T', 16)
    self.ul_random_shift_prob = getattr(args, 'ul_random_shift_prob', 0.1)
    self.ul_random_shift_pad = getattr(args, 'ul_random_shift_pad', 4)
    self.ul_latent_size = getattr(args, 'ul_latent_size', 256)
    self.ul_anchor_hidden_sizes = getattr(args, 'ul_anchor_hidden_sizes', 512)
    self.ul_learning_rate = getattr(args, 'ul_learning_rate', 1e-3)
    self.ul_clip_grad_norm = getattr(args, 'ul_clip_grad_norm', 10.)
    self.ul_target_update_tau = getattr(args, 'ul_target_update_tau', 0.01)
    self.ul_target_update_interval = getattr(args, 'ul_target_update_interval', 1)
    self.min_steps_ul = getattr(args, 'min_steps_ul', int(5e4))

    # UL update scheduling
    self.ul_update_schedule = getattr(args, 'ul_update_schedule', 'constant_1')
    self.ul_update_counter = 0
    self.total_steps = 0

    # Main Rainbow network
    self.online_net = ATC_DQN(args, self.action_space).to(device=args.device)
    self.momentum_net = ATC_DQN(args, self.action_space).to(device=args.device)

    if args.model:  # Load pretrained model if provided
      if os.path.isfile(args.model):
        state_dict = torch.load(args.model, map_location='cpu')
        if 'conv1.weight' in state_dict.keys():
          for old_key, new_key in (('conv1.weight', 'convs.0.weight'), ('conv1.bias', 'convs.0.bias'), ('conv2.weight', 'convs.2.weight'), ('conv2.bias', 'convs.2.bias'), ('conv3.weight', 'convs.4.weight'), ('conv3.bias', 'convs.4.bias')):
            state_dict[new_key] = state_dict[old_key]
            del state_dict[old_key]
        self.online_net.load_state_dict(state_dict)
        print("Loading pretrained model: " + args.model)
      else:
        raise FileNotFoundError(args.model)

    self.online_net.train()
    self.initialize_momentum_net()
    self.momentum_net.train()

    # Target network for RL
    self.target_net = ATC_DQN(args, self.action_space).to(device=args.device)
    self.update_target_net()
    self.target_net.train()
    for param in self.target_net.parameters():
      param.requires_grad = False

    for param in self.momentum_net.parameters():
      param.requires_grad = False

    # UL networks for contrastive learning
    self.ul_encoder = UlEncoderModel(
        conv=self.online_net.convs,
        latent_size=self.ul_latent_size,
        conv_out_size=self.online_net.conv_output_size,
    ).to(device=args.device)

    self.ul_target_encoder = copy.deepcopy(self.ul_encoder).to(device=args.device)
    for param in self.ul_target_encoder.parameters():
      param.requires_grad = False

    self.ul_contrast = ContrastModel(
        latent_size=self.ul_latent_size,
        anchor_hidden_sizes=self.ul_anchor_hidden_sizes,
    ).to(device=args.device)

    # Optimizers
    self.optimiser = optim.Adam(self.online_net.parameters(), lr=args.learning_rate, eps=args.adam_eps)
    self.ul_optimizer = optim.Adam(self.ul_parameters(), lr=self.ul_learning_rate)

    # Loss function for contrastive learning
    self.c_e_loss = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

  def ul_parameters(self):
    """Return UL parameters for optimization"""
    for param in self.ul_encoder.parameters():
      yield param
    for param in self.ul_contrast.parameters():
      yield param

  def reset_noise(self):
    self.online_net.reset_noise()

  def act(self, state):
    with torch.no_grad():
      a = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).argmax(1).item()

  def act_e_greedy(self, state, epsilon=0.001):
    return np.random.randint(0, self.action_space) if np.random.random() < epsilon else self.act(state)

  def should_update_ul(self):
    """Check if we should do UL updates based on step count"""
    return self.total_steps >= self.min_steps_ul

  def compute_ul_updates_for_step(self):
    """Compute number of UL updates for current step - simplified scheduling"""
    if not self.should_update_ul():
      return 0

    if "constant" in self.ul_update_schedule:
      # Format: "constant_X", for X num updates per step
      return int(self.ul_update_schedule.split("_")[1])
    else:
      return 1  # Default to 1 update

  def ul_optimize_one_step(self, memory):
    """Single UL optimization step using contrastive learning"""
    self.ul_optimizer.zero_grad()

    # Sample temporal sequences for contrastive learning
    # This is a simplified version - in practice you'd need proper replay buffer sampling
    batch_size = min(self.ul_batch_B, len(memory) // (self.ul_delta_T + 1))
    if batch_size < 1:
      return torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)

    # Sample anchor and positive pairs
    indices = np.random.choice(len(memory) - self.ul_delta_T, batch_size, replace=False)

    anchors = []
    positives = []
    valids = []

    for idx in indices:
      anchor_raw, anchor_done = memory[idx]
      positive_raw, _ = memory[idx + self.ul_delta_T]
      anchor_state = anchor_raw.to(self.args.device, dtype=torch.float32).div_(255.0)
      positive_state = positive_raw.to(self.args.device, dtype=torch.float32).div_(255.0)

      # Check if episode boundary crossed
      valid = True
      for i in range(self.ul_delta_T):
        if memory[idx + i][1]:  # Done flag stored at index 1
          valid = False
          break

      anchors.append(anchor_state)
      positives.append(positive_state)
      valids.append(valid)

    if not anchors:
      return torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)

    anchors = torch.stack(anchors).to(self.args.device)
    positives = torch.stack(positives).to(self.args.device)
    valids = torch.tensor(valids, dtype=torch.bool).to(self.args.device)

    # Apply random shift augmentation
    if self.ul_random_shift_prob > 0:
      anchors = random_shift(anchors, self.ul_random_shift_pad, self.ul_random_shift_prob)
      positives = random_shift(positives, self.ul_random_shift_pad, self.ul_random_shift_prob)

    # Encode anchor and positive
    with torch.no_grad():
      c_positive, _ = self.ul_target_encoder(positives)
    c_anchor, _ = self.ul_encoder(anchors)

    # Compute contrastive logits
    logits = self.ul_contrast(c_anchor, c_positive)

    # Create labels and mask invalid samples
    labels = torch.arange(c_anchor.shape[0], dtype=torch.long, device=self.args.device)
    labels[~valids] = IGNORE_INDEX

    # Compute loss
    ul_loss = self.c_e_loss(logits, labels)
    ul_loss.backward()

    # Clip gradients
    if self.ul_clip_grad_norm is not None:
      grad_norm = torch.nn.utils.clip_grad_norm_(self.ul_parameters(), self.ul_clip_grad_norm)
    else:
      grad_norm = torch.tensor(0.0)

    self.ul_optimizer.step()

    # Compute accuracy
    correct = torch.argmax(logits.detach(), dim=1) == labels
    accuracy = torch.mean(correct[valids].float()) if valids.any() else torch.tensor(0.0)

    return ul_loss, accuracy, grad_norm

  def learn(self, mem):
    # Convert memory format for RL learning
    idxs, states, actions, returns, next_states, nonterminals, weights = mem.sample(self.batch_size)

    # RL loss computation (standard Rainbow)
    log_ps = self.online_net(states, log=True)
    log_ps_a = log_ps[range(self.batch_size), actions]

    with torch.no_grad():
      pns = self.online_net(next_states)
      dns = self.support.expand_as(pns) * pns
      argmax_indices_ns = dns.sum(2).argmax(1)
      self.target_net.reset_noise()
      pns = self.target_net(next_states)
      pns_a = pns[range(self.batch_size), argmax_indices_ns]

      Tz = returns.unsqueeze(1) + nonterminals * (self.discount ** self.n) * self.support.unsqueeze(0)
      Tz = Tz.clamp(min=self.Vmin, max=self.Vmax)
      b = (Tz - self.Vmin) / self.delta_z
      l, u = b.floor().to(torch.int64), b.ceil().to(torch.int64)
      l[(u > 0) * (l == u)] -= 1
      u[(l < (self.atoms - 1)) * (l == u)] += 1

      m = states.new_zeros(self.batch_size, self.atoms)
      offset = torch.linspace(0, ((self.batch_size - 1) * self.atoms), self.batch_size).unsqueeze(1).expand(self.batch_size, self.atoms).to(actions)
      m.view(-1).index_add_(0, (l + offset).view(-1), (pns_a * (u.float() - b)).view(-1))
      m.view(-1).index_add_(0, (u + offset).view(-1), (pns_a * (b - l.float())).view(-1))

    loss = -torch.sum(m * log_ps_a, 1)
    self.online_net.zero_grad()
    main_loss = (weights * loss).mean()
    main_loss.backward()
    clip_grad_norm_(self.online_net.parameters(), self.norm_clip)
    self.optimiser.step()

    mem.update_priorities(idxs, loss.detach().cpu().numpy())

    # UL optimization
    if self.should_update_ul():
      n_ul_updates = self.compute_ul_updates_for_step()
      for _ in range(n_ul_updates):
        self.ul_update_counter += 1
        # Use simplified memory access for UL - in practice you'd use proper UL replay buffer
        if getattr(mem, 'ul_storage', None) is not None and len(mem.ul_storage) > self.ul_delta_T:
          self.ul_optimize_one_step(mem.ul_storage)

        # Update target encoder
        if self.ul_update_counter % self.ul_target_update_interval == 0:
          self.update_ul_target_encoder()

    self.total_steps += 1

  def update_target_net(self):
    self.target_net.load_state_dict(self.online_net.state_dict())

  def update_ul_target_encoder(self):
    """Update UL target encoder with exponential moving average"""
    for target_param, param in zip(self.ul_target_encoder.parameters(), self.ul_encoder.parameters()):
      target_param.data.copy_(
        self.ul_target_update_tau * param.data + (1 - self.ul_target_update_tau) * target_param.data
      )

  def initialize_momentum_net(self):
    for param_q, param_k in zip(self.online_net.parameters(), self.momentum_net.parameters()):
      param_k.data.copy_(param_q.data)
      param_k.requires_grad = False

  @torch.no_grad()
  def update_momentum_net(self, momentum=0.999):
    for param_q, param_k in zip(self.online_net.parameters(), self.momentum_net.parameters()):
      param_k.data.copy_(momentum * param_k.data + (1.- momentum) * param_q.data)

  def save(self, path, name='model.pth'):
    torch.save(self.online_net.state_dict(), os.path.join(path, name))

  def evaluate_q(self, state):
    with torch.no_grad():
      a = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).max(1)[0].item()

  def train(self):
    self.online_net.train()

  def eval(self):
    self.online_net.eval()
