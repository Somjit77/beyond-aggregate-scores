from __future__ import division
import os
import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_
import kornia.augmentation as aug
import torch.nn as nn
from sslrl.models.rainbow import CURL_DQN


class Intensity(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        noise = torch.randn((x.size(0), 1, 1, 1), device=x.device)
        noise = 1.0 + self.scale * noise.clamp(-2.0, 2.0)
        return x * noise


class RandomCutout(nn.Module):
    def __init__(self, min_cut=10, max_cut=30):
        super().__init__()
        self.min_cut = min_cut
        self.max_cut = max_cut

    def forward(self, x):
        x_aug = x.clone()
        n, c, h, w = x.shape

        w1 = torch.randint(self.min_cut, self.max_cut, (n,), device=x.device)
        h1 = torch.randint(self.min_cut, self.max_cut, (n,), device=x.device)

        for i in range(n):
            w11, h11 = w1[i].item(), h1[i].item()
            x_aug[i, :, h11 : h11 + h11, w11 : w11 + w11] = 0

        return x_aug


def get_CURL_augmentation(aug_names, resolution=84):
    """CURL augmentations. ``shift`` is crop(res-4) -> pad 4 -> crop(res).

    At the Atari resolution (84) this is exactly the original
    RandomCrop(80) -> ReplicationPad2d(4) -> RandomCrop(84).
    """
    transforms = nn.ModuleList()
    for aug_name in aug_names:
        if aug_name == "shift":
            transform = nn.Sequential(
                aug.RandomCrop((resolution - 4, resolution - 4)),
                nn.ReplicationPad2d(4),
                aug.RandomCrop((resolution, resolution)),
            )
        elif aug_name == "intensity":
            transform = Intensity(scale=0.1)
        elif aug_name == "cutout":
            transform = RandomCutout(min_cut=10, max_cut=30)
        elif aug_name in {"none", "identity"}:
            transform = nn.Identity()
        else:
            raise ValueError(f"Unsupported CURL augmentation '{aug_name}'")
        transforms.append(transform)

    return nn.Sequential(*transforms)


class Agent():
  def __init__(self, args, env):
    self.args = args
    self.action_space = env.action_space()
    self.atoms = args.atoms
    self.Vmin = args.V_min
    self.Vmax = args.V_max
    self.support = torch.linspace(args.V_min, args.V_max, self.atoms).to(device=args.device)  # Support (range) of z
    self.delta_z = (args.V_max - args.V_min) / (self.atoms - 1)
    self.batch_size = args.batch_size
    self.n = args.multi_step
    self.discount = args.discount
    self.norm_clip = args.norm_clip
    self.coeff = 0.01 if args.game in ['pong', 'boxing', 'private_eye', 'freeway'] else 1.
    self.aug = get_CURL_augmentation(args.augmentation, getattr(args, 'obs_resolution', 84))

    self.online_net = CURL_DQN(args, self.action_space).to(device=args.device)
    self.momentum_net = CURL_DQN(args, self.action_space).to(device=args.device)
    if args.model:  # Load pretrained model if provided
      if os.path.isfile(args.model):
        state_dict = torch.load(args.model, map_location='cpu')  # Always load tensors onto CPU by default, will shift to GPU if necessary
        if 'conv1.weight' in state_dict.keys():
          for old_key, new_key in (('conv1.weight', 'convs.0.weight'), ('conv1.bias', 'convs.0.bias'), ('conv2.weight', 'convs.2.weight'), ('conv2.bias', 'convs.2.bias'), ('conv3.weight', 'convs.4.weight'), ('conv3.bias', 'convs.4.bias')):
            state_dict[new_key] = state_dict[old_key]  # Re-map state dict for old pretrained models
            del state_dict[old_key]  # Delete old keys for strict load_state_dict
        self.online_net.load_state_dict(state_dict)
        print("Loading pretrained model: " + args.model)
      else:  # Raise error if incorrect model path provided
        raise FileNotFoundError(args.model)

    self.online_net.train()
    self.initialize_momentum_net()
    self.momentum_net.train()

    self.target_net = CURL_DQN(args, self.action_space).to(device=args.device)
    self.update_target_net()
    self.target_net.train()
    for param in self.target_net.parameters():
      param.requires_grad = False

    for param in self.momentum_net.parameters():
      param.requires_grad = False
    self.optimiser = optim.Adam(self.online_net.parameters(), lr=args.learning_rate, eps=args.adam_eps)

  # Resets noisy weights in all linear layers (of online net only)
  def reset_noise(self):
    self.online_net.reset_noise()

  # Acts based on single state (no batch)
  def act(self, state):
    with torch.no_grad():
      a, _ = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).argmax(1).item()

  # Acts with an ε-greedy policy (used for evaluation only)
  def act_e_greedy(self, state, epsilon=0.001):  # High ε can reduce evaluation scores drastically
    return np.random.randint(0, self.action_space) if np.random.random() < epsilon else self.act(state)

  def learn(self, mem):
    # Sample transitions
    idxs, states, actions, returns, next_states, nonterminals, weights = mem.sample(self.batch_size)
    aug_states_1 = self.aug(states).to(device=self.args.device)
    aug_states_2 = self.aug(states).to(device=self.args.device)
    # Calculate current state probabilities (online network noise already sampled)
    log_ps, _ = self.online_net(states, log=True)  # Log probabilities log p(s_t, ·; θonline)
    _, z_anch = self.online_net(aug_states_1, log=True)
    _, z_target = self.momentum_net(aug_states_2, log=True)
    z_proj = torch.matmul(self.online_net.W, z_target.T)
    logits = torch.matmul(z_anch, z_proj)
    logits = (logits - torch.max(logits, 1)[0][:, None])
    logits = logits * 0.1
    labels = torch.arange(logits.shape[0]).long().to(device=self.args.device)
    moco_loss = (nn.CrossEntropyLoss()(logits, labels)).to(device=self.args.device)

    log_ps_a = log_ps[range(self.batch_size), actions]  # log p(s_t, a_t; θonline)

    with torch.no_grad():
      # Calculate nth next state probabilities
      pns, _ = self.online_net(next_states)  # Probabilities p(s_t+n, ·; θonline)
      dns = self.support.expand_as(pns) * pns  # Distribution d_t+n = (z, p(s_t+n, ·; θonline))
      argmax_indices_ns = dns.sum(2).argmax(1)  # Perform argmax action selection using online network: argmax_a[(z, p(s_t+n, a; θonline))]
      self.target_net.reset_noise()  # Sample new target net noise
      pns, _ = self.target_net(next_states)  # Probabilities p(s_t+n, ·; θtarget)
      pns_a = pns[range(self.batch_size), argmax_indices_ns]  # Double-Q probabilities p(s_t+n, argmax_a[(z, p(s_t+n, a; θonline))]; θtarget)

      # Compute Tz (Bellman operator T applied to z)
      Tz = returns.unsqueeze(1) + nonterminals * (self.discount ** self.n) * self.support.unsqueeze(0)  # Tz = R^n + (γ^n)z (accounting for terminal states)
      Tz = Tz.clamp(min=self.Vmin, max=self.Vmax)  # Clamp between supported values
      # Compute L2 projection of Tz onto fixed support z
      b = (Tz - self.Vmin) / self.delta_z  # b = (Tz - Vmin) / Δz
      l, u = b.floor().to(torch.int64), b.ceil().to(torch.int64)
      # Fix disappearing probability mass when l = b = u (b is int)
      l[(u > 0) * (l == u)] -= 1
      u[(l < (self.atoms - 1)) * (l == u)] += 1

      # Distribute probability of Tz
      m = states.new_zeros(self.batch_size, self.atoms)
      offset = torch.linspace(0, ((self.batch_size - 1) * self.atoms), self.batch_size).unsqueeze(1).expand(self.batch_size, self.atoms).to(actions)
      m.view(-1).index_add_(0, (l + offset).view(-1), (pns_a * (u.float() - b)).view(-1))  # m_l = m_l + p(s_t+n, a*)(u - b)
      m.view(-1).index_add_(0, (u + offset).view(-1), (pns_a * (b - l.float())).view(-1))  # m_u = m_u + p(s_t+n, a*)(b - l)

    loss = -torch.sum(m * log_ps_a, 1)  # Cross-entropy loss (minimises DKL(m||p(s_t, a_t)))
    loss = loss + (moco_loss * self.coeff)
    self.online_net.zero_grad()
    curl_loss = (weights * loss).mean()
    curl_loss.mean().backward()  # Backpropagate importance-weighted minibatch loss
    clip_grad_norm_(self.online_net.parameters(), self.norm_clip)  # Clip gradients by L2 norm
    self.optimiser.step()

    mem.update_priorities(idxs, loss.detach().cpu().numpy())  # Update priorities of sampled transitions

  def update_target_net(self):
    self.target_net.load_state_dict(self.online_net.state_dict())

  def initialize_momentum_net(self):
    for param_q, param_k in zip(self.online_net.parameters(), self.momentum_net.parameters()):
      param_k.data.copy_(param_q.data) # update
      param_k.requires_grad = False  # not update by gradient

  # Code for this function from https://github.com/facebookresearch/moco
  @torch.no_grad()
  def update_momentum_net(self, momentum=0.999):
    for param_q, param_k in zip(self.online_net.parameters(), self.momentum_net.parameters()):
      param_k.data.copy_(momentum * param_k.data + (1.- momentum) * param_q.data) # update

  # Save model parameters on current device (don't move model between devices)
  def save(self, path, name='model.pth'):
    torch.save(self.online_net.state_dict(), os.path.join(path, name))

  # Evaluates Q-value based on single state (no batch)
  def evaluate_q(self, state):
    with torch.no_grad():
      a, _ = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).max(1)[0].item()

  def train(self):
    self.online_net.train()

  def eval(self):
    self.online_net.eval()
