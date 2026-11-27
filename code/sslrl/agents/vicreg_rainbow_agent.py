from __future__ import division
import os
import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_
import torch.nn as nn
from sslrl.models.rainbow import VICReg_DQN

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

    # VICReg specific parameters
    self.ssl_lambda = getattr(args, 'ssl_lambda', 0.1)  
    self.ssl_update_freq = getattr(args, 'ssl_update_freq', 1)  
    self.ssl_latent_dim = getattr(args, 'ssl_latent_dim', 128)  
    self.ssl_proj_dim = getattr(args, 'ssl_proj_dim', 64)  
    self.ssl_sim_coeff = getattr(args, 'ssl_sim_coeff', 25.0)
    self.ssl_std_coeff = getattr(args, 'ssl_std_coeff', 25.0) 
    self.ssl_cov_coeff = getattr(args, 'ssl_cov_coeff', 1.0) 

    self.online_net = VICReg_DQN(args, self.action_space).to(device=args.device)
    self.momentum_net = VICReg_DQN(args, self.action_space).to(device=args.device)
    if args.model:  # Load pretrained model if provided
      if os.path.isfile(args.model):
        state_dict = torch.load(args.model, map_location='cpu')  # Always load tensors onto CPU by default, will shift to GPU if necessary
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

    self.target_net = VICReg_DQN(args, self.action_space).to(device=args.device)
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
      a = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).argmax(1).item()

  # Acts with an ε-greedy policy (used for evaluation only)
  def act_e_greedy(self, state, epsilon=0.001):  # High ε can reduce evaluation scores drastically
    return np.random.randint(0, self.action_space) if np.random.random() < epsilon else self.act(state)

  def compute_vicreg_loss(self, z1, z2):
    """
    Compute VICReg loss between two representations z1 and z2
    """
    # Similarity loss
    sim_loss = torch.nn.functional.mse_loss(z1, z2)
    
    # Variance loss
    z1_var = torch.var(z1, dim=0)
    z2_var = torch.var(z2, dim=0)
    var_loss = torch.mean(torch.relu(1 - torch.sqrt(z1_var + 1e-4))) + torch.mean(torch.relu(1 - torch.sqrt(z2_var + 1e-4)))
    
    # Covariance loss
    def off_diagonal(x):
      n, m = x.shape
      assert n == m
      return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    
    z1_centered = z1 - z1.mean(dim=0)
    z2_centered = z2 - z2.mean(dim=0)
    z1_cov = torch.mm(z1_centered.T, z1_centered) / (z1.size(0) - 1)
    z2_cov = torch.mm(z2_centered.T, z2_centered) / (z2.size(0) - 1)
    
    cov_loss = off_diagonal(z1_cov).pow_(2).sum() / z1.size(1) + off_diagonal(z2_cov).pow_(2).sum() / z2.size(1)
    
    # Total VICReg loss
    loss = self.ssl_sim_coeff * sim_loss + self.ssl_std_coeff * var_loss + self.ssl_cov_coeff * cov_loss
    return loss

  def learn(self, mem):
    # Sample transitions
    idxs, states, actions, returns, next_states, nonterminals, weights = mem.sample(self.batch_size)
    
    # Calculate current state probabilities (online network noise already sampled)
    log_ps = self.online_net(states, log=True)  # Log probabilities log p(s_t, ·; θonline)
    log_ps_a = log_ps[range(self.batch_size), actions]  # log p(s_t, a_t; θonline)

    with torch.no_grad():
      # Calculate nth next state probabilities
      pns = self.online_net(next_states)  # Probabilities p(s_t+n, ·; θonline)
      dns = self.support.expand_as(pns) * pns  # Distribution d_t+n = (z, p(s_t+n, ·; θonline))
      argmax_indices_ns = dns.sum(2).argmax(1)  # Perform argmax action selection using online network: argmax_a[(z, p(s_t+n, a; θonline))]
      self.target_net.reset_noise()  # Sample new target net noise
      pns = self.target_net(next_states)  # Probabilities p(s_t+n, ·; θtarget)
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

    # Rainbow Q-learning loss
    rainbow_loss = -torch.sum(m * log_ps_a, 1)  # Cross-entropy loss (minimises DKL(m||p(s_t, a_t)))
    main_loss = (weights * rainbow_loss).mean()

    # Self-supervised learning loss (VICReg)
    ssl_loss = 0.0
    if hasattr(self.online_net, 'get_ssl_features'):
      # Get SSL features for both augmented views
      z1 = self.online_net.get_ssl_features(states)
      z2 = self.momentum_net.get_ssl_features(states)
      ssl_loss = self.compute_vicreg_loss(z1, z2)

    # Combined loss
    total_loss = main_loss + self.ssl_lambda * ssl_loss

    self.online_net.zero_grad()
    total_loss.backward()  
    clip_grad_norm_(self.online_net.parameters(), self.norm_clip)  
    self.optimiser.step()

    mem.update_priorities(idxs, rainbow_loss.detach().cpu().numpy())  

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
      param_k.data.copy_(momentum * param_k.data + (1.- momentum) * param_q.data) 

  # Save model parameters on current device (don't move model between devices)
  def save(self, path, name='model.pth'):
    torch.save(self.online_net.state_dict(), os.path.join(path, name))

  # Evaluates Q-value based on single state (no batch)
  def evaluate_q(self, state):
    with torch.no_grad():
      a = self.online_net(state.unsqueeze(0))
      return (a * self.support).sum(2).max(1)[0].item()

  def train(self):
    self.online_net.train()

  def eval(self):
    self.online_net.eval()
