import math
import torch
from torch import nn
from torch.nn import functional as F


def _infer_conv_output_size(convs, in_channels, resolution, fallback):
  """Compute the flattened conv output size for a given input resolution.

  The canonical/data-efficient sizes (3136/576) are correct for the 84x84 Atari
  observations and are returned unchanged for them, so existing Atari behaviour
  is bit-identical. Other resolutions (e.g. 64x64 Procgen frames) are inferred
  by a single dummy forward pass.
  """
  if resolution == 84:
    return fallback
  with torch.no_grad():
    dummy = torch.zeros(1, in_channels, resolution, resolution)
    return int(convs(dummy).numel())



def _canonical_decoder(history_length, resolution):
  """Reconstruction decoder for the canonical conv stack.

  84x84 (Atari): the original decoder, unchanged, 7x7 -> 84x84.
  64x64 (Procgen): 4x4 -> 64x64 with the same depth and channel widths
  (64, 32, 32, history_length); only kernel/stride/padding differ, as required
  to reach the target resolution.
  """
  if resolution == 84:
    return nn.Sequential(nn.ConvTranspose2d(64, 64, 4, stride=4, padding=0), nn.ReLU(),
                         nn.ConvTranspose2d(64, 32, 3, stride=3, padding=0), nn.ReLU(),
                         nn.ConvTranspose2d(32, 32, 3, stride=1, padding=0), nn.ReLU(),
                         nn.ConvTranspose2d(32, history_length, 3, stride=1, padding=2))
  if resolution == 64:
    return nn.Sequential(nn.ConvTranspose2d(64, 64, 4, stride=4, padding=0), nn.ReLU(),
                         nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
                         nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),
                         nn.ConvTranspose2d(32, history_length, 3, stride=1, padding=1))
  raise NotImplementedError(f"No reconstruction decoder defined for resolution {resolution}")


# Factorised NoisyLinear layer with bias
class NoisyLinear(nn.Module):
  def __init__(self, in_features, out_features, std_init=0.5):
    super(NoisyLinear, self).__init__()
    self.module_name = 'noisy_linear'
    self.in_features = in_features
    self.out_features = out_features
    self.std_init = std_init
    self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
    self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
    self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
    self.bias_mu = nn.Parameter(torch.empty(out_features))
    self.bias_sigma = nn.Parameter(torch.empty(out_features))
    self.register_buffer('bias_epsilon', torch.empty(out_features))
    self.reset_parameters()
    self.reset_noise()

  def reset_parameters(self):
    mu_range = 1 / math.sqrt(self.in_features)
    self.weight_mu.data.uniform_(-mu_range, mu_range)
    self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
    self.bias_mu.data.uniform_(-mu_range, mu_range)
    self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

  def _scale_noise(self, size):
    x = torch.randn(size)
    return x.sign().mul_(x.abs().sqrt_())

  def reset_noise(self):
    epsilon_in = self._scale_noise(self.in_features)
    epsilon_out = self._scale_noise(self.out_features)
    self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
    self.bias_epsilon.copy_(epsilon_out)

  def forward(self, input):
    if self.training:
      return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon, self.bias_mu + self.bias_sigma * self.bias_epsilon)
    else:
      return F.linear(input, self.weight_mu, self.bias_mu)


class DQN(nn.Module):
  def __init__(self, args, action_space):
    super(DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

  def forward(self, x, log=False):
    x = self.convs(x)
    x = x.view(-1, self.conv_output_size)
    v = self.fc_z_v(F.relu(self.fc_h_v(x)))  # Value stream
    a = self.fc_z_a(F.relu(self.fc_h_a(x)))  # Advantage stream
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams
    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  # Log probabilities with action over second dimension
    else:
      q = F.softmax(q, dim=2)  # Probabilities with action over second dimension
    return q

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()
        
class CURL_DQN(nn.Module):
  def __init__(self, args, action_space):
    super(CURL_DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

    self.layer_norm_1 = nn.LayerNorm(args.hidden_size)
    self.layer_norm_2 = nn.LayerNorm(128)

    self.W_h = nn.Parameter(torch.rand(self.conv_output_size, args.hidden_size))
    self.W_c = nn.Parameter(torch.rand(args.hidden_size, 128))
    self.b_h = nn.Parameter(torch.zeros(args.hidden_size))
    self.b_c = nn.Parameter(torch.zeros(128))
    self.W = nn.Parameter(torch.rand(128, 128))

  def forward(self, x, log=False):
    x = self.convs(x)
    x = x.view(-1, self.conv_output_size)
    v = self.fc_z_v(F.relu(self.fc_h_v(x)))  # Value stream
    a = self.fc_z_a(F.relu(self.fc_h_a(x)))  # Advantage stream
    h = torch.matmul(x, self.W_h) + self.b_h # Contrastive head
    h = F.relu(self.layer_norm_1(h))
    h = torch.matmul(h, self.W_c) + self.b_c # Contrastive head
    h = self.layer_norm_2(h)
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams
    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  # Log probabilities with action over second dimension
    else:
      q = F.softmax(q, dim=2)  # Probabilities with action over second dimension
    return q, h

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()
  
class SSL_DQN(nn.Module):
  def __init__(self, args, action_space):
    super(SSL_DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space
    self.ssl_type = args.ssl_type

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

    if (getattr(args, 'obs_resolution', 84) != 84 and args.architecture != 'canonical'
        and args.ssl_type in ('state', 'next_state')):
      raise NotImplementedError('Non-84 reconstruction decoders exist only for the canonical architecture')
    if args.ssl_type == 'reward':
      output_size = 1
      self.aux_pred = nn.Sequential(nn.Linear(self.conv_output_size, 32), nn.Linear(32, output_size))
    elif args.ssl_type == 'state':
      if args.architecture == 'canonical':
        self.aux_pred = _canonical_decoder(args.history_length, getattr(args, 'obs_resolution', 84))
      elif args.architecture == 'data-efficient':
        self.aux_pred = nn.Sequential(nn.ConvTranspose2d(64, 32, 6, stride=5, padding=0), nn.ReLU(),
                                  nn.ConvTranspose2d(32, 32, 5, stride=5, padding=0), nn.ReLU(),
                                  nn.ConvTranspose2d(32, args.history_length, 5, stride=1, padding=0))
    elif args.ssl_type == 'next_state':
      self.action_transform = nn.Linear(1, self.conv_output_size)
      if args.architecture == 'canonical':
        self.aux_pred = _canonical_decoder(args.history_length, getattr(args, 'obs_resolution', 84))
      elif args.architecture == 'data-efficient':
        self.aux_pred = nn.Sequential(nn.ConvTranspose2d(64, 32, 6, stride=5, padding=0), nn.ReLU(),
                                  nn.ConvTranspose2d(32, 32, 5, stride=5, padding=0), nn.ReLU(),
                                  nn.ConvTranspose2d(32, args.history_length, 5, stride=1, padding=0))
    else:
      raise ValueError('SSL method undefined')



  def forward(self, x, a, log=False):
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)
    if a is not None:
      if self.ssl_type == 'reward':
        aux_out = self.aux_pred(x_flatten)
      elif self.ssl_type == 'state':
        aux_out = self.aux_pred(x)
      #action conditional video prediction: https://arxiv.org/pdf/1507.08750.pdf
      elif self.ssl_type == 'next_state':
        orig_size = x.shape
        a = torch.unsqueeze(a.to(torch.float), dim=1)
        a_f = self.action_transform(a)
        xa_f = torch.multiply(a_f, x_flatten)
        xa_f = xa_f.view(orig_size)
        aux_out = self.aux_pred(x)
      else:
        raise ValueError('SSL method undefined')
    else:
      aux_out = None
    v = self.fc_z_v(F.relu(self.fc_h_v(x_flatten)))  # Value stream
    a = self.fc_z_a(F.relu(self.fc_h_a(x_flatten)))  # Advantage stream
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams
    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  # Log probabilities with action over second dimension
    else:
      q = F.softmax(q, dim=2)  # Probabilities with action over second dimension
    return q, aux_out

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()


class UlEncoderModel(nn.Module):
  """UL encoder for ATC contrastive learning - matches rlpyt implementation"""
  def __init__(self, conv, latent_size, conv_out_size):
    super().__init__()
    self.conv = conv  # Shared conv layers from main DQN
    self.projection = nn.Linear(conv_out_size, latent_size)

  def forward(self, x):
    conv_out = self.conv(x)
    conv_flat = conv_out.view(conv_out.size(0), -1)
    latent = self.projection(conv_flat)
    return latent, conv_out


class ContrastModel(nn.Module):
  """Contrastive model for ATC - matches rlpyt implementation"""
  def __init__(self, latent_size, anchor_hidden_sizes):
    super().__init__()
    if anchor_hidden_sizes is not None:
      self.anchor_mlp = nn.Sequential(
        nn.Linear(latent_size, anchor_hidden_sizes),
        nn.ReLU(),
        nn.Linear(anchor_hidden_sizes, latent_size)
      )
    else:
      self.anchor_mlp = None
    self.W = nn.Linear(latent_size, latent_size, bias=False)

  def forward(self, anchor, positive):
    if self.anchor_mlp is not None:
      anchor = anchor + self.anchor_mlp(anchor)  # Skip connection helps
    pred = self.W(anchor)
    logits = torch.matmul(pred, positive.T)
    logits = logits - torch.max(logits, dim=1, keepdim=True)[0]  # Normalize
    return logits


class ATC_DQN(nn.Module):
  """ATC-enabled Rainbow DQN - uses standard DQN with shared conv layers for UL"""
  def __init__(self, args, action_space):
    super(ATC_DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)

    # Standard Rainbow Q-value heads
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

  def forward(self, x, log=False):
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)

    # Standard Rainbow Q-value computation
    v = self.fc_z_v(F.relu(self.fc_h_v(x_flatten)))  # Value stream
    a = self.fc_z_a(F.relu(self.fc_h_a(x_flatten)))  # Advantage stream
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams

    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  # Log probabilities with action over second dimension
    else:
      q = F.softmax(q, dim=2)  # Probabilities with action over second dimension

    return q

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()


class BarlowTwins_DQN(nn.Module):
  """Barlow Twins enabled Rainbow DQN"""
  def __init__(self, args, action_space):
    super(BarlowTwins_DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space
    self.ssl_latent_dim = getattr(args, 'ssl_latent_dim', 128)
    self.ssl_proj_dim = getattr(args, 'ssl_proj_dim', 64)

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)

    # Standard Rainbow Q-value heads
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

    # Barlow Twins SSL head
    self.ssl_head = nn.Sequential(
      nn.Linear(self.conv_output_size, self.ssl_latent_dim),
      nn.BatchNorm1d(self.ssl_latent_dim),
      nn.ReLU(),
      nn.Linear(self.ssl_latent_dim, self.ssl_latent_dim),
      nn.BatchNorm1d(self.ssl_latent_dim),
      nn.ReLU(),
      nn.Linear(self.ssl_latent_dim, self.ssl_proj_dim)
    )
    
    # Normalization layer for representations (used in cross-correlation matrix computation)
    # Following original Barlow Twins implementation: BatchNorm1d with affine=False
    self.bn = nn.BatchNorm1d(self.ssl_proj_dim, affine=False)

  def forward(self, x, log=False):
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)

    # Standard Rainbow Q-value computation
    v = self.fc_z_v(F.relu(self.fc_h_v(x_flatten)))  
    a = self.fc_z_a(F.relu(self.fc_h_a(x_flatten)))  
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams

    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  
    else:
      q = F.softmax(q, dim=2)  

    return q

  def get_ssl_features(self, x):
    """Get SSL features for self-supervised learning"""
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)
    return self.ssl_head(x_flatten)

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()


class VICReg_DQN(nn.Module):
  """VICReg enabled Rainbow DQN"""
  def __init__(self, args, action_space):
    super(VICReg_DQN, self).__init__()
    self.atoms = args.atoms
    self.action_space = action_space
    self.ssl_latent_dim = getattr(args, 'ssl_latent_dim', 128)
    self.ssl_proj_dim = getattr(args, 'ssl_proj_dim', 64)

    if args.architecture == 'canonical':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 8, stride=4, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, stride=2, padding=0), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=1, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 3136)
    elif args.architecture == 'data-efficient':
      self.convs = nn.Sequential(nn.Conv2d(args.history_length, 32, 5, stride=5, padding=0), nn.ReLU(),
                                 nn.Conv2d(32, 64, 5, stride=5, padding=0), nn.ReLU())
      self.conv_output_size = _infer_conv_output_size(
          self.convs, args.history_length,
          getattr(args, 'obs_resolution', 84), 576)

    # Standard Rainbow Q-value heads
    self.fc_h_v = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_h_a = NoisyLinear(self.conv_output_size, args.hidden_size, std_init=args.noisy_std)
    self.fc_z_v = NoisyLinear(args.hidden_size, self.atoms, std_init=args.noisy_std)
    self.fc_z_a = NoisyLinear(args.hidden_size, action_space * self.atoms, std_init=args.noisy_std)

    # VICReg SSL head
    self.ssl_head = nn.Sequential(
      nn.Linear(self.conv_output_size, self.ssl_latent_dim),
      nn.BatchNorm1d(self.ssl_latent_dim),
      nn.ReLU(),
      nn.Linear(self.ssl_latent_dim, self.ssl_latent_dim),
      nn.BatchNorm1d(self.ssl_latent_dim),
      nn.ReLU(),
      nn.Linear(self.ssl_latent_dim, self.ssl_proj_dim)
    )

  def forward(self, x, log=False):
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)

    # Standard Rainbow Q-value computation
    v = self.fc_z_v(F.relu(self.fc_h_v(x_flatten)))  # Value stream
    a = self.fc_z_a(F.relu(self.fc_h_a(x_flatten)))  # Advantage stream
    v, a = v.view(-1, 1, self.atoms), a.view(-1, self.action_space, self.atoms)
    q = v + a - a.mean(1, keepdim=True)  # Combine streams

    if log:  # Use log softmax for numerical stability
      q = F.log_softmax(q, dim=2)  
    else:
      q = F.softmax(q, dim=2)  

    return q

  def get_ssl_features(self, x):
    """Get SSL features for self-supervised learning"""
    x = self.convs(x)
    x_flatten = x.view(-1, self.conv_output_size)
    return self.ssl_head(x_flatten)

  def reset_noise(self):
    for name, module in self.named_children():
      if 'fc' in name:
        module.reset_noise()