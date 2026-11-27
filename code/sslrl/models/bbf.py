"""BBF (Bigger, Better, Faster) DQN Model Architecture."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from sslrl.utils.utils import weight_init


def renormalize(tensor):
    """Normalize tensor to [0, 1] range."""
    shape = tensor.shape
    tensor = tensor.view(tensor.shape[0], -1)
    max_value, _ = torch.max(tensor, -1, keepdim=True)
    min_value, _ = torch.min(tensor, -1, keepdim=True)
    return ((tensor - min_value) / (max_value - min_value + 1e-5)).view(shape)


class ResidualBlock(nn.Module):
    """Residual block for IMPALA CNN."""

    def __init__(self, channels, act=nn.ReLU()):
        super().__init__()
        self.act = act
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        residual = x
        out = self.act(x)
        out = self.conv1(out)
        out = self.act(out)
        out = self.conv2(out)
        return out + residual


class IMPALA_Block(nn.Module):
    """IMPALA CNN block with residual connections."""

    def __init__(self, in_channels, out_channels, act=nn.ReLU()):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res1 = ResidualBlock(out_channels, act)
        self.res2 = ResidualBlock(out_channels, act)
        self.act = act

    def forward(self, x):
        x = self.conv(x)
        x = self.maxpool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x


class IMPALA_Resnet(nn.Module):
    """IMPALA ResNet encoder for Atari frames."""

    def __init__(self, in_channels=12, scale_width=4, act=nn.ReLU()):
        super().__init__()
        self.block1 = IMPALA_Block(in_channels, 16 * scale_width, act)
        self.block2 = IMPALA_Block(16 * scale_width, 32 * scale_width, act)
        self.block3 = IMPALA_Block(32 * scale_width, 32 * scale_width, act)
        self.act = act

        self.apply(weight_init)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.act(x)
        return x


class DQN_Conv(nn.Module):
    """Convolutional layer for transition model."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, act=nn.ReLU()):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.act = act

    def forward(self, x):
        return self.act(self.conv(x))


class MLP(nn.Module):
    """Multi-layer perceptron."""

    def __init__(self, in_dim, out_hiddens, med_hiddens=None, layers=1, in_act=None, last_init=None):
        super().__init__()
        self.in_act = in_act

        if med_hiddens is None:
            med_hiddens = out_hiddens

        layer_list = []
        current_dim = in_dim

        for i in range(layers):
            if i == layers - 1:
                layer_list.append(nn.Linear(current_dim, out_hiddens))
            else:
                layer_list.append(nn.Linear(current_dim, med_hiddens))
                layer_list.append(nn.ReLU())
                current_dim = med_hiddens

        self.net = nn.Sequential(*layer_list)

        if last_init is not None:
            self.apply(last_init)

    def forward(self, x):
        if self.in_act is not None:
            x = self.in_act(x)
        return self.net(x)


class BBF_DQN(nn.Module):
    """BBF DQN model with SPR (Self-Predictive Representations).

    Combines:
    - IMPALA ResNet encoder
    - Transition model for future state prediction
    - Projection and prediction heads for SPR
    - Dueling DQN with distributional RL (C51)
    """

    def __init__(self, n_actions, hiddens=2048, scale_width=4, n_atoms=51, Vmin=-10, Vmax=10, in_channels=12, device='cuda'):
        super().__init__()
        self.device = device
        self.support = torch.linspace(Vmin, Vmax, n_atoms).to(device)
        self.n_actions = n_actions
        self.hiddens = hiddens
        self.scale_width = scale_width
        self.act = nn.ReLU()

        # Encoder CNN
        self.encoder_cnn = IMPALA_Resnet(in_channels=in_channels, scale_width=scale_width, act=self.act)

        # Calculate flattened size: (84x84 -> 11x11 after 3 maxpool layers) * 32*scale_width channels
        flatten_size = 11 * 11 * 32 * scale_width

        # Projection and prediction heads for SPR
        self.projection = MLP(flatten_size, out_hiddens=hiddens, med_hiddens=hiddens, layers=1)
        self.prediction = MLP(hiddens, out_hiddens=hiddens, layers=1, last_init=weight_init)

        # Transition model for SPR
        self.transition = nn.Sequential(
            DQN_Conv(32*scale_width+n_actions, 32*scale_width, 3, 1, 1, act=self.act),
            DQN_Conv(32*scale_width, 32*scale_width, 3, 1, 1, act=self.act)
        )

        # Dueling DQN heads
        self.a = MLP(hiddens, out_hiddens=n_actions*n_atoms, layers=1, in_act=self.act, last_init=weight_init)
        self.v = MLP(hiddens, out_hiddens=n_atoms, layers=1, in_act=self.act, last_init=weight_init)

    def forward(self, X, y_action, n):
        """Forward pass with variable n-step prediction."""
        X, z = self.encode(X)
        q, action = self.q_head(X)
        z_pred = self.get_transition(z, y_action, n)
        return q, action, X[:,1:].clone().detach(), z_pred

    def env_step(self, X):
        """Get action for environment step."""
        with torch.no_grad():
            X, _ = self.encode(X)
            _, action = self.q_head(X)
            return action.detach()

    def encode(self, X):
        """Encode frames to latent representation."""
        batch, seq = X.shape[:2]
        self.batch = batch
        self.seq = seq
        X = self.encoder_cnn(X.contiguous().view(self.batch*self.seq, *X.shape[2:]))
        X = renormalize(X).contiguous().view(self.batch, self.seq, *X.shape[-3:])
        z = X.clone()
        X = X.flatten(-3, -1)
        X = self.projection(X)
        return X, z

    def get_transition(self, z, action, n):
        """Predict future latent states using transition model."""
        z = z.contiguous().view(-1, *z.shape[-3:])

        action = F.one_hot(action.clone(), self.n_actions).view(-1, self.n_actions)
        action = action.view(-1, n, self.n_actions, 1, 1).expand(-1, n, self.n_actions, *z.shape[-2:])

        # First prediction
        z_pred = torch.cat((z, action[:,0]), 1)
        z_pred = self.transition(z_pred)
        z_pred = renormalize(z_pred)
        z_preds = [z_pred.clone()]

        # Recurrent predictions for remaining steps
        for k in range(1, n):
            z_pred = torch.cat((z_pred, action[:,k]), 1)
            z_pred = self.transition(z_pred)
            z_pred = renormalize(z_pred)
            z_preds.append(z_pred.clone())

        z_pred = torch.stack(z_preds, 1)
        z_pred = self.projection(z_pred.flatten(-3, -1)).view(self.batch, n, -1)
        z_pred = self.prediction(z_pred)

        return z_pred

    def q_head(self, X):
        """Compute Q-values and select action."""
        q = self.dueling_dqn(X)
        action = (q * self.support).sum(-1).argmax(-1)
        return q, action

    def get_max_action(self, X):
        """Get greedy action."""
        with torch.no_grad():
            X, _ = self.encode(X)
            q = self.dueling_dqn(X)
            action = (q * self.support).sum(-1).argmax(-1)
            return action

    def evaluate(self, X, action):
        """Evaluate Q-values for given actions."""
        with torch.no_grad():
            X, _ = self.encode(X)
            q = self.dueling_dqn(X)
            action = action[:,:,None,None].expand_as(q)[:,:,0][:,:,None]
            q = q.gather(-2, action)
            return q

    def dueling_dqn(self, X):
        """Dueling DQN architecture."""
        X = F.relu(X)
        a = self.a(X).view(self.batch, -1, self.n_actions, self.support.shape[0])
        v = self.v(X).view(self.batch, -1, 1, self.support.shape[0])
        q = v + a - a.mean(-2, keepdim=True)
        q = F.softmax(q, -1)
        return q

    def network_ema(self, rand_network, target_network, alpha=0.5):
        """Exponential moving average for network parameters."""
        for param, param_target in zip(rand_network.parameters(), target_network.parameters()):
            param_target.data = alpha * param_target.data + (1 - alpha) * param.data.clone()

    def hard_reset(self, random_model, alpha=0.5):
        """Periodic hard reset of network parameters."""
        with torch.no_grad():
            self.network_ema(random_model.encoder_cnn, self.encoder_cnn, alpha)
            self.network_ema(random_model.transition, self.transition, alpha)
            self.network_ema(random_model.projection, self.projection, 0)
            self.network_ema(random_model.prediction, self.prediction, 0)
            self.network_ema(random_model.a, self.a, 0)
            self.network_ema(random_model.v, self.v, 0)
