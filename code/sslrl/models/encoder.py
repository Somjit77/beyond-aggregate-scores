import torch
import torch.nn as nn

from sslrl.models.bbf import IMPALA_Resnet, renormalize as bbf_renormalize


def tie_weights(src, trg):
    assert type(src) == type(trg)
    trg.weight = src.weight
    trg.bias = src.bias


# for 84 x 84 inputs
OUT_DIM = {2: 39, 4: 35, 6: 31}
# for 64 x 64 inputs
OUT_DIM_64 = {2: 29, 4: 25, 6: 21}


def _compute_out_dim(input_size: int, num_layers: int) -> int:
    """Compute conv feature map size for arbitrary square input."""
    size = input_size
    # first layer: stride 2, kernel 3
    size = (size - 3) // 2 + 1
    # remaining layers: stride 1, kernel 3
    for _ in range(num_layers - 1):
        size = (size - 3) // 1 + 1
    return size


class PixelEncoder(nn.Module):
    """Convolutional encoder of pixels observations."""
    def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32,output_logits=False):
        super().__init__()

        assert len(obs_shape) == 3
        self.obs_shape = obs_shape
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.num_filters = num_filters

        self.convs = nn.ModuleList(
            [nn.Conv2d(obs_shape[0], num_filters, 3, stride=2)]
        )
        for i in range(num_layers - 1):
            self.convs.append(nn.Conv2d(num_filters, num_filters, 3, stride=1))

        if obs_shape[-1] == 64:
            out_dim = OUT_DIM_64[num_layers]
        elif obs_shape[-1] == 84:
            out_dim = OUT_DIM[num_layers]
        else:
            out_dim = _compute_out_dim(obs_shape[-1], num_layers)
        self.out_dim = out_dim
        self.fc = nn.Linear(num_filters * out_dim * out_dim, self.feature_dim)
        self.ln = nn.LayerNorm(self.feature_dim)

        self.outputs = dict()
        self.output_logits = output_logits

    def reparameterize(self, mu, logstd):
        std = torch.exp(logstd)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward_conv_map(self, obs):
        obs = obs / 255.
        self.outputs['obs'] = obs

        conv = torch.relu(self.convs[0](obs))
        self.outputs['conv1'] = conv

        for i in range(1, self.num_layers):
            conv = torch.relu(self.convs[i](conv))
            self.outputs['conv%s' % (i + 1)] = conv

        return conv

    def forward_conv(self, obs):
        conv = self.forward_conv_map(obs)
        h = conv.view(conv.size(0), -1)
        return h

    def forward(self, obs, detach=False):
        h = self.forward_conv(obs)

        if detach:
            h = h.detach()

        h_fc = self.fc(h)
        self.outputs['fc'] = h_fc

        h_norm = self.ln(h_fc)
        self.outputs['ln'] = h_norm

        if self.output_logits:
            out = h_norm
        else:
            out = torch.tanh(h_norm)
            self.outputs['tanh'] = out

        return out

    def copy_conv_weights_from(self, source):
        """Tie convolutional layers"""
        # only tie conv layers
        for i in range(self.num_layers):
            tie_weights(src=source.convs[i], trg=self.convs[i])

    def log(self, L, step, log_freq):
        if step % log_freq != 0:
            return

        for k, v in self.outputs.items():
            L.log_histogram('train_encoder/%s_hist' % k, v, step)
            if len(v.shape) > 2:
                L.log_image('train_encoder/%s_img' % k, v[0], step)

        for i in range(self.num_layers):
            L.log_param('train_encoder/conv%s' % (i + 1), self.convs[i], step)
        L.log_param('train_encoder/fc', self.fc, step)
        L.log_param('train_encoder/ln', self.ln, step)


class BBFImpalaEncoder(nn.Module):
    """IMPALA-style encoder carrying the visual backbone idea from BBF."""

    def __init__(self, obs_shape, feature_dim, num_layers=4, num_filters=4, output_logits=False):
        super().__init__()

        assert len(obs_shape) == 3
        self.obs_shape = obs_shape
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.scale_width = num_filters
        self.num_filters = num_filters
        self.output_logits = output_logits

        self.impala = IMPALA_Resnet(in_channels=obs_shape[0], scale_width=self.scale_width)
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            conv = self.impala(dummy)
        self.out_shape = conv.shape[1:]
        self.fc = nn.Linear(int(conv[0].numel()), self.feature_dim)
        self.ln = nn.LayerNorm(self.feature_dim)
        self.outputs = dict()

    def forward_conv_map(self, obs):
        obs = obs / 255.0
        self.outputs['obs'] = obs
        conv = self.impala(obs)
        conv = bbf_renormalize(conv)
        self.outputs['conv_map'] = conv
        return conv

    def forward_conv(self, obs):
        conv = self.forward_conv_map(obs)
        return conv.reshape(conv.size(0), -1)

    def forward(self, obs, detach=False):
        h = self.forward_conv(obs)

        if detach:
            h = h.detach()

        h_fc = self.fc(h)
        self.outputs['fc'] = h_fc

        h_norm = self.ln(h_fc)
        self.outputs['ln'] = h_norm

        if self.output_logits:
            out = h_norm
        else:
            out = torch.tanh(h_norm)
            self.outputs['tanh'] = out

        return out

    def copy_conv_weights_from(self, source):
        src_convs = [module for module in source.impala.modules() if isinstance(module, nn.Conv2d)]
        trg_convs = [module for module in self.impala.modules() if isinstance(module, nn.Conv2d)]
        if len(src_convs) != len(trg_convs):
            raise ValueError("IMPALA encoders do not have matching conv structures for weight tying")
        for src, trg in zip(src_convs, trg_convs):
            tie_weights(src=src, trg=trg)

    def log(self, L, step, log_freq):
        if step % log_freq != 0:
            return

        for k, v in self.outputs.items():
            L.log_histogram('train_encoder/%s_hist' % k, v, step)
            if len(v.shape) > 2:
                L.log_image('train_encoder/%s_img' % k, v[0], step)

        conv_idx = 1
        for module in self.impala.modules():
            if isinstance(module, nn.Conv2d):
                L.log_param(f'train_encoder/impala_conv{conv_idx}', module, step)
                conv_idx += 1
        L.log_param('train_encoder/fc', self.fc, step)
        L.log_param('train_encoder/ln', self.ln, step)


class IdentityEncoder(nn.Module):
    def __init__(self, obs_shape, feature_dim, num_layers, num_filters,*args):
        super().__init__()

        assert len(obs_shape) == 1
        self.feature_dim = obs_shape[0]

    def forward(self, obs, detach=False):
        return obs

    def copy_conv_weights_from(self, source):
        pass

    def log(self, L, step, log_freq):
        pass


_AVAILABLE_ENCODERS = {'pixel': PixelEncoder, 'bbf_impala': BBFImpalaEncoder, 'identity': IdentityEncoder}


def make_encoder(
    encoder_type, obs_shape, feature_dim, num_layers, num_filters, output_logits=False
):
    assert encoder_type in _AVAILABLE_ENCODERS
    return _AVAILABLE_ENCODERS[encoder_type](
        obs_shape, feature_dim, num_layers, num_filters, output_logits
    )
