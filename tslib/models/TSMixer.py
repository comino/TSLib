import torch
import torch.nn as nn

from tslib.layers.StandardNorm import Normalize
from tslib.utils.revision import Corrected


def dense(n_in, n_out, bias=True):
    """A linear layer that starts as the authors' (Keras's Dense)."""
    layer = nn.Linear(n_in, n_out, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


class Norm(nn.Module):
    """The paper's 2D normalisation: each step of each channel over the batch, as the authors' Keras layer computes it.
    Unlike BatchNorm1d it keeps the variance over n, not n - 1, and takes a batch of one window."""

    def __init__(self, configs, eps=1e-3, momentum=0.01):
        super(Norm, self).__init__()
        size = configs.seq_len * configs.enc_in
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))
        self.register_buffer('running_mean', torch.zeros(size))
        self.register_buffer('running_var', torch.ones(size))

    def forward(self, x):
        # x: [B, L, D]
        flat = x.flatten(1)
        mean, var = self.running_mean, self.running_var
        if self.training:
            mean, var = flat.mean(0), flat.var(0, unbiased=False)
            self.running_mean.lerp_(mean.detach(), self.momentum)
            self.running_var.lerp_(var.detach(), self.momentum)
        return ((flat - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias).view(x.shape)


class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()

        self.norm1 = Norm(configs)
        self.temporal = nn.Sequential(
            dense(configs.seq_len, configs.seq_len),
            nn.ReLU(),
            nn.Dropout(configs.dropout)
        )

        self.norm2 = Norm(configs)
        self.channel = nn.Sequential(
            dense(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            dense(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [B, L, D]
        x = x + self.temporal(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.channel(self.norm2(x))

        return x


class Model(Corrected):
    corrected = "its blocks have the authors' normalisation, single layer over time and dropouts"

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.layer = configs.e_layers
        self.model = nn.ModuleList([ResBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.pred_len = configs.pred_len
        self.projection = dense(configs.seq_len, configs.pred_len)
        # reversible instance normalisation, as the paper's long-term forecasts have it
        self.norm = Normalize(configs.enc_in, affine=True) if getattr(configs, 'revin', 0) else None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):

        # x: [B, L, D]
        if self.norm:
            x_enc, statistics = self.norm(x_enc, 'norm')
        for i in range(self.layer):
            x_enc = self.model[i](x_enc)
        enc_out = self.projection(x_enc.transpose(1, 2)).transpose(1, 2)

        return self.norm(enc_out, 'denorm', statistics) if self.norm else enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')
