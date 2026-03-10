import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x, residual):
        if not self.training or self.drop_prob == 0:
            return x + residual
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x + residual * random_tensor / keep_prob


class SEBlock(nn.Module):
    def __init__(self, channels, mid_channels):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FiLMLayer(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.scale = nn.Linear(2, num_channels)
        self.shift = nn.Linear(2, num_channels)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.normal_(self.shift.weight, 0, 0.001)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x, features):
        scale = self.scale(features).unsqueeze(-1).unsqueeze(-1)
        shift = self.shift(features).unsqueeze(-1).unsqueeze(-1)
        scale = torch.tanh(scale) * 0.3
        shift = torch.tanh(shift) * 0.1
        return x * (1 + scale) + shift


class AttentionGate(nn.Module):
    def __init__(self, channels, inter_channels):
        super().__init__()
        self.W_gate = nn.Conv2d(channels, inter_channels, 1, bias=True)
        self.W_skip = nn.Conv2d(channels, inter_channels, 1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=True),
            nn.GroupNorm(1, 1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        attention = self.relu(g + s)
        attention = self.psi(attention)
        return skip * attention


class LearnableDownsample(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups):
        super().__init__()
        self.blur = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        with torch.no_grad():
            self.blur.weight.fill_(1.0 / 9.0)
        self.downsample = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups, out_channels)
        self.act = Mish()

    def forward(self, x):
        return self.act(self.norm(self.downsample(self.blur(x))))


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups, se_mid, film=False, dropout=0.0, stoch_depth=0.0):
        super().__init__()
        self.has_film = film
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            Mish(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
        )
        self.projection = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(groups, out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.se = SEBlock(out_ch, se_mid)
        if film:
            self.film = FiLMLayer(out_ch)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.stoch = StochasticDepth(stoch_depth) if stoch_depth > 0 else None
        self.act = Mish()

    def forward(self, x, extra=None):
        residual = self.projection(x)
        out = self.conv(x)
        if self.has_film and extra is not None:
            out = self.film(out, extra)
        out = self.se(out)
        out = self.stoch(residual, out) if self.stoch is not None else out + residual
        return self.dropout(self.act(out))
