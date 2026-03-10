import torch
import torch.nn as nn

from .layers import *


class ARUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc0 = ResBlock(1, 24, 24, 8)
        self.enc1 = ResBlock(48, 48, 24, 8, film=True)
        self.enc2 = ResBlock(96, 96, 32, 8, film=True, stoch_depth=0.01)
        self.enc3 = ResBlock(192, 192, 32, 12, film=True, stoch_depth=0.02)
        self.enc4 = ResBlock(384, 384, 32, 24, film=True, stoch_depth=0.03)
        self.enc5 = ResBlock(384, 384, 32, 24, film=True, stoch_depth=0.04)

        self.down0 = LearnableDownsample(24, 48, 24)
        self.down1 = LearnableDownsample(48, 96, 32)
        self.down2 = LearnableDownsample(96, 192, 32)
        self.down3 = LearnableDownsample(192, 384, 32)
        self.down4 = LearnableDownsample(384, 384, 32)

        self.bn_proj = nn.Sequential(nn.Linear(2, 384), nn.ReLU(inplace=True))
        self.bn_mix = nn.Sequential(
            nn.Conv2d(384, 768, 1, bias=False),
            nn.GroupNorm(32, 768),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(768, 384, 1, bias=False),
            nn.GroupNorm(32, 384),
        )
        self.bn_refine = nn.Sequential(
            nn.Conv2d(384, 384, 3, padding=1, groups=384, bias=False),
            nn.Conv2d(384, 384, 1, bias=False),
            nn.GroupNorm(32, 384),
            nn.ReLU(inplace=True),
        )
        self.bn_drop = nn.Dropout2d(0.1)

        self.ag0 = AttentionGate(384, 192)
        self.ag1 = AttentionGate(192, 96)
        self.ag2 = AttentionGate(96, 48)
        self.ag3 = AttentionGate(48, 24)
        self.ag4 = AttentionGate(24, 16)

        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(384, 384, 2, stride=2, bias=False),
            nn.GroupNorm(32, 384),
            Mish(),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(384, 192, 2, stride=2, bias=False),
            nn.GroupNorm(32, 192),
            Mish(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(192, 96, 2, stride=2, bias=False),
            nn.GroupNorm(32, 96),
            Mish(),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(96, 48, 2, stride=2, bias=False),
            nn.GroupNorm(24, 48),
            Mish(),
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(48, 24, 2, stride=2, bias=False),
            nn.GroupNorm(24, 24),
            Mish(),
        )

        self.dec0 = ResBlock(768, 384, 32, 24, film=True, dropout=0.1, stoch_depth=0.04)
        self.dec1 = ResBlock(384, 192, 32, 12, film=True, dropout=0.1, stoch_depth=0.03)
        self.dec2 = ResBlock(192, 96, 32, 8, film=True, dropout=0.1, stoch_depth=0.02)
        self.dec3 = ResBlock(96, 48, 24, 8, film=True, dropout=0.1, stoch_depth=0.01)
        self.dec4 = ResBlock(48, 24, 24, 8, film=True, dropout=0.1)

        self.final_conv = nn.Conv2d(24, 1, 1)
        nn.init.xavier_uniform_(self.final_conv.weight, gain=0.1)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, x, extra_vars):
        e0 = self.enc0(x)
        e1 = self.enc1(self.down0(e0), extra_vars)
        e2 = self.enc2(self.down1(e1), extra_vars)
        e3 = self.enc3(self.down2(e2), extra_vars)
        e4 = self.enc4(self.down3(e3), extra_vars)
        e5 = self.enc5(self.down4(e4), extra_vars)

        b = e5 + self.bn_proj(extra_vars).unsqueeze(-1).unsqueeze(-1).expand_as(e5)
        b = self.bn_drop(self.bn_refine(b + self.bn_mix(b)))

        u = self.up0(b)
        u = self.dec0(torch.cat([u, self.ag0(u, e4)], dim=1), extra_vars)
        u = self.up1(u)
        u = self.dec1(torch.cat([u, self.ag1(u, e3)], dim=1), extra_vars)
        u = self.up2(u)
        u = self.dec2(torch.cat([u, self.ag2(u, e2)], dim=1), extra_vars)
        u = self.up3(u)
        u = self.dec3(torch.cat([u, self.ag3(u, e1)], dim=1), extra_vars)
        u = self.up4(u)
        u = self.dec4(torch.cat([u, self.ag4(u, e0)], dim=1), extra_vars)
        return self.final_conv(u)
