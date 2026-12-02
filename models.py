"""Stage A regression U-Net (thesis Module 2, Stage A).

Predicts a residual on top of the bilinearly upsampled coarse field, so the network only
has to learn the fine detail. Outputs 3 channels: T (deg C), RH (%), Tw (deg C).
FiLM conditioning on day-of-year lets one model serve every season.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FiLM(nn.Module):
    def __init__(self, cond_dim, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, 64), nn.SiLU(), nn.Linear(64, 2 * channels))

    def forward(self, x, cond):
        gamma, beta = self.net(cond).chunk(2, dim=1)
        return x * (1 + gamma[..., None, None]) + beta[..., None, None]


class Block(nn.Module):
    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.film = FiLM(cond_dim, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, cond):
        h = self.act(self.norm1(self.conv1(x)))
        h = self.film(h, cond)
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """in_ch = 3 coarse fields + static/extra channels; cond = (sin doy, cos doy)."""

    def __init__(self, in_ch=7, out_ch=3, base=32, cond_dim=2):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.e1 = Block(in_ch, c1, cond_dim)
        self.e2 = Block(c1, c2, cond_dim)
        self.e3 = Block(c2, c3, cond_dim)
        self.mid = Block(c3, c3, cond_dim)
        self.d3 = Block(c3 + c3, c2, cond_dim)
        self.d2 = Block(c2 + c2, c1, cond_dim)
        self.d1 = Block(c1 + c1, c1, cond_dim)
        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.head = nn.Conv2d(c1, out_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)   # start as "copy the coarse field"
        # fixed physical scaling for T (C), RH (%), Tw (C): keeps inputs near unit range
        self.register_buffer("mu", torch.tensor([30.0, 50.0, 22.0]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([6.0, 25.0, 5.0]).view(1, 3, 1, 1))

    def forward(self, x, cond):
        coarse = x[:, :3]
        x = torch.cat([(coarse - self.mu) / self.sd, x[:, 3:]], 1)
        e1 = self.e1(x, cond)
        e2 = self.e2(self.pool(e1), cond)
        e3 = self.e3(self.pool(e2), cond)
        m = self.mid(self.pool(e3), cond)
        d3 = self.d3(torch.cat([self.up(m), e3], 1), cond)
        d2 = self.d2(torch.cat([self.up(d3), e2], 1), cond)
        d1 = self.d1(torch.cat([self.up(d2), e1], 1), cond)
        return coarse + self.head(d1) * self.sd
