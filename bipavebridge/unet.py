import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding for normalized continuous t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32 if in_ch >= 32 else 1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(32 if out_ch >= 32 else 1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        heads = min(num_heads, channels)
        while channels % heads != 0:
            heads -= 1
        self.norm = nn.GroupNorm(32 if channels >= 32 else 1, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x).flatten(2).transpose(1, 2)  # B, HW, C
        y, _ = self.attn(y, y, y, need_weights=False)
        y = y.transpose(1, 2).reshape(b, c, h, w)
        return x + y


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class SharedBridgeUNet(nn.Module):
    """U-Net from the paper: base 128, multipliers [1,2,4,4], 2 ResBlocks/stage,
    sinusoidal time embedding, attention at the two lowest-resolution stages,
    and two output heads (displacement and noise).
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 128,
        channel_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_levels: Sequence[int] | None = None,
    ):
        super().__init__()
        if attn_levels is None:
            attn_levels = (len(channel_mult) - 2, len(channel_mult) - 1)
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.time_dim = base_channels * 4

        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder stages
        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        stage_channels = []
        ch = base_channels
        for level, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for block_idx in range(num_res_blocks):
                blocks.append(ResBlock(ch if block_idx == 0 else out_ch, out_ch, self.time_dim))
                attns.append(AttentionBlock(out_ch) if level in attn_levels else nn.Identity())
            self.down_stages.append(nn.ModuleDict({"blocks": blocks, "attns": attns}))
            stage_channels.append(out_ch)
            ch = out_ch
            if level != len(channel_mult) - 1:
                self.downsamples.append(Downsample(ch))
            else:
                self.downsamples.append(nn.Identity())

        # Middle
        self.mid1 = ResBlock(ch, ch, self.time_dim)
        self.mid_attn = AttentionBlock(ch)
        self.mid2 = ResBlock(ch, ch, self.time_dim)

        # Decoder stages. One skip per resolution level (after the encoder stage).
        self.up_stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for rev_idx, level in enumerate(reversed(range(len(channel_mult)))):
            skip_ch = stage_channels[level]
            out_ch = base_channels * channel_mult[level]
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            # First block consumes the resolution-level skip.
            blocks.append(ResBlock(ch + skip_ch, out_ch, self.time_dim))
            attns.append(AttentionBlock(out_ch) if level in attn_levels else nn.Identity())
            for _ in range(num_res_blocks - 1):
                blocks.append(ResBlock(out_ch, out_ch, self.time_dim))
                attns.append(AttentionBlock(out_ch) if level in attn_levels else nn.Identity())
            self.up_stages.append(nn.ModuleDict({"blocks": blocks, "attns": attns}))
            ch = out_ch
            if level != 0:
                self.upsamples.append(Upsample(ch))
            else:
                self.upsamples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(32 if ch >= 32 else 1, ch)
        self.delta_head = nn.Conv2d(ch, in_channels, 3, padding=1)
        self.noise_head = nn.Conv2d(ch, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        temb = timestep_embedding(t, self.base_channels)
        temb = self.time_mlp(temb)

        h = self.in_conv(x)
        skips = []
        for stage, down in zip(self.down_stages, self.downsamples):
            for block, attn in zip(stage["blocks"], stage["attns"]):
                h = block(h, temb)
                h = attn(h)
            skips.append(h)
            h = down(h)

        h = self.mid1(h, temb)
        h = self.mid_attn(h)
        h = self.mid2(h, temb)

        for stage, up in zip(self.up_stages, self.upsamples):
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            for block, attn in zip(stage["blocks"], stage["attns"]):
                h = block(h, temb)
                h = attn(h)
            h = up(h)

        h = F.silu(self.out_norm(h))
        return self.delta_head(h), self.noise_head(h)
