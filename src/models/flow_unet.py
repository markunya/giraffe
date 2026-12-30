import math
from typing import Self

import torch
from pydantic import Field, PositiveInt, model_validator
from torch import nn
from torch.nn import functional as F

from src.models.base import BaseModel, BaseModelConfig


class FlowUNetConfig(BaseModelConfig):
    channels: tuple[PositiveInt, ...] = Field(default=(64, 128, 192, 256), min_length=2)
    blocks_per_level: PositiveInt = 2
    attention_levels: tuple[int, ...] = (2, 3)
    heads: PositiveInt = 4
    norm_groups: PositiveInt = 32
    time_dim: int = Field(default=256, ge=2, multiple_of=2)
    dropout: float = Field(default=0.1, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_levels(self) -> Self:
        if any(c % self.norm_groups for c in self.channels):
            raise ValueError("Every channel width must be divisible by norm_groups")
        for i in self.attention_levels:
            if not 0 <= i < len(self.channels):
                raise ValueError(f"Unknown attention level {i}")
            if self.channels[i] % self.heads:
                raise ValueError(f"Width at level {i} must be divisible by heads")
        return self


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        frequencies = 1000 * torch.exp(-math.log(10000) * torch.arange(0, dim, 2) / dim)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        phase = t[:, None] * self.frequencies
        return self.mlp(torch.cat((phase.sin(), phase.cos()), dim=1))


class FlowResBlock(nn.Module):
    def __init__(self, in_channels: int, width: int, config: FlowUNetConfig):
        super().__init__()
        self.input = nn.Sequential(
            nn.GroupNorm(config.norm_groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, width, 3, padding=1),
        )
        self.norm = nn.GroupNorm(config.norm_groups, width, affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.time_dim, 2 * width))
        self.output = nn.Sequential(
            nn.SiLU(), nn.Dropout(config.dropout), nn.Conv2d(width, width, 3, padding=1)
        )
        self.skip = nn.Identity() if in_channels == width else nn.Conv2d(in_channels, width, 1)

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        scale, shift = self.modulation(time)[:, :, None, None].chunk(2, dim=1)
        hidden = self.norm(self.input(x)) * (1 + scale) + shift
        return self.skip(x) + self.output(hidden)


class SpatialAttention(nn.Module):
    def __init__(self, width: int, config: FlowUNetConfig):
        super().__init__()
        self.norm = nn.GroupNorm(config.norm_groups, width)
        self.attention = nn.MultiheadAttention(width, config.heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        output, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return x + output.transpose(1, 2).reshape_as(x)


class FlowLevel(nn.Module):
    def __init__(self, config: FlowUNetConfig, level: int, *, decoder: bool = False):
        super().__init__()
        width = config.channels[level]
        self.blocks = nn.ModuleList(
            FlowResBlock(2 * width if decoder and i == 0 else width, width, config)
            for i in range(config.blocks_per_level)
        )
        self.attention = (
            SpatialAttention(width, config) if level in config.attention_levels else nn.Identity()
        )
        self.attention_after = 0 if level == len(config.channels) - 1 else len(self.blocks) - 1

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            x = block(x, time)
            if i == self.attention_after:
                x = self.attention(x)
        return x


class FlowUNet(BaseModel):
    """Conditional RGB velocity field. Images are in [-1, 1], t is in [0, 1]."""

    def __init__(self, config: FlowUNetConfig):
        super().__init__()
        self.config = config
        widths = config.channels
        self.time = TimeEmbedding(config.time_dim)
        self.input = nn.Conv2d(10, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for level, (width, deeper) in enumerate(zip(widths, widths[1:])):
            self.encoder.append(FlowLevel(config, level))
            self.down.append(nn.Conv2d(width, deeper, 3, stride=2, padding=1))
            self.up.append(nn.Conv2d(deeper, width, 3, padding=1))
            self.decoder.append(FlowLevel(config, level, decoder=True))
        self.middle = FlowLevel(config, len(widths) - 1)
        self.output = nn.Sequential(
            nn.GroupNorm(config.norm_groups, widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], 3, 3, padding=1),
        )

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, distorted: torch.Tensor,
        hint: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or x.shape != distorted.shape or x.shape != hint.shape:
            raise ValueError("x, distorted and hint must have matching shapes [B, 3, H, W]")
        if mask.shape != x[:, :1].shape or t.shape != (x.shape[0],):
            raise ValueError("Expected mask [B, 1, H, W] and time [B]")
        time = self.time(t)
        mask = mask.to(x.dtype)
        x = self.input(torch.cat((x, distorted, hint * mask, mask), dim=1))
        skips = []
        for level, down in zip(self.encoder, self.down):
            x = level(x, time)
            skips.append(x)
            x = down(x)
        x = self.middle(x, time)
        for i in reversed(range(len(skips))):
            skip = skips[i]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.decoder[i](torch.cat((self.up[i](x), skip), dim=1), time)
        return self.output(x)

    @torch.inference_mode()
    def sample(
        self,
        distorted: torch.Tensor,
        hint: torch.Tensor,
        mask: torch.Tensor,
        *,
        steps: int = 32,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Euler sampling in eval mode. Inputs and outputs use [0, 1], True means known."""
        if self.training:
            raise RuntimeError("Call model.eval() before sampling")
        if steps < 1:
            raise ValueError("Sampling requires at least one step")
        if mask.dtype != torch.bool or mask.shape != distorted[:, :1].shape:
            raise ValueError("Expected a boolean mask [B, 1, H, W]")
        if noise is None:
            noise = torch.randn_like(distorted)
        if noise.shape != distorted.shape or hint.shape != distorted.shape:
            raise ValueError("Noise, hint and distorted images must have matching shapes")

        source = distorted * 2 - 1
        known = hint * 2 - 1
        x = torch.where(mask, known, noise)
        for i in range(steps):
            t = x.new_full((len(x),), i / steps)
            velocity = self(x, t, source, known, mask)
            x = torch.where(mask, known, x + velocity / steps)
        return torch.where(mask, hint, (x * 0.5 + 0.5).clamp(0, 1))
