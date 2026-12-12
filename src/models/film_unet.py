from pathlib import Path
from typing import Self

import torch
from pydantic import Field, PositiveInt, model_validator
from torch import nn

from src.models.base import BaseModel, BaseModelConfig
from src.models.unet import UNet, UNetConfig


class FiLMUNetConfig(BaseModelConfig):
    backbone: UNetConfig = Field(default_factory=UNetConfig)
    checkpoint: Path | None = None
    encoder_channels: tuple[PositiveInt, ...] = Field(
        default=(16, 32, 64), min_length=1
    )
    norm_groups: int = Field(default=8, gt=0)
    film_init_std: float = Field(default=0.001, ge=0)

    @model_validator(mode="after")
    def validate_norm_groups(self) -> Self:
        if any(channels % self.norm_groups for channels in self.encoder_channels):
            raise ValueError("encoder_channels must be divisible by norm_groups")
        return self


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, groups: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels and stride == 1 else
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_channels),
            )
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(x) + self.shortcut(x))


class FiLMUNet(BaseModel):
    def __init__(self, config: FiLMUNetConfig):
        super().__init__()
        self.config = config
        self.backbone = UNet(config.backbone)
        if config.checkpoint is not None:
            state = torch.load(
                config.checkpoint.expanduser(), map_location="cpu", weights_only=True
            )
            self.backbone.load_state_dict(state["models"]["model"], strict=True)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        channels = config.encoder_channels
        pair_channels = config.backbone.in_channels + config.backbone.out_channels
        layers: list[nn.Module] = [
            nn.Conv2d(pair_channels, channels[0], 3, padding=1, bias=False),
            nn.GroupNorm(config.norm_groups, channels[0]),
            nn.ReLU(),
        ]
        in_channels = channels[0]
        for index, out_channels in enumerate(channels):
            layers.append(ResidualBlock(
                in_channels, out_channels, stride=1 if index == 0 else 2,
                groups=config.norm_groups,
            ))
            in_channels = out_channels
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1)])
        self.encoder = nn.Sequential(*layers)

        blocks = [*self.backbone.encoder, *(block.conv_block for block in self.backbone.decoder)]
        self.film_heads = nn.ModuleList(
            nn.ModuleList(
                nn.Linear(channels[-1], 2 * layer.out_channels)
                for layer in block.layers if isinstance(layer, nn.Conv2d)
            )
            for block in blocks
        )
        for layer in self.encoder.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.GroupNorm):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
        for block_heads in self.film_heads:
            for head in block_heads:
                nn.init.normal_(head.weight, std=config.film_init_std)
                nn.init.zeros_(head.bias)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self,
        src: torch.Tensor,
        blurred_patch: torch.Tensor,
        clean_patch: torch.Tensor,
    ) -> torch.Tensor:
        embedding = self.encoder(torch.cat((blurred_patch, clean_patch), dim=1))
        film = [
            [head(embedding).chunk(2, dim=1) for head in block_heads]
            for block_heads in self.film_heads
        ]
        return self.backbone(src, film)
