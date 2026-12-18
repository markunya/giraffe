import torch
from pydantic import Field, PositiveInt
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from src.models.base import BaseModel, BaseModelConfig


class PatchGANConfig(BaseModelConfig):
    in_channels: PositiveInt = 6
    channels: tuple[PositiveInt, ...] = Field(default=(64, 128, 256, 512), min_length=1)


class PatchGAN(BaseModel):
    """Score local patches of a concatenated (source, candidate) image pair."""

    def __init__(self, config: PatchGANConfig):
        super().__init__()
        self.config = config
        layers = []
        in_channels = config.in_channels
        for index, width in enumerate(config.channels):
            stride = 1 if index == len(config.channels) - 1 else 2
            layers.extend([
                spectral_norm(nn.Conv2d(in_channels, width, 4, stride=stride, padding=1)),
                nn.LeakyReLU(0.2),
            ])
            in_channels = width
        layers.append(spectral_norm(nn.Conv2d(in_channels, 1, 4, padding=1)))
        self.layers = nn.Sequential(*layers)

    def forward(self, source: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat((source, candidate), dim=1))
