from typing import Self

import torch
from pydantic import Field, PositiveInt, model_validator
from torch import nn

from src.models.base import BaseModel, BaseModelConfig
from src.models.patch_encoder import build_patch_encoder


class DegradationEncoderConfig(BaseModelConfig):
    encoder_channels: tuple[PositiveInt, ...] = Field(min_length=1)
    norm_groups: PositiveInt
    projection_hidden: PositiveInt
    projection_dim: PositiveInt

    @model_validator(mode="after")
    def validate_norm_groups(self) -> Self:
        if any(width % self.norm_groups for width in self.encoder_channels):
            raise ValueError("encoder_channels must be divisible by norm_groups")
        return self


class DegradationEncoder(BaseModel):
    def __init__(self, config: DegradationEncoderConfig):
        super().__init__()
        self.config = config
        self.encoder = build_patch_encoder(6, config.encoder_channels, config.norm_groups)
        self.projector = nn.Sequential(
            nn.Linear(config.encoder_channels[-1], config.projection_hidden),
            nn.ReLU(),
            nn.Linear(config.projection_hidden, config.projection_dim),
        )

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        """Embed aligned [degraded RGB, clean RGB] patches before projection."""
        return self.encoder(pairs)
