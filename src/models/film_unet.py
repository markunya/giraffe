from pathlib import Path
from typing import Self

import torch
from pydantic import Field, PositiveInt, model_validator
from torch import nn

from src.models.base import BaseModel, BaseModelConfig
from src.models.patch_encoder import build_patch_encoder
from src.models.unet import UNet, UNetConfig


class FiLMUNetConfig(BaseModelConfig):
    backbone: UNetConfig = Field(default_factory=UNetConfig)
    checkpoint: Path | None = None
    freeze_backbone: bool = True
    encoder_checkpoint: Path | None = None
    freeze_encoder: bool = False
    encoder_channels: tuple[PositiveInt, ...] = Field(
        default=(16, 32, 64), min_length=1
    )
    norm_groups: int = Field(default=8, gt=0)
    film_init_std: float = Field(default=0.001, ge=0)

    @model_validator(mode="after")
    def validate_norm_groups(self) -> Self:
        if self.freeze_encoder and self.encoder_checkpoint is None:
            raise ValueError("A frozen encoder requires encoder_checkpoint")
        if any(channels % self.norm_groups for channels in self.encoder_channels):
            raise ValueError("encoder_channels must be divisible by norm_groups")
        return self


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
        if config.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

        channels = config.encoder_channels
        pair_channels = config.backbone.in_channels + config.backbone.out_channels
        self.encoder = build_patch_encoder(pair_channels, channels, config.norm_groups)

        blocks = [*self.backbone.encoder, *(block.conv_block for block in self.backbone.decoder)]
        self.film_heads = nn.ModuleList(
            nn.ModuleList(
                nn.Linear(channels[-1], 2 * layer.out_channels)
                for layer in block.layers if isinstance(layer, nn.Conv2d)
            )
            for block in blocks
        )
        if config.encoder_checkpoint is not None:
            state = torch.load(
                config.encoder_checkpoint.expanduser(), map_location="cpu", weights_only=True
            )
            # Contrastive checkpoints also contain a projector used only for InfoNCE.
            self.encoder.load_state_dict({
                key.removeprefix("encoder."): value
                for key, value in state["models"]["model"].items()
                if key.startswith("encoder.")
            }, strict=True)
        else:
            for layer in self.encoder.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(layer, nn.GroupNorm):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)
        if config.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

        for block_heads in self.film_heads:
            for head in block_heads:
                nn.init.normal_(head.weight, std=config.film_init_std)
                nn.init.zeros_(head.bias)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        if self.config.freeze_encoder:
            self.encoder.eval()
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
