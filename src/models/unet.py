from collections.abc import Sequence
from pathlib import Path

import torch
from pydantic import Field, PositiveInt, field_validator
from torch import nn

from src.models.base import BaseModel, BaseModelConfig


FiLMParams = tuple[torch.Tensor, torch.Tensor]


class UNetConfig(BaseModelConfig):
    checkpoint: Path | None = None
    in_channels: int = Field(default=3, gt=0)
    out_channels: int = Field(
        default_factory=lambda data: data["in_channels"],
        gt=0,
    )
    channels: tuple[PositiveInt, ...] = Field(
        default=(64, 128, 256, 512),
        min_length=1,
    )
    kernel_size: int = Field(default=3, gt=0)

    @field_validator("kernel_size")
    @classmethod
    def validate_odd_kernel(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("kernel_size must be odd")
        return value


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ):
        super().__init__()

        padding = kernel_size // 2

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
            ),
        )

    def forward(
        self, x: torch.Tensor, film: Sequence[FiLMParams] | None = None
    ) -> torch.Tensor:
        if film is None:
            return self.layers(x)
        if len(film) != sum(isinstance(layer, nn.Conv2d) for layer in self.layers):
            raise ValueError("Each convolution requires one FiLM parameter pair")
        parameters = iter(film)
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                gamma, beta = next(parameters)
                x = (1 + gamma[:, :, None, None]) * x + beta[:, :, None, None]
        return x


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        kernel_size: int,
    ):
        super().__init__()

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=2,
                stride=2,
            ),
            nn.ReLU(),
        )
        self.conv_block = ConvBlock(
            in_channels=out_channels + skip_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        film: Sequence[FiLMParams] | None = None,
    ) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat((x, skip), dim=1)
        return self.conv_block(x, film)


class UNet(BaseModel):
    def __init__(self, config: UNetConfig):
        super().__init__()

        self.config = config
        self.input_divisor = 2 ** (len(config.channels) - 1)

        encoder_inputs = (config.in_channels,) + config.channels[:-1]

        self.encoder = nn.ModuleList(
            ConvBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=config.kernel_size,
            )
            for in_channels, out_channels in zip(
                encoder_inputs,
                config.channels,
            )
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.decoder = nn.ModuleList(
            UpBlock(
                in_channels=config.channels[i],
                skip_channels=config.channels[i - 1],
                out_channels=config.channels[i - 1],
                kernel_size=config.kernel_size,
            )
            for i in range(len(config.channels) - 1, 0, -1)
        )

        self.output = nn.Conv2d(
            config.channels[0],
            config.out_channels,
            kernel_size=1,
        )

        if config.checkpoint is not None:
            self.load_regression_weights(config.checkpoint)

    def load_regression_weights(self, path: Path) -> None:
        state = torch.load(path.expanduser(), map_location="cpu", weights_only=True)
        self.load_state_dict(state["models"]["model"], strict=True)

    def forward(
        self,
        x: torch.Tensor,
        film: Sequence[Sequence[FiLMParams]] | None = None,
    ) -> torch.Tensor:
        if film is not None and len(film) != len(self.encoder) + len(self.decoder):
            raise ValueError("Each encoder/decoder block requires its FiLM parameters")
        if x.ndim != 4:
            raise ValueError(
                f"Expected input shape [B, C, H, W], got {tuple(x.shape)}"
            )

        height, width = x.shape[-2:]

        if (
            height < self.input_divisor
            or width < self.input_divisor
            or height % self.input_divisor != 0
            or width % self.input_divisor != 0
        ):
            raise ValueError(
                "Image height and width must be positive multiples of "
                f"{self.input_divisor}, got {height}x{width}"
            )

        skips = []

        for index, block in enumerate(self.encoder[:-1]):
            x = block(x, film[index] if film is not None else None)
            skips.append(x)
            x = self.pool(x)

        index = len(self.encoder) - 1
        x = self.encoder[-1](x, film[index] if film is not None else None)

        for index, (block, skip) in enumerate(
            zip(self.decoder, reversed(skips)), start=len(self.encoder)
        ):
            x = block(x, skip, film[index] if film is not None else None)

        return self.output(x)
