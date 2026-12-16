import math
from typing import Self

import torch
from pydantic import Field, field_validator, model_validator
from torch.nn import functional as F

from src.transforms.base import BaseTransform, BaseTransformConfig


class GaussianBlurConfig(BaseTransformConfig):
    kernel_size: int = Field(default=21, gt=0)
    sigma_min: float = Field(default=0.5, gt=0)
    sigma_max: float = Field(default=4.0, gt=0)
    append_covariance: bool = False

    @field_validator("kernel_size")
    @classmethod
    def validate_odd_kernel(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("kernel_size must be odd")
        return value

    @model_validator(mode="after")
    def validate_sigma_range(self) -> Self:
        if self.sigma_max < self.sigma_min:
            raise ValueError("sigma_max must be greater than or equal to sigma_min")
        return self


class GaussianBlur(BaseTransform):
    config: GaussianBlurConfig

    def __init__(self, config: GaussianBlurConfig):
        super().__init__(config)

    def _apply(
        self, x: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected image shape [C, H, W], got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError("GaussianBlur expects a floating-point image")

        channels, height, width = x.shape
        radius = self.config.kernel_size // 2
        if height <= radius or width <= radius:
            raise ValueError(
                f"Image height and width must exceed reflect padding {radius}, "
                f"got {height}x{width}"
            )

        u_x, u_y, u_angle = torch.rand(3, generator=generator).to(
            device=x.device, dtype=x.dtype
        ).unbind()
        sigma_range = self.config.sigma_max - self.config.sigma_min
        sigma_x = self.config.sigma_min + sigma_range * u_x
        sigma_y = self.config.sigma_min + sigma_range * u_y
        angle = math.pi * u_angle

        coordinates = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        cos_angle, sin_angle = angle.cos(), angle.sin()
        rotated_x = grid_x * cos_angle + grid_y * sin_angle
        rotated_y = -grid_x * sin_angle + grid_y * cos_angle

        kernel = torch.exp(-0.5 * ((rotated_x / sigma_x) ** 2 + (rotated_y / sigma_y) ** 2))
        kernel = kernel / kernel.sum()
        weights = kernel[None, None].expand(channels, 1, -1, -1).contiguous()

        padded = F.pad(x.unsqueeze(0), (radius, radius, radius, radius), mode="reflect")
        blurred = F.conv2d(padded, weights, groups=channels).squeeze(0)
        if not self.config.append_covariance:
            return blurred

        # Covariance in image coordinates, scaled by the largest possible variance.
        var_x, var_y = sigma_x.square(), sigma_y.square()
        covariance = torch.stack((
            var_x * cos_angle.square() + var_y * sin_angle.square(),
            (var_x - var_y) * cos_angle * sin_angle,
            var_x * sin_angle.square() + var_y * cos_angle.square(),
        )) / self.config.sigma_max**2
        maps = covariance[:, None, None].expand(-1, height, width)
        return torch.cat((blurred, maps), dim=0)
