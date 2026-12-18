import math
from io import BytesIO
from typing import Annotated, Self

import numpy as np
import torch
from PIL import Image
from pydantic import Field, PositiveFloat, PositiveInt, model_validator
from torch.nn import functional as F

from src.transforms.base import BaseTransform, BaseTransformConfig
from src.transforms.blur import filter_image, gaussian_covariance, gaussian_kernel


Probability = Annotated[float, Field(ge=0, le=1)]
Quality = Annotated[int, Field(ge=1, le=100)]
Scale = Annotated[float, Field(ge=1)]


class MixedDegradationConfig(BaseTransformConfig):
    append_features: bool = False
    blur_probability: Probability
    gaussian_sigma: tuple[PositiveFloat, PositiveFloat]
    motion_length: tuple[PositiveInt, PositiveInt]
    downsample_probability: Probability
    scale: tuple[Scale, Scale]
    noise_probability: Probability
    noise_std_255: tuple[PositiveFloat, PositiveFloat]
    jpeg_probability: Probability
    jpeg_quality: tuple[Quality, Quality]
    second_jpeg_probability: Probability
    second_jpeg_quality: tuple[Quality, Quality]

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        for name in (
            "gaussian_sigma", "motion_length", "scale", "noise_std_255",
            "jpeg_quality", "second_jpeg_quality",
        ):
            low, high = getattr(self, name)
            if low > high:
                raise ValueError(f"{name} must be ordered from minimum to maximum")
        return self


def motion_kernel(x: torch.Tensor, length: int, angle: float) -> torch.Tensor:
    # Accumulate a uniform linear trajectory with bilinear subpixel weights.
    radius = length // 2
    distance = torch.linspace(-0.5, 0.5, steps=4 * length, device=x.device, dtype=x.dtype)
    distance = distance * (length - 1)
    offsets = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)[:, None]
    wx = (1 - (offsets - distance * math.cos(angle)).abs()).clamp_min(0)
    wy = (1 - (offsets - distance * math.sin(angle)).abs()).clamp_min(0)
    kernel = wy @ wx.T
    return kernel / kernel.sum()


def resize(x: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    return F.interpolate(
        x, size=size, mode=mode, align_corners=False, antialias=True
    ).clamp(0, 1)


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    pixels = x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as image:
            decoded = torch.from_numpy(np.array(image, copy=True))
    return decoded.permute(2, 0, 1).to(x).div_(255)


class MixedDegradation(BaseTransform):
    config: MixedDegradationConfig

    def _apply(self, x: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        return self.degrade(x, generator)

    def degrade(
        self,
        x: torch.Tensor,
        generator: torch.Generator | None,
        trace: list[str] | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != 3 or not x.is_floating_point():
            raise ValueError("MixedDegradation expects a floating-point RGB tensor [3, H, W]")
        return self.degrade_batch(x.unsqueeze(0), generator, trace)[0]

    def degrade_batch(
        self,
        x: torch.Tensor,
        generator: torch.Generator | None,
        trace: list[str] | None = None,
    ) -> torch.Tensor:
        """Share operation parameters across photos, drawing independent pixel noise."""
        if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
            raise ValueError("Expected a floating-point RGB batch [B, 3, H, W]")
        config = self.config
        height, width = x.shape[-2:]
        # Blur flags (2), covariance (3), motion (3), resize (2), noise (3), JPEG (2).
        features = x.new_zeros(15) if config.append_features else None

        def draw() -> float:
            return torch.rand((), generator=generator).item()

        def uniform(bounds: tuple[float, float]) -> float:
            low, high = bounds
            return low + draw() * (high - low)

        def integer(bounds: tuple[int, int]) -> int:
            low, high = bounds
            return int(torch.randint(low, high + 1, (), generator=generator).item())

        if draw() < config.blur_probability:
            angle = math.pi * draw()
            if draw() < 0.5:
                sx, sy = uniform(config.gaussian_sigma), uniform(config.gaussian_sigma)
                radius = math.ceil(3 * max(sx, sy))
                params = x.new_tensor(sx), x.new_tensor(sy), x.new_tensor(angle)
                kernel = gaussian_kernel(x, radius, *params)
                if features is not None:
                    features[0] = 1
                    features[2:5] = gaussian_covariance(*params, sigma_max=config.gaussian_sigma[1])
                if trace is not None:
                    trace.append(f"Gaussian {sx:.2f} x {sy:.2f} px, {math.degrees(angle):.0f}°")
            else:
                length = integer(config.motion_length)
                kernel = motion_kernel(x, length, angle)
                if features is not None:
                    features[1] = 1
                    features[5] = length / config.motion_length[1]
                    features[6] = math.sin(2 * angle)
                    features[7] = math.cos(2 * angle)
                if trace is not None:
                    trace.append(f"Motion {length} px, {math.degrees(angle):.0f}°")
            x = filter_image(x, kernel)

        if draw() < config.downsample_probability:
            scale = uniform(config.scale)
            size = max(1, round(height / scale)), max(1, round(width / scale))
            mode = "bilinear" if draw() < 0.5 else "bicubic"
            x = resize(x, size, mode)
            if features is not None:
                features[8] = scale / config.scale[1]
                features[9] = float(mode == "bicubic")
            if trace is not None:
                trace.append(f"{size[1]} x {size[0]} ({mode})")

        if draw() < config.noise_probability:
            std = uniform(config.noise_std_255) / 255
            gaussian = draw() < 0.5
            if features is not None:
                features[10] = float(gaussian)
                features[11] = float(not gaussian)
                features[12] = std * 255 / config.noise_std_255[1]
            if gaussian:
                noise = torch.randn(x.shape, generator=generator, dtype=x.dtype)
                x = x + noise.to(x.device) * std
                if trace is not None:
                    trace.append(f"Gaussian noise {255 * std:.1f}/255")
            else:
                # Match the requested noise standard deviation at mid-gray.
                peak = 0.5 / std**2
                counts = torch.poisson(x.cpu().clamp_min(0) * peak, generator=generator)
                x = counts.to(x.device) / peak
                if trace is not None:
                    trace.append(f"Poisson peak {peak:.0f}")
            x = x.clamp(0, 1)

        compressed = draw() < config.jpeg_probability
        if compressed:
            quality = integer(config.jpeg_quality)
            if features is not None:
                features[13] = quality / 100
            x = torch.stack([jpeg(image, quality) for image in x])
            if trace is not None:
                trace.append(f"JPEG {quality}")

        if x.shape[-2:] != (height, width):
            x = resize(x, (height, width), "bicubic")
            if trace is not None:
                trace.append(f"{width} x {height} (bicubic)")

        if compressed and draw() < config.second_jpeg_probability:
            quality = integer(config.second_jpeg_quality)
            if features is not None:
                features[14] = quality / 100
            x = torch.stack([jpeg(image, quality) for image in x])
            if trace is not None:
                trace.append(f"JPEG {quality}")

        x = x.clamp(0, 1)
        if features is None:
            return x
        maps = features[None, :, None, None].expand(x.shape[0], -1, height, width)
        return torch.cat((x, maps), dim=1)
