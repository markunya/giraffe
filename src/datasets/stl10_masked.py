import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, cast

import torch
from pydantic import Field, model_validator
from torch.nn import functional as F

from src.datasets.base import BaseBatch
from src.datasets.stl10 import STL10Config, STL10Images
from src.transforms.base import BaseTransform


@dataclass(kw_only=True)
class MaskedBatch(BaseBatch):
    hint: torch.Tensor
    mask: torch.Tensor


class STL10MaskedConfig(STL10Config):
    empty_probability: float = Field(default=0.3, ge=0, le=1)
    rectangle_probability: float = Field(default=0.4, ge=0, le=1)
    multiple_probability: float = Field(default=0.2, ge=0, le=1)
    irregular_probability: float = Field(default=0.1, ge=0, le=1)
    min_side: float = Field(default=0.125, gt=0, lt=1)
    max_side: float = Field(default=0.5, gt=0, lt=1)
    deterministic_mask: bool = False

    @model_validator(mode="after")
    def validate_masks(self) -> Self:
        total = (
            self.empty_probability + self.rectangle_probability
            + self.multiple_probability + self.irregular_probability
        )
        if not math.isclose(total, 1):
            raise ValueError("Mask probabilities must sum to 1")
        if self.min_side > self.max_side:
            raise ValueError("min_side must not exceed max_side")
        return self


class STL10Masked(STL10Images):
    config: STL10MaskedConfig

    def _mask(self, clean: torch.Tensor) -> torch.Tensor:
        config = self.config
        rng = (
            BaseTransform.make_generator(clean, namespace=b"stl10-mask")
            if config.deterministic_mask else None
        )
        height, width = clean.shape[-2:]
        mask = torch.zeros(1, height, width, dtype=torch.bool)
        draw = torch.rand((), generator=rng).item()
        if draw < config.empty_probability:
            return mask
        if draw >= 1 - config.irregular_probability:
            # Threshold smooth noise to obtain a non-rectangular region of known pixels.
            grid = torch.randn(1, 1, 6, 6, generator=rng)
            field = F.interpolate(grid, (height, width), mode="bicubic", align_corners=False)[0]
            fraction = torch.empty(()).uniform_(config.min_side, config.max_side, generator=rng)
            return field > torch.quantile(field, 1 - fraction.square())

        count = 1
        if draw >= config.empty_probability + config.rectangle_probability:
            count = torch.randint(2, 5, (), generator=rng).item()
        for _ in range(count):
            h, w = torch.empty(2).uniform_(config.min_side, config.max_side, generator=rng).tolist()
            h, w = max(1, int(height * h)), max(1, int(width * w))
            top = int(torch.randint(height - h + 1, (), generator=rng))
            left = int(torch.randint(width - w + 1, (), generator=rng))
            mask[:, top:top + h, left:left + w] = True
        if mask.all():
            mask[:, height // 2:] = False
        return mask

    def __getitem__(self, index: int) -> MaskedBatch:
        sample = super().__getitem__(index)
        if sample.tgt is None:
            raise ValueError("Mask generation requires a clean target")
        mask = self._mask(sample.tgt)
        return MaskedBatch(
            name=sample.name, src=sample.src, tgt=sample.tgt,
            hint=sample.tgt * mask, mask=mask,
        )

    def collate_fn(self, raw_batch: list[BaseBatch]) -> MaskedBatch:
        batch = self._base_batch_collate_impl(raw_batch)
        samples = cast(list[MaskedBatch], raw_batch)
        return MaskedBatch(
            name=batch.name, src=batch.src, tgt=batch.tgt,
            hint=torch.stack([sample.hint for sample in samples]),
            mask=torch.stack([sample.mask for sample in samples]),
        )

    def for_evaluation(self, transforms: Sequence[BaseTransform]) -> Self:
        dataset = super().for_evaluation(transforms)
        dataset.config = self.config.model_copy(update={"deterministic_mask": True})
        return dataset
