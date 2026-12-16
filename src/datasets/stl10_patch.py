from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, cast

import torch
from pydantic import Field

from src.datasets.base import BaseBatch
from src.datasets.stl10 import STL10Config, STL10Images
from src.transforms.base import BaseTransform


@dataclass(kw_only=True)
class PatchBatch(BaseBatch):
    clean_patch: torch.Tensor
    blurred_patch: torch.Tensor
    crop_box: torch.Tensor


class STL10WithPatchConfig(STL10Config):
    crop_size: int = Field(default=32, gt=0)
    deterministic_crop: bool = False


class STL10WithPatch(STL10Images):
    config: STL10WithPatchConfig

    def __init__(
        self,
        config: STL10WithPatchConfig,
        transforms: Sequence[BaseTransform] = (),
    ):
        super().__init__(config, transforms)

    def __getitem__(self, index: int) -> PatchBatch:
        sample = super().__getitem__(index)
        if sample.tgt is None:
            raise ValueError("A clean patch requires a target image")
        height, width = sample.tgt.shape[-2:]
        size = self.config.crop_size
        if size > min(height, width) or size * size == height * width:
            raise ValueError(
                f"Crop {size}x{size} must fit inside {height}x{width} "
                "and leave pixels outside the crop"
            )
        generator = (
            BaseTransform.make_generator(sample.tgt, namespace=b"stl10-patch")
            if self.config.deterministic_crop else None
        )
        top = int(torch.randint(height - size + 1, (), generator=generator).item())
        left = int(torch.randint(width - size + 1, (), generator=generator).item())
        return PatchBatch(
            name=sample.name,
            src=sample.src,
            tgt=sample.tgt,
            clean_patch=sample.tgt[:, top:top + size, left:left + size],
            blurred_patch=sample.src[:, top:top + size, left:left + size],
            crop_box=torch.tensor([top, left, size, size], dtype=torch.int64),
        )

    def collate_fn(self, raw_batch: list[BaseBatch]) -> PatchBatch:
        batch = self._base_batch_collate_impl(raw_batch)
        samples = cast(list[PatchBatch], raw_batch)
        return PatchBatch(
            name=batch.name,
            src=batch.src,
            tgt=batch.tgt,
            clean_patch=torch.stack([sample.clean_patch for sample in samples]),
            blurred_patch=torch.stack([sample.blurred_patch for sample in samples]),
            crop_box=torch.stack([sample.crop_box for sample in samples]),
        )

    def for_evaluation(self, transforms: Sequence[BaseTransform]) -> Self:
        dataset = super().for_evaluation(transforms)
        dataset.config = self.config.model_copy(update={"deterministic_crop": True})
        return dataset


class STL10WithConcatPatch(STL10WithPatch):
    def __getitem__(self, index: int) -> PatchBatch:
        sample = super().__getitem__(index)
        canvas = torch.zeros_like(sample.src)
        top, left, height, width = sample.crop_box.tolist()
        canvas[:, top:top + height, left:left + width] = sample.clean_patch
        sample.src = torch.cat((sample.src, canvas), dim=0)
        return sample
