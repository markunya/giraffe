from dataclasses import dataclass

import torch
from pydantic import PositiveInt

from src.datasets.base import BaseBatch
from src.datasets.stl10 import STL10Config, STL10Images
from src.transforms.mixed import MixedDegradation


class STL10ContrastiveConfig(STL10Config):
    crop_size: PositiveInt = 32


@dataclass(kw_only=True)
class ContrastiveBatch(BaseBatch):
    positive: torch.Tensor
    hard_negative: torch.Tensor


class STL10Contrastive(STL10Images):
    config: STL10ContrastiveConfig

    def __getitem__(self, index: int) -> BaseBatch:
        # Apply the same degradation to two images only after sampling within the split.
        return self._load_sample(index)

    def collate_fn(self, raw_batch: list[BaseBatch]) -> ContrastiveBatch:
        if len(raw_batch) % 2:
            raise ValueError("Contrastive batches require an even number of photos, including the last batch")
        if len(self.transforms) != 1 or not isinstance(self.transforms[0], MixedDegradation):
            raise ValueError("STL10Contrastive requires a single MixedDegradation transform")
        transform = self.transforms[0]
        if transform.config.append_features:
            raise ValueError("Oracle features must be disabled for contrastive training")

        size = self.config.crop_size
        names = []
        patches = []
        for first, second in zip(raw_batch[::2], raw_batch[1::2]):
            clean = torch.stack((first.src, second.src))
            height, width = clean.shape[-2:]
            if size > min(height, width):
                raise ValueError(f"Crop {size}x{size} exceeds image size {height}x{width}")
            generator = (
                transform.make_generator(clean, namespace=b"contrastive")
                if transform.config.deterministic else None
            )
            tops = torch.randint(height - size + 1, (2,), generator=generator).tolist()
            lefts = torch.randint(width - size + 1, (2,), generator=generator).tolist()

            # A1, B1, A2, B2. Both versions of a photo use exactly the same crop.
            for _ in range(2):
                degraded = transform.degrade_batch(clean, generator)
                for i, sample in enumerate((first, second)):
                    top, left = tops[i], lefts[i]
                    region = (i, slice(None), slice(top, top + size), slice(left, left + size))
                    patches.append(torch.cat((degraded[region], clean[region]), dim=0))
                    names.extend(sample.name)

        indices = torch.arange(len(patches)).view(-1, 2, 2)
        return ContrastiveBatch(
            name=names,
            src=torch.stack(patches),
            positive=indices.flip(2).flatten(),
            hard_negative=indices.flip(1).flatten(),
        )
