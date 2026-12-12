import copy
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Generic, Self, TypeVar

import torch
from pydantic import BaseModel as PydanticModel, ConfigDict, Field
from torch.utils.data import Dataset

from src.transforms.base import BaseTransform


@dataclass
class BaseBatch:
    name: list[str]
    src: torch.Tensor
    tgt: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> Self:
        """Move tensor fields, including subclass fields, in place."""
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                setattr(self, field.name, value.to(device))
        return self


BatchT = TypeVar("BatchT", bound=BaseBatch)


class BaseDatasetConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    root: Path
    source: str = Field(min_length=1)


class BaseDataset(Dataset[BatchT], Generic[BatchT], ABC):
    def __init__(
        self,
        config: BaseDatasetConfig,
        transforms: Sequence[BaseTransform] = (),
    ):
        self.config = config
        self.root = config.root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.transforms = tuple(transforms)

    def for_evaluation(self, transforms: Sequence[BaseTransform]) -> Self:
        dataset = copy.copy(self)
        dataset.transforms = tuple(transforms)
        return dataset

    def _base_batch_collate_impl(self, raw_batch: list[BaseBatch]) -> BaseBatch:
        targets = [sample.tgt for sample in raw_batch if sample.tgt is not None]
        if targets and len(targets) != len(raw_batch):
            raise ValueError("All samples must have a target, or all must have tgt=None")
        
        return BaseBatch(
            name=[name for sample in raw_batch for name in sample.name],
            src=torch.stack([sample.src for sample in raw_batch], dim=0),
            tgt=torch.stack(targets, dim=0) if targets else None,
        )

    @abstractmethod
    def collate_fn(self, raw_batch: list[BatchT]) -> BatchT:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def _load_sample(self, index: int) -> BatchT:
        ...

    def __getitem__(self, index: int) -> BatchT:
        sample = self._load_sample(index)
        for transform in self.transforms:
            sample.src = transform(sample.src)
        return sample

