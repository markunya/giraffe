from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from datasets import Image, load_dataset
from huggingface_hub import snapshot_download
from pydantic import Field

from src.datasets.base import BaseBatch, BaseDataset, BaseDatasetConfig
from src.transforms.base import BaseTransform


class STL10Config(BaseDatasetConfig):
    revision: str = Field(
        default="94623d2c7a997ce4923da50e089e340a5236f673",
        min_length=1,
    )
    split: Literal["train", "test"] = "train"


class STL10Images(BaseDataset[BaseBatch]):
    def __init__(
        self,
        config: STL10Config,
        transforms: Sequence[BaseTransform] = (),
    ):
        super().__init__(config, transforms)
        self.split = config.split

        source_splits = ("train", "unlabeled") if config.split == "train" else ("test",)
        source_dir = self.root / config.source / config.revision
        snapshot_download(
            repo_id=config.source,
            repo_type="dataset",
            revision=config.revision,
            local_dir=source_dir,
            allow_patterns=[f"data/{split}-*.parquet" for split in source_splits],
        )
        parquet_files = []
        for split in source_splits:
            split_files = sorted((source_dir / "data").glob(f"{split}-*.parquet"))
            if not split_files:
                raise FileNotFoundError(
                    f"No Parquet files for source split {split!r} in {source_dir}"
                )
            parquet_files.extend(str(path) for path in split_files)

        # Loading Parquet directly avoids the extra folds in the repository metadata.
        self.data = load_dataset(
            "parquet",
            data_files={config.split: parquet_files},
            split=config.split,
            columns=["image"],
            cache_dir=str(self.root / "arrow"),
        ).cast_column("image", Image())

    def collate_fn(self, raw_batch: list[BaseBatch]) -> BaseBatch:
        return super()._base_batch_collate_impl(raw_batch)

    def __len__(self) -> int:
        return len(self.data)

    def _load_sample(self, index: int) -> BaseBatch:
        image = self.data[index]["image"].convert("RGB")
        pixels = np.array(image, copy=True)
        target = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        target = target.to(dtype=torch.float32).div_(255)
        return BaseBatch(
            name=[f"stl10_{self.split}_{index:06d}"],
            src=target.clone(),
            tgt=target,
        )
