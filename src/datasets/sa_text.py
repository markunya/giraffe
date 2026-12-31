import json
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from pydantic import Field, PositiveInt
from tqdm.auto import tqdm

from src.datasets.base import BaseDataset, BaseDatasetConfig
from src.datasets.stl10_masked import MaskedBatch
from src.transforms.base import BaseTransform


Weight = Annotated[float, Field(ge=0)]


class SATextConfig(BaseDatasetConfig):
    revision: str
    split: Literal["train", "test"] = "train"
    seed: int = 42
    test_size: PositiveInt = 512
    crop_size: int = Field(default=256, ge=128, le=512)
    # Empty, one text band, two text bands, random rectangle.
    mask_weights: tuple[Weight, Weight, Weight, Weight] = (0.3, 0.4, 0.2, 0.1)


def prepare_frames(config: SATextConfig, directory: Path) -> dict:
    index = directory / "frames.json"
    if index.exists():
        return json.loads(index.read_text())

    snapshot_download(
        repo_id=config.source, repo_type="dataset", revision=config.revision,
        local_dir=directory, allow_patterns=["data/train-*.parquet"], max_workers=4,
    )
    paths = sorted((directory / "data").glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No SA-Text shards in {directory}")
    frames = directory / "frames"
    frames.mkdir(exist_ok=True)
    groups = defaultdict(list)
    # Strip the HF Array2D extension before converting nested coordinates to Python.
    coordinates = pa.list_(pa.list_(pa.list_(pa.int32())))
    for path in tqdm(paths, desc="Indexing SA-Text"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            boxes = batch.column("bbox").cast(coordinates).to_pylist()
            polygons = batch.column("poly").cast(coordinates).to_pylist()
            for i, texts in enumerate(batch.column("text").to_pylist()):
                words = []
                for text, box, poly in zip(texts, boxes[i], polygons[i], strict=True):
                    (x0, y0), (x1, y1) = box
                    if (len(text.strip()) >= 5 and 0 < x1 - x0 <= 128 and 16 <= y1 - y0 <= 128
                            and x0 >= 0 and y0 >= 0 and x1 <= 512 and y1 <= 512):
                        words.append(poly)
                if words:
                    name = batch.column("id")[i].as_py()
                    if not re.fullmatch(r"sa_[0-9]+_crop_[0-9]+", name):
                        raise ValueError(f"Unexpected SA-Text id: {name!r}")
                    (frames / f"{name}.jpg").write_bytes(batch.column("image")[i]["bytes"].as_py())
                    groups[name.split("_crop_")[0]].append((name, words))
    temporary = index.with_suffix(".tmp")
    temporary.write_text(json.dumps(groups))
    temporary.replace(index)
    return groups


def text_band(polygon, start: float, stop: float):
    top, bottom = polygon[:8], polygon[8:][::-1]
    center = (top + bottom) / 2
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    if distance[-1] == 0:
        return []
    distance /= distance[-1]
    positions = np.r_[start, distance[(distance > start) & (distance < stop)], stop]

    def edge(points):
        return list(zip(*(np.interp(positions, distance, axis) for axis in points.T)))

    return edge(top) + edge(bottom)[::-1]


class SAText(BaseDataset[MaskedBatch]):
    config: SATextConfig

    def __init__(self, config: SATextConfig, transforms: Sequence[BaseTransform] = ()):
        super().__init__(config, transforms)
        self.directory = self.root / config.source / config.revision
        groups = prepare_frames(config, self.directory)
        photos = sorted(groups)
        random.Random(config.seed).shuffle(photos)
        if not 0 < config.test_size < len(photos):
            raise ValueError("SA-Text requires both training and held-out photos")
        selected = photos[:config.test_size] if config.split == "test" else photos[config.test_size:]
        self.photos = [groups[key] for key in selected]
        self.deterministic = config.split == "test"

    def __len__(self) -> int:
        return len(self.photos)

    def for_evaluation(self, transforms: Sequence[BaseTransform]) -> Self:
        dataset = super().for_evaluation(transforms)
        dataset.deterministic = True
        return dataset

    def _mask(self, rng, polygon, size) -> torch.Tensor:
        mask = Image.new("L", size)
        draw = ImageDraw.Draw(mask)
        kind = rng.choices(["empty", "single", "double", "rectangle"], self.config.mask_weights)[0]
        if kind == "rectangle":
            w, h = rng.randint(16, 64), rng.randint(16, 64)
            x, y = rng.randint(0, size[0] - w), rng.randint(0, size[1] - h)
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill=1)
        elif kind != "empty":
            width = rng.uniform(0.15, 0.35)
            if kind == "double":
                width /= 2
                starts = [rng.uniform(0, 0.42 - width), rng.uniform(0.58, 1 - width)]
            else:
                starts = [rng.uniform(0, 1 - width)]
            for start in starts:
                band = text_band(np.asarray(polygon, dtype=float), start, start + width)
                if band:
                    draw.polygon(band, fill=1)
        return torch.from_numpy(np.array(mask, dtype=bool)).unsqueeze(0)

    def __getitem__(self, index: int) -> MaskedBatch:
        # Apply the degradation before cropping so its boundaries match the full frame.
        return self._load_sample(index)

    def _load_sample(self, index: int) -> MaskedBatch:
        rng = random.Random(f"{self.config.seed}:{index}") if self.deterministic else random
        name, words = rng.choice(self.photos[index])
        polygon = np.asarray(rng.choice(words))
        with Image.open(self.directory / "frames" / f"{name}.jpg") as image:
            pixels = np.array(image.convert("RGB"))
        clean = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div_(255)
        source = clean.clone()
        for transform in self.transforms:
            source = transform(source)

        size = self.config.crop_size
        height, width = clean.shape[-2:]
        x0, y0 = polygon.min(axis=0).tolist()
        x1, y1 = polygon.max(axis=0).tolist()

        # Leave context on both sides when the word and frame boundaries allow it.
        def origin(start: int, end: int, extent: int) -> int:
            margin = min(size // 16, (size - (end - start + 1)) // 2, start, extent - end - 1)
            return rng.randint(max(0, end + 1 + margin - size), min(start - margin, extent - size))

        left = origin(x0, x1, width)
        top = origin(y0, y1, height)
        region = (slice(None), slice(top, top + size), slice(left, left + size))
        clean = clean[region].contiguous()
        mask = self._mask(rng, polygon - [left, top], (size, size))
        return MaskedBatch(
            name=[name], src=source[region].contiguous(), tgt=clean, mask=mask, hint=clean * mask
        )

    def collate_fn(self, raw_batch: list[MaskedBatch]) -> MaskedBatch:
        batch = self._base_batch_collate_impl(raw_batch)
        return MaskedBatch(
            name=batch.name, src=batch.src, tgt=batch.tgt,
            mask=torch.stack([sample.mask for sample in raw_batch]),
            hint=torch.stack([sample.hint for sample in raw_batch]),
        )
