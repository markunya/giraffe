from pydantic import BaseModel as PydanticModel, ConfigDict, Field
from torch.utils.data import DataLoader

from src.datasets.base import BaseDataset, BatchT


class LoaderConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    batch_size: int = Field(default=32, gt=0)
    eval_batch_size: int = Field(default=32, gt=0)
    num_workers: int = Field(default=0, ge=0)
    validation_fraction: float = Field(default=0.05, gt=0, lt=1)
    validation_limit: int | None = Field(default=None, gt=0)


class InfiniteDataloader(DataLoader[BatchT]):
    def __init__(self, dataset: BaseDataset[BatchT], **kwargs):
        super().__init__(dataset=dataset, collate_fn=dataset.collate_fn, **kwargs)

    def __iter__(self):
        while True:
            yield from super().__iter__()
