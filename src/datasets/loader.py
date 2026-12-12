from torch.utils.data import DataLoader
from src.datasets.base import BaseDataset, BatchT

class InfiniteDataloader(DataLoader[BatchT]):
    def __init__(self, dataset: BaseDataset[BatchT], **kwargs):
        super().__init__(dataset=dataset, collate_fn=dataset.collate_fn, **kwargs)

    def __iter__(self):
        while True:
            yield from super().__iter__()
