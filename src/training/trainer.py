from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Generic

import torch
from pydantic import BaseModel as PydanticModel, ConfigDict, Field
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.datasets.base import BatchT
from src.training.logger import CometLogger


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class TrainerConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    device: str = "auto"
    max_iterations: int = Field(default=10_000, gt=0)
    log_every: int = Field(default=100, gt=0)
    val_every: int = Field(default=500, gt=0)
    checkpoint_every: int = Field(default=1_000, gt=0)
    run_dir: Path = Path("runs")


class BaseTrainer(Generic[BatchT], ABC):
    def __init__(
        self,
        config: TrainerConfig,
        models: Mapping[str, nn.Module],
        optimizers: Mapping[str, Optimizer],
        train_loader: DataLoader[BatchT],
        logger: CometLogger,
        val_loader: DataLoader[BatchT] | None = None,
        schedulers: Mapping[str, LRScheduler] | None = None,
    ):
        """Move models to resolve_device(config.device) before creating optimizers."""
        self.config = config
        self.device = resolve_device(config.device)
        self.models = dict(models)
        self.optimizers = dict(optimizers)
        self.schedulers = dict(schedulers) if schedulers is not None else {}
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger
        self.step = 0

    def prepare_batch(self, batch: BatchT) -> BatchT:
        return batch.to(self.device)

    def to_train(self) -> None:
        for model in self.models.values():
            model.train()

    def to_eval(self) -> None:
        for model in self.models.values():
            model.eval()

    def learning_rates(self) -> dict[str, float]:
        return {
            f"{name}/group_{index}": float(group["lr"])
            for name, optimizer in self.optimizers.items()
            for index, group in enumerate(optimizer.param_groups)
        }

    @abstractmethod
    def train_step(self, batch: BatchT) -> dict[str, float]:
        """Update parameters and return scalar values for logging."""
        ...

    @abstractmethod
    def predict(self, batch: BatchT) -> torch.Tensor:
        """Return restored images for the batch."""
        ...
