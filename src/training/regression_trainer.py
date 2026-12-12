from collections.abc import Mapping

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.datasets.base import BatchT
from src.datasets.loader import InfiniteDataloader
from src.metrics.base import BaseMetric
from src.training.logger import CometLogger
from src.training.trainer import BaseTrainer, TrainerConfig

class RegressionTrainer(BaseTrainer[BatchT]):
    def __init__(
        self,
        config: TrainerConfig,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        train_loader: InfiniteDataloader[BatchT],
        logger: CometLogger,
        val_loader: DataLoader[BatchT] | None = None,
        scheduler: LRScheduler | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            models={"model": model},
            optimizers={"model": optimizer},
            train_loader=train_loader,
            logger=logger,
            val_loader=val_loader,
            schedulers={"model": scheduler} if scheduler is not None else None,
            metrics=metrics,
        )
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler

    def train_step(self, batch: BatchT) -> dict[str, float]:
        self.optimizer.zero_grad()

        pred = self.model(batch.src)
        loss = self.criterion(pred, batch.tgt)

        loss.backward()
        if self.config.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        return {"loss": loss.item()}

    
    def predict(self, batch: BatchT) -> torch.Tensor:
        return self.model(batch.src)