from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.datasets.loader import InfiniteDataloader
from src.datasets.stl10_contrastive import ContrastiveBatch
from src.metrics.base import BaseMetric
from src.metrics.contrastive import nearest_neighbor
from src.models.degradation_encoder import DegradationEncoder
from src.training.info_nce import InfoNCE, cosine_matrix
from src.training.logger import CometLogger
from src.training.trainer import BaseTrainer, TrainerConfig


class ContrastiveTrainer(BaseTrainer[ContrastiveBatch]):
    def __init__(
        self,
        config: TrainerConfig,
        model: DegradationEncoder,
        optimizer: Optimizer,
        criterion: InfoNCE,
        train_loader: InfiniteDataloader[ContrastiveBatch],
        logger: CometLogger,
        val_loader: DataLoader[ContrastiveBatch] | None = None,
        scheduler: LRScheduler | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ):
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
        self.scheduler = scheduler
        self.criterion = criterion

    def predict(self, batch: ContrastiveBatch) -> torch.Tensor:
        return self.model(batch.src)

    def train_step(self, batch: ContrastiveBatch) -> dict[str, float]:
        self.optimizer.zero_grad()
        embeddings = self.predict(batch)
        projections = self.model.projector(embeddings)
        loss = self.criterion(projections, batch.positive)
        loss.backward()
        if self.config.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return {"loss": loss.item()}

    def evaluate_batch(
        self, batch: ContrastiveBatch, prediction: torch.Tensor, prefix: str, log_examples: bool
    ) -> dict[str, float]:
        projections = self.model.projector(prediction)
        scores = {"loss": self.criterion(projections, batch.positive).item()}
        for space, vectors in (("", prediction), ("projection/", projections)):
            similarity = cosine_matrix(vectors)
            for name, metric in self.metrics.items():
                scores[space + name] = metric(similarity, batch)
            if log_examples and self.logger.config.max_images:
                self.log_neighbors(batch, similarity, f"{prefix}/{space}neighbors")
        return scores

    def log_neighbors(
        self, batch: ContrastiveBatch, similarity: torch.Tensor, prefix: str
    ) -> None:
        # One query per group so the preview covers different photos and degradations.
        query = torch.arange(0, len(batch.name), 4, device=similarity.device)[:self.logger.config.max_images]
        nearest = nearest_neighbor(similarity)[query]
        positive = batch.positive[query]
        labels = [
            f"{batch.name[i]}   top-1: {batch.name[j]}   {'hit' if j == k else 'miss'}"
            for i, j, k in zip(query.tolist(), nearest.tolist(), positive.tolist())
        ]
        images = {}
        for title, indices in (("Query", query), ("Top-1", nearest), ("Positive", positive)):
            pairs = F.interpolate(batch.src[indices], scale_factor=4, mode="nearest")
            images[f"{title} degraded"] = pairs[:, :3]
            images[f"{title} clean"] = pairs[:, 3:]
        self.logger.log_comparison(labels, images, self.step, prefix)
