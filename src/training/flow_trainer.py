import hashlib
from collections.abc import Mapping
from copy import deepcopy

import torch
from pydantic import Field, PositiveInt
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.swa_utils import get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from src.datasets.loader import InfiniteDataloader
from src.datasets.stl10_masked import MaskedBatch
from src.metrics.base import BaseMetric
from src.metrics.flow import lpips_scores
from src.models.flow_unet import FlowUNet
from src.training.logger import CometLogger
from src.training.trainer import BaseTrainer, TrainerConfig


class FlowMatchingTrainerConfig(TrainerConfig):
    ema_decay: float = Field(default=0.9999, ge=0, lt=1)
    ema_snapshot_steps: tuple[PositiveInt, ...] = ()
    sampling_steps: PositiveInt = 32
    num_candidates: PositiveInt = 8
    sampling_seed: int = 42
    log_lpips: bool = False


class FlowMatchingTrainer(BaseTrainer[MaskedBatch]):
    config: FlowMatchingTrainerConfig

    def __init__(
        self,
        config: FlowMatchingTrainerConfig,
        model: FlowUNet,
        optimizer: Optimizer,
        criterion: nn.Module,
        train_loader: InfiniteDataloader[MaskedBatch],
        logger: CometLogger,
        val_loader: DataLoader[MaskedBatch] | None = None,
        scheduler: LRScheduler | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ):
        ema = deepcopy(model).requires_grad_(False).eval()
        super().__init__(
            config=config,
            models={"model": model, "ema": ema},
            optimizers={"model": optimizer},
            train_loader=train_loader,
            logger=logger,
            val_loader=val_loader,
            schedulers={"model": scheduler} if scheduler is not None else None,
            metrics=metrics,
        )
        self.model = model
        self.ema = ema
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.lpips = None
        if config.log_lpips:
            from lpips import LPIPS

            self.lpips = LPIPS(net="alex", spatial=True, verbose=False).to(self.device)
            self.lpips.requires_grad_(False).eval()

    def to_train(self) -> None:
        self.model.train()

    def train_step(self, batch: MaskedBatch) -> dict[str, float]:
        if batch.tgt is None:
            raise ValueError("Flow matching requires clean targets")
        self.optimizer.zero_grad(set_to_none=True)
        clean = batch.tgt * 2 - 1
        hint = batch.hint * 2 - 1
        start = torch.where(batch.mask, hint, torch.randn_like(clean))
        time = torch.rand(len(clean), device=clean.device)
        x = torch.lerp(start, clean, time[:, None, None, None])
        velocity = self.model(x, time, batch.src * 2 - 1, hint, batch.mask)
        errors = self.criterion(velocity, clean - start)
        if errors.shape != velocity.shape:
            raise ValueError("Flow matching needs an elementwise criterion (reduction=none)")
        unknown = (~batch.mask).expand_as(errors)
        loss = (errors * unknown).sum() / unknown.sum().clamp_min(1)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm or float("inf")
        )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        # Limit the influence of random initialization during early EMA updates.
        decay = min(self.config.ema_decay, self.step / (self.step + 10))
        update = get_ema_multi_avg_fn(decay)
        update(list(self.ema.parameters()), list(self.model.parameters()), self.step)

        # BaseTrainer advances self.step only after train_step returns.
        completed_step = self.step + 1
        if completed_step in self.config.ema_snapshot_steps:
            self._write_checkpoint(f"ema_{completed_step}.pt", {
                "step": completed_step,
                "model_config": self.ema.config.model_dump(mode="json"),
                "models": {"ema": self.ema.state_dict()},
            })
        return {"loss": loss.item(), "grad_norm": norm.item()}

    @torch.inference_mode()
    def predict(self, batch: MaskedBatch) -> torch.Tensor:
        """Return [B, K, 3, H, W] using the same noise for each validation image across steps."""
        generators = []
        for name in batch.name:
            key = f"{self.config.sampling_seed}:{name}".encode()
            seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
            generators.append(torch.Generator().manual_seed(seed))

        candidates = []
        for _ in range(self.config.num_candidates):
            noise = torch.stack([
                torch.randn(batch.src.shape[1:], generator=rng) for rng in generators
            ]).to(batch.src)
            candidates.append(self.ema.sample(
                batch.src, batch.hint, batch.mask, steps=self.config.sampling_steps, noise=noise
            ))
        return torch.stack(candidates, dim=1)

    def evaluate_batch(
        self, batch: MaskedBatch, prediction: torch.Tensor, prefix: str, log_examples: bool
    ) -> dict[str, float]:
        scores = super().evaluate_batch(batch, prediction, prefix, log_examples=False)
        if self.lpips is not None:
            scores.update(lpips_scores(self.lpips, prediction, batch))
        if log_examples:
            images = {"Input": batch.src, "Mask": batch.mask, "Known": batch.hint}
            for i, candidate in enumerate(prediction.unbind(dim=1), start=1):
                images[f"Sample {i}"] = candidate
            if batch.tgt is not None:
                images["Target"] = batch.tgt
            self.logger.log_comparison(batch.name, images, self.step, prefix)
        return scores
