import hashlib
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.distributed as dist
from pydantic import Field, PositiveInt
from torch import nn
from torch.nn.parallel import DistributedDataParallel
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
    fp16: bool = False
    microbatch_size: PositiveInt | None = None


class FlowMatchingTrainer(BaseTrainer[MaskedBatch]):
    config: FlowMatchingTrainerConfig

    def __init__(
        self,
        config: FlowMatchingTrainerConfig,
        model: FlowUNet,
        optimizer: Optimizer,
        criterion: nn.Module,
        train_loader: InfiniteDataloader[MaskedBatch],
        logger: CometLogger | None,
        val_loader: DataLoader[MaskedBatch] | None = None,
        scheduler: LRScheduler | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ):
        if dist.is_initialized():
            self.network = DistributedDataParallel(
                model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False
            )
        else:
            self.network = model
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
        self.fp16 = config.fp16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.fp16, init_scale=4096.0)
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
        # DDP averages gradients. Normalize each partial sum by the global unknown pixel count.
        count = (~batch.mask).sum() * clean.shape[1]
        if dist.is_initialized():
            dist.all_reduce(count)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        denominator = count.clamp_min(1).float() / world_size

        loss = clean.new_zeros(())
        size = self.config.microbatch_size or len(clean)
        for offset in range(0, len(clean), size):
            part = slice(offset, offset + size)
            sync = offset + size >= len(clean) or not dist.is_initialized()
            with nullcontext() if sync else self.network.no_sync():
                with torch.autocast(self.device.type, enabled=self.fp16):
                    velocity = self.network(
                        x[part], time[part], batch.src[part] * 2 - 1, hint[part], batch.mask[part]
                    )
                errors = self.criterion(velocity.float(), clean[part] - start[part])
                if errors.shape != velocity.shape:
                    raise ValueError("Flow matching needs an elementwise criterion (reduction=none)")
                partial = (errors * ~batch.mask[part]).sum() / denominator
                self.scaler.scale(partial).backward()
                loss += partial.detach()

        self.scaler.unscale_(self.optimizer)
        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm or float("inf")
        )
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= scale:
            if self.scheduler is not None:
                self.scheduler.step()
            decay = min(self.config.ema_decay, self.step / (self.step + 10))
            update = get_ema_multi_avg_fn(decay)
            update(list(self.ema.parameters()), list(self.model.parameters()), self.step)

        # BaseTrainer advances self.step only after train_step returns.
        completed_step = self.step + 1
        if self.is_main and completed_step in self.config.ema_snapshot_steps:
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
            with torch.autocast(self.device.type, enabled=self.fp16):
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
