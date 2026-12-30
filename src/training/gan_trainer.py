from collections.abc import Mapping
from typing import Self

import torch
from pydantic import Field, model_validator
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.datasets.loader import InfiniteDataloader
from src.datasets.stl10_patch import PatchBatch
from src.losses import LossBuilder
from src.metrics.base import BaseMetric
from src.models.film_unet import FiLMUNet
from src.models.patchgan import PatchGAN
from src.models.unet import UNet
from src.training.logger import CometLogger
from src.training.trainer import BaseTrainer, TrainerConfig


class GANTrainerConfig(TrainerConfig):
    discriminator_warmup: int = Field(default=0, ge=0)
    adversarial_ramp: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_warmup(self) -> Self:
        if self.discriminator_warmup >= self.max_iterations:
            raise ValueError("Discriminator warmup must leave at least one generator update")
        return self


class GANTrainer(BaseTrainer[PatchBatch]):
    config: GANTrainerConfig

    def __init__(
        self,
        config: GANTrainerConfig,
        model: UNet | FiLMUNet,
        optimizer: Optimizer,
        criterion: LossBuilder,
        discriminator: PatchGAN,
        discriminator_optimizer: Optimizer,
        discriminator_criterion: LossBuilder,
        train_loader: InfiniteDataloader[PatchBatch],
        logger: CometLogger,
        val_loader: DataLoader[PatchBatch] | None = None,
        scheduler: LRScheduler | None = None,
        discriminator_scheduler: LRScheduler | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ):
        schedulers = {}
        if scheduler is not None:
            schedulers["generator"] = scheduler
        if discriminator_scheduler is not None:
            schedulers["discriminator"] = discriminator_scheduler
        super().__init__(
            config=config,
            models={"generator": model, "discriminator": discriminator},
            optimizers={"generator": optimizer, "discriminator": discriminator_optimizer},
            schedulers=schedulers,
            train_loader=train_loader,
            val_loader=val_loader,
            logger=logger,
            metrics=metrics,
        )
        self.generator = model
        self.discriminator = discriminator
        self.generator_criterion = criterion
        self.discriminator_criterion = discriminator_criterion

    def predict(self, batch: PatchBatch) -> torch.Tensor:
        if isinstance(self.generator, FiLMUNet):
            return self.generator(batch.src, batch.blurred_patch, batch.clean_patch)
        return self.generator(batch.src)

    def _step(self, name: str, loss: torch.Tensor) -> float:
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.models[name].parameters(), self.config.max_grad_norm or float("inf")
        )
        self.optimizers[name].step()
        if name in self.schedulers:
            self.schedulers[name].step()
        return grad_norm.item()

    def train_step(self, batch: PatchBatch) -> dict[str, float]:
        if batch.tgt is None:
            raise ValueError("GAN training requires clean target images")
        generator_step = self.step + 1 - self.config.discriminator_warmup
        warming_up = generator_step <= 0
        if warming_up:
            self.generator.eval()
        else:
            self.optimizers["generator"].zero_grad(set_to_none=True)
        with torch.set_grad_enabled(not warming_up):
            prediction = self.predict(batch)

        self.optimizers["discriminator"].zero_grad(set_to_none=True)
        # A single forward gives real and fake pairs the same spectral normalization.
        real_logits, fake_logits = self.discriminator(
            torch.cat((batch.src, batch.src)),
            torch.cat((batch.tgt, prediction.detach())),
        ).chunk(2)
        d_loss, d_metrics = self.discriminator_criterion(
            real_logits=real_logits, fake_logits=fake_logits
        )
        d_metrics["grad_norm"] = self._step("discriminator", d_loss)
        d_metrics["real_logits"] = real_logits.detach().mean().item()
        d_metrics["fake_logits"] = fake_logits.detach().mean().item()
        metrics = {f"discriminator/{key}": value for key, value in d_metrics.items()}
        if warming_up:
            return {**metrics, "generator/adversarial_coef": 0.0}

        ramp = self.config.adversarial_ramp
        scale = min(generator_step / ramp, 1.0) if ramp else 1.0

        # Freeze spectral norm updates too, keeping the gradient to the generator.
        self.discriminator.requires_grad_(False).eval()
        try:
            g_loss, g_metrics = self.generator_criterion(
                scales={"adversarial": scale},
                prediction=prediction,
                target=batch.tgt,
                fake_logits=self.discriminator(batch.src, prediction),
            )
            g_metrics["grad_norm"] = self._step("generator", g_loss)
            g_metrics["adversarial_coef"] = (
                self.generator_criterion.terms["adversarial"].coef * scale
            )
        finally:
            self.discriminator.requires_grad_(True).train()

        return {
            **{f"generator/{key}": value for key, value in g_metrics.items()},
            **metrics,
        }

    def predict_shuffled(self, batch: PatchBatch) -> torch.Tensor | None:
        if not isinstance(self.generator, FiLMUNet) or batch.src.shape[0] < 2:
            return None
        return self.generator(
            batch.src, batch.blurred_patch.roll(1, dims=0), batch.clean_patch.roll(1, dims=0)
        )

    def validate(self) -> dict[str, float]:
        scores = super().validate()
        if isinstance(self.generator, FiLMUNet) and self.val_loader is not None:
            self.evaluate(self.val_loader, "val_shuffled", self.predict_shuffled)
        return scores
