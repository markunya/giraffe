from collections.abc import Callable

import torch
from torch.utils.data import DataLoader

from src.datasets.stl10_patch import PatchBatch
from src.models.film_unet import FiLMUNet
from src.training.regression_trainer import RegressionTrainer


class FiLMTrainer(RegressionTrainer[PatchBatch]):
    model: FiLMUNet

    def predict(self, batch: PatchBatch) -> torch.Tensor:
        return self.model(batch.src, batch.blurred_patch, batch.clean_patch)

    def predict_baseline(self, batch: PatchBatch) -> torch.Tensor:
        return self.model.backbone(batch.src)

    def predict_shuffled(self, batch: PatchBatch) -> torch.Tensor | None:
        if batch.src.shape[0] < 2:
            return None
        return self.model(batch.src, batch.blurred_patch, batch.clean_patch.roll(1, dims=0))

    @torch.inference_mode()
    def evaluate(
        self,
        loader: DataLoader[PatchBatch],
        prefix: str,
        prediction_fn: Callable[[PatchBatch], torch.Tensor | None] | None = None,
    ) -> dict[str, float]:
        if prediction_fn is not None:
            return super().evaluate(loader, prefix, prediction_fn)
        conditioned = super().evaluate(loader, prefix)
        baseline = super().evaluate(loader, f"{prefix}/baseline", self.predict_baseline)
        shuffled = super().evaluate(loader, f"{prefix}/shuffled", self.predict_shuffled)
        gains = {
            f"{self.metrics[name].name}_gain": value - baseline[name]
            for name, value in conditioned.items()
        }
        self.logger.log_metrics(gains, step=self.step, prefix=prefix)

        was_training = self.model.training
        self.to_eval()
        try:
            batch = self.prepare_batch(next(iter(loader)))
            images = {
                "Input": batch.src,
                "Baseline": self.predict_baseline(batch),
                "FiLM": self.predict(batch),
            }
            if batch.tgt is not None:
                images["Target"] = batch.tgt
            images["Blurred patch"] = batch.blurred_patch
            images["Clean patch"] = batch.clean_patch
            self.logger.log_comparison(batch.name, images, self.step, f"{prefix}/film")
        finally:
            self.model.train(was_training)

        return {
            **conditioned,
            **{f"baseline/{name}": value for name, value in baseline.items()},
            **{f"shuffled/{name}": value for name, value in shuffled.items()},
            **{f"gain/{name}": value - baseline[name] for name, value in conditioned.items()},
        }
