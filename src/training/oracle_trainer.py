import torch

from src.datasets.base import BaseBatch
from src.training.regression_trainer import RegressionTrainer


class OracleTrainer(RegressionTrainer[BaseBatch]):
    def predict_shuffled(self, batch: BaseBatch) -> torch.Tensor | None:
        if batch.src.shape[0] < 2:
            return None
        image, features = batch.src[:, :3], batch.src[:, 3:]
        return self.model(torch.cat((image, features.roll(1, dims=0)), dim=1))

    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            raise ValueError("Validation requires a finite val_loader")
        metrics = self.evaluate(self.val_loader, prefix="val")
        self.evaluate(self.val_loader, prefix="val_shuffled", prediction_fn=self.predict_shuffled)
        return metrics
