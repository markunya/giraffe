import math
from typing import Literal

import torch
from src.datasets.base import BaseBatch
from src.metrics.base import BaseMetric, BaseMetricConfig
from pydantic import Field

class PSNRConfig(BaseMetricConfig):
    data_range: float = Field(default=1.0, gt=0)
    clamp: bool = Field(True)

class PSNR(BaseMetric):
    name: str = "PSNR"
    mode: Literal["min", "max"] = "max"
    config: PSNRConfig

    def __init__(self, config: PSNRConfig):
        super().__init__(config)

    def __call__(self, prediction: torch.Tensor, batch: BaseBatch) -> float:
        if batch.tgt is None:
            raise ValueError("PSNR requires a target image")
        if prediction.shape != batch.tgt.shape:
            raise ValueError("Prediction and target must have the same shape")
        prediction = prediction.float()
        if self.config.clamp:
            prediction = prediction.clamp(0, self.config.data_range)
        mse = (prediction - batch.tgt.float()).square().flatten(start_dim=1).mean(dim=1)
        values = 20 * math.log10(self.config.data_range) - 10 * torch.log10(mse)
        return values.mean().item()
