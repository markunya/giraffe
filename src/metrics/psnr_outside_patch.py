import math

import torch

from src.datasets.base import BaseBatch
from src.datasets.stl10_patch import PatchBatch
from src.metrics.psnr import PSNR


class PSNROutsidePatch(PSNR):
    name: str = "PSNROutsidePatch"

    def __call__(self, prediction: torch.Tensor, batch: BaseBatch) -> float:
        if not isinstance(batch, PatchBatch):
            raise TypeError("PSNROutsidePatch requires PatchBatch")
        if batch.tgt is None:
            raise ValueError("PSNR requires a target image")
        if prediction.shape != batch.tgt.shape:
            raise ValueError("Prediction and target must have the same shape")
        prediction = prediction.float()
        if self.config.clamp:
            prediction = prediction.clamp(0, self.config.data_range)

        top, left, height, width = batch.crop_box.unbind(dim=1)
        rows = torch.arange(prediction.shape[-2], device=prediction.device)[None, :, None]
        columns = torch.arange(prediction.shape[-1], device=prediction.device)[None, None, :]
        inside = (
            (rows >= top[:, None, None])
            & (rows < (top + height)[:, None, None])
            & (columns >= left[:, None, None])
            & (columns < (left + width)[:, None, None])
        )
        outside = ~inside
        num_pixels = outside.sum(dim=(1, 2))
        if (num_pixels == 0).any():
            raise ValueError("PSNROutsidePatch requires pixels outside the crop")
        error = (prediction - batch.tgt.float()).square().mean(dim=1)
        mse = error.masked_fill(inside, 0).sum(dim=(1, 2)) / num_pixels
        values = 20 * math.log10(self.config.data_range) - 10 * torch.log10(mse)
        return values.mean().item()
