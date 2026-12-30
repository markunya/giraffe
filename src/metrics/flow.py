import torch
from torch import nn

from src.datasets.stl10_masked import MaskedBatch
from src.metrics.psnr import PSNR


def outside_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reduce [B, K, H, W] maps separately for each image and candidate."""
    counts = (~mask).sum(dim=(-2, -1))
    if (counts == 0).any():
        raise ValueError("Expected at least one unknown pixel in each image")
    return values.masked_fill(mask, 0).sum(dim=(-2, -1)) / counts


class FlowPSNR(PSNR):
    name = "MeanPSNROutsideMask"

    def scores(self, prediction: torch.Tensor, batch: MaskedBatch) -> torch.Tensor:
        if batch.tgt is None:
            raise ValueError("PSNR requires a target")
        if self.config.clamp:
            prediction = prediction.clamp(0, self.config.data_range)
        error = (prediction - batch.tgt[:, None]).square().mean(dim=2)
        mse = outside_mean(error, batch.mask)
        return 10 * torch.log10(self.config.data_range ** 2 / mse)

    def __call__(self, prediction: torch.Tensor, batch: MaskedBatch) -> float:
        return self.scores(prediction, batch).mean().item()


class BestFlowPSNR(FlowPSNR):
    name = "BestOfKPSNROutsideMask"

    def __call__(self, prediction: torch.Tensor, batch: MaskedBatch) -> float:
        return self.scores(prediction, batch).amax(dim=1).mean().item()


def lpips_scores(
    network: nn.Module, prediction: torch.Tensor, batch: MaskedBatch
) -> dict[str, float]:
    if batch.tgt is None:
        raise ValueError("LPIPS requires a target")
    batch_size, k = prediction.shape[:2]

    def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        maps = network(a.flatten(0, 1), b.flatten(0, 1), normalize=True)
        return outside_mean(maps.reshape(batch_size, -1, *maps.shape[-2:]), batch.mask)

    scores = distance(prediction, batch.tgt[:, None].expand_as(prediction))
    results = {
        "MeanLPIPSOutsideMask": scores.mean().item(),
        "BestOfKLPIPSOutsideMask": scores.amin(dim=1).mean().item(),
    }
    if k > 1:
        left, right = torch.triu_indices(k, k, offset=1, device=prediction.device)
        pairs = distance(prediction[:, left], prediction[:, right])
        results["PairwiseLPIPSOutsideMask"] = pairs.mean().item()
    return results
