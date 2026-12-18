from typing import Literal

import torch

from src.datasets.stl10_contrastive import ContrastiveBatch
from src.metrics.base import BaseMetric


def nearest_neighbor(similarity: torch.Tensor) -> torch.Tensor:
    return similarity.clone().fill_diagonal_(-torch.inf).argmax(dim=1)


class RetrievalAccuracy(BaseMetric):
    name = "retrieval_accuracy@1"
    mode: Literal["max"] = "max"

    def __call__(self, similarity: torch.Tensor, batch: ContrastiveBatch) -> float:
        return (nearest_neighbor(similarity) == batch.positive).float().mean().item()


class PositiveSimilarity(BaseMetric):
    name = "positive_cosine"
    mode: Literal["max"] = "max"

    def __call__(self, similarity: torch.Tensor, batch: ContrastiveBatch) -> float:
        return similarity.gather(1, batch.positive[:, None]).mean().item()


class NegativeSimilarity(BaseMetric):
    name = "negative_cosine"
    mode: Literal["min"] = "min"

    def __call__(self, similarity: torch.Tensor, batch: ContrastiveBatch) -> float:
        positives = similarity.gather(1, batch.positive[:, None]).squeeze(1)
        negatives = similarity.sum(dim=1) - similarity.diagonal() - positives
        return (negatives / (similarity.shape[1] - 2)).mean().item()


class HardNegativeSimilarity(BaseMetric):
    name = "hard_negative_cosine"
    mode: Literal["min"] = "min"

    def __call__(self, similarity: torch.Tensor, batch: ContrastiveBatch) -> float:
        return similarity.gather(1, batch.hard_negative[:, None]).mean().item()
