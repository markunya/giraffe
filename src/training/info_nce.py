import math

import torch
from torch import nn
from torch.nn import functional as F


def cosine_matrix(vectors: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(vectors.float(), dim=1)
    return normalized @ normalized.T


class InfoNCE(nn.Module):
    def __init__(self, temperature: float):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = temperature

    def forward(self, projections: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        logits = cosine_matrix(projections) / self.temperature
        logits.fill_diagonal_(-torch.inf)
        return F.cross_entropy(logits, positive)
