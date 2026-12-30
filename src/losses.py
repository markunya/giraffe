from collections.abc import Mapping

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn import functional as F


class LossTerm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    coef: float = Field(ge=0, allow_inf_nan=False)
    inputs: tuple[str, ...] = Field(min_length=1)
    loss: nn.Module


class LossBuilder(nn.Module):
    """Combine named scalar losses using positional arguments from the trainer."""

    def __init__(self, losses: Mapping[str, dict]):
        super().__init__()
        terms = {name: LossTerm.model_validate(spec) for name, spec in losses.items()}
        if not any(term.coef > 0 for term in terms.values()):
            raise ValueError("At least one loss must have a positive coefficient")
        if "total" in terms:
            raise ValueError("'total' is reserved for the weighted loss")
        self.terms = terms
        self.losses = nn.ModuleDict({name: term.loss for name, term in terms.items()})

    def forward(
        self, *, scales: Mapping[str, float] | None = None, **tensors: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        values = {}
        for name, loss in self.losses.items():
            term = self.terms[name]
            if term.coef == 0:
                continue
            missing = set(term.inputs) - tensors.keys()
            if missing:
                raise ValueError(f"Missing inputs for loss {name}: {sorted(missing)}")
            values[name] = loss(*(tensors[key] for key in term.inputs))
        scales = scales or {}
        total = sum(
            self.terms[name].coef * scales.get(name, 1.0) * value
            for name, value in values.items()
        )
        metrics = {name: value.detach().item() for name, value in values.items()}
        metrics["total"] = total.detach().item()
        return total, metrics


class GeneratorHingeLoss(nn.Module):
    def forward(self, fake_logits: torch.Tensor) -> torch.Tensor:
        return -fake_logits.mean()


class DiscriminatorHingeLoss(nn.Module):
    def forward(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        return F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
