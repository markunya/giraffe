import torch
from abc import ABC, abstractmethod
from typing import Literal
from pydantic import BaseModel as PydanticModel, ConfigDict
from src.datasets.base import BaseBatch

class BaseMetricConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

class BaseMetric(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique readable name used in experiment logs."""
        ...

    @property
    @abstractmethod
    def mode(self) -> Literal["min", "max"]:
        """Direction in which the metric improves."""
        ...

    def __init__(self, config: BaseMetricConfig):
        self.config = config

    @abstractmethod
    def __call__(self, prediction: torch.Tensor, batch: BaseBatch) -> float:
        """Return the mean metric value over images in the batch."""
        ...
