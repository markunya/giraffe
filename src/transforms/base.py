from abc import ABC, abstractmethod
import torch
from pydantic import BaseModel as PydanticModel, ConfigDict

class BaseTransformConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

class BaseTransform(ABC):
    def __init__(self, config: BaseTransformConfig):
        self.config = config    

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        ...