import hashlib
from abc import ABC, abstractmethod

import torch
from pydantic import BaseModel as PydanticModel, ConfigDict


class BaseTransformConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    deterministic: bool = False


class BaseTransform(ABC):
    def __init__(self, config: BaseTransformConfig):
        self.config = config

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        generator = self.make_generator(x) if self.config.deterministic else None
        return self._apply(x, generator)

    @staticmethod
    def make_generator(x: torch.Tensor, namespace: bytes = b"") -> torch.Generator:
        pixels = x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        digest = hashlib.blake2b(pixels + namespace, digest_size=8).digest()
        return torch.Generator().manual_seed(int.from_bytes(digest, "little"))

    @abstractmethod
    def _apply(
        self, x: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        ...
