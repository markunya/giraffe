from collections.abc import Mapping

import comet_ml
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from pydantic import BaseModel as PydanticModel, ConfigDict, Field

from src.datasets.base import BaseBatch


class CometLoggerConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    project_name: str = Field(default="giraffe", min_length=1)
    workspace: str | None = None
    experiment_name: str | None = None
    experiment_key: str | None = Field(default=None, min_length=32, max_length=50)
    tags: tuple[str, ...] = ()
    max_images: int = Field(default=4, ge=0)


class CometLogger:
    def __init__(self, config: CometLoggerConfig):
        self.config = config
        self.experiment = comet_ml.start(
            project_name=config.project_name,
            workspace=config.workspace,
            experiment_key=config.experiment_key,
            mode="get" if config.experiment_key is not None else "create",
            online=True,
        )
        if config.experiment_name is not None:
            self.experiment.set_name(config.experiment_name)
        if config.tags:
            self.experiment.add_tags(list(config.tags))

    @property
    def experiment_key(self) -> str:
        return self.experiment.get_key()

    def log_config(self, config: DictConfig) -> None:
        parameters = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        self.experiment.log_parameters(parameters)
        self.experiment.log_asset_data(
            OmegaConf.to_yaml(config, resolve=True),
            file_name="config.yaml",
        )

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int,
        prefix: str = "train",
    ) -> None:
        self.experiment.log_metrics(
            {f"{prefix}/{name}": float(value) for name, value in metrics.items()},
            step=step,
        )

    def log_images(
        self,
        batch: BaseBatch,
        prediction: torch.Tensor,
        step: int,
        prefix: str = "val",
    ) -> None:
        images = {"src": batch.src, "prediction": prediction}
        if batch.tgt is not None:
            images["tgt"] = batch.tgt

        for index, name in enumerate(batch.name[:self.config.max_images]):
            for kind, tensors in images.items():
                image = tensors[index].detach().float().cpu().clamp(0, 1)
                image_data = image.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                if image_data.shape[-1] == 1:
                    image_data = image_data[..., 0]
                image_name = f"{prefix}/{name}/{kind}"
                result = self.experiment.log_image(
                    Image.fromarray(image_data),
                    name=image_name,
                    step=step,
                )
                if result is None:
                    raise RuntimeError(f"Comet did not accept image {image_name!r} at step {step}")

    def close(self) -> None:
        self.experiment.end()
