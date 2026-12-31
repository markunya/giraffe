from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping
import random
from pathlib import Path
from typing import Generic

import numpy as np
import torch
import torch.distributed as dist
from pydantic import BaseModel as PydanticModel, ConfigDict, Field
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.base import BatchT
from src.datasets.loader import InfiniteDataloader
from src.metrics.base import BaseMetric
from src.training.logger import CometLogger


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class TrainerConfig(PydanticModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    device: str = "auto"
    max_iterations: int = Field(default=10_000, gt=0)
    max_grad_norm: float | None = Field(default=1.0, gt=0)
    log_every: int = Field(default=100, gt=0)
    val_every: int = Field(default=500, gt=0)
    checkpoint_every: int = Field(default=1_000, gt=0)
    run_dir: Path = Path("runs")
    monitor: str | None = "psnr"


class BaseTrainer(Generic[BatchT], ABC):
    def __init__(
        self,
        config: TrainerConfig,
        models: Mapping[str, nn.Module],
        optimizers: Mapping[str, Optimizer],
        train_loader: InfiniteDataloader[BatchT],
        logger: CometLogger | None,
        val_loader: DataLoader[BatchT] | None = None,
        schedulers: Mapping[str, LRScheduler] | None = None,
        metrics: Mapping[str, BaseMetric] | None = None,
    ):
        """Move models to resolve_device(config.device) before creating optimizers."""
        self.config = config
        self.device = resolve_device(config.device)
        self.models = dict(models)
        self.optimizers = dict(optimizers)
        self.schedulers = dict(schedulers) if schedulers is not None else {}
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.scaler: torch.amp.GradScaler | None = None
        self.is_main = not dist.is_initialized() or dist.get_rank() == 0
        if self.is_main and logger is None:
            raise ValueError("The main process requires a logger")
        self.logger = logger
        self.step = 0
        self.best_metric: float | None = None
        self.metrics = dict(metrics) if metrics is not None else {}
        if len({metric.name for metric in self.metrics.values()}) != len(self.metrics):
            raise ValueError("Metric logging names must be unique")
        if val_loader is not None and config.monitor is not None and config.monitor not in self.metrics:
            raise ValueError(f"Monitor {config.monitor!r} is not present in validation metrics")

    def prepare_batch(self, batch: BatchT) -> BatchT:
        return batch.to(self.device)

    def to_train(self) -> None:
        for model in self.models.values():
            model.train()

    def to_eval(self) -> None:
        for model in self.models.values():
            model.eval()

    def learning_rates(self) -> dict[str, float]:
        return {
            f"{name}/group_{index}": float(group["lr"])
            for name, optimizer in self.optimizers.items()
            for index, group in enumerate(optimizer.param_groups)
        }

    def fit(self) -> None:
        """Train with an infinite loader; step counts completed iterations."""
        totals: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)

        if len(self.train_loader) == 0:
            raise ValueError("Training loader yields no batches; check batch_size and drop_last")
        iterator = iter(self.train_loader)
        with tqdm(
            total=self.config.max_iterations, initial=self.step, desc="Training",
            unit="batch", disable=not self.is_main,
        ) as progress:
            for step in range(self.step + 1, self.config.max_iterations + 1):
                self.to_train()
                batch = next(iterator)
                batch = self.prepare_batch(batch)
                values = self.train_step(batch)
                self.step = step

                for name, value in values.items():
                    totals[name] += value
                    counts[name] += 1
                progress.update(1)
                progress.set_postfix(values)
                is_last = step == self.config.max_iterations

                if step % self.config.log_every == 0 or is_last:
                    means = {name: total / counts[name] for name, total in totals.items()}
                    if dist.is_initialized():
                        reduced = torch.tensor(list(means.values()), device=self.device)
                        dist.reduce(reduced, dst=0)
                        if self.is_main:
                            means = dict(zip(means, (reduced / dist.get_world_size()).tolist()))
                    if self.is_main:
                        self.logger.log_metrics(means, step=step, prefix="train")
                        self.logger.log_metrics(self.learning_rates(), step=step, prefix="lr")
                    totals.clear()
                    counts.clear()

                validate = self.val_loader is not None and (step % self.config.val_every == 0 or is_last)
                if self.is_main and validate:
                    metrics = self.validate()
                    if self.config.monitor is not None:
                        value = metrics[self.config.monitor]
                        metric = self.metrics[self.config.monitor]
                        improved = self.best_metric is None or (
                            value > self.best_metric if metric.mode == "max"
                            else value < self.best_metric
                        )
                        if improved:
                            self.best_metric = value
                            self.save_checkpoint("best.pt")

                if self.is_main and (step % self.config.checkpoint_every == 0 or is_last):
                    self.save_checkpoint("last.pt")
                if validate and dist.is_initialized():
                    dist.barrier()

    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            raise ValueError("Validation requires a finite val_loader")
        return self.evaluate(self.val_loader, prefix="val")

    def evaluate_batch(
        self, batch: BatchT, prediction: torch.Tensor, prefix: str, log_examples: bool
    ) -> dict[str, float]:
        if log_examples:
            self.logger.log_images(batch, prediction, step=self.step, prefix=prefix)
        return {name: metric(prediction, batch) for name, metric in self.metrics.items()}

    @torch.inference_mode()
    def evaluate(
        self,
        loader: DataLoader[BatchT],
        prefix: str,
        prediction_fn: Callable[[BatchT], torch.Tensor | None] | None = None,
    ) -> dict[str, float]:
        """Average batch metric means; a predictor may skip unsupported batches."""
        predict = self.predict if prediction_fn is None else prediction_fn
        training_modes = {name: model.training for name, model in self.models.items()}
        self.to_eval()
        totals: dict[str, float] = defaultdict(float)
        num_samples = 0
        num_seen = 0
        try:
            for batch in tqdm(loader, desc=prefix.capitalize(), leave=False):
                batch = self.prepare_batch(batch)
                batch_size = batch.src.shape[0]
                num_seen += batch_size
                prediction = predict(batch)
                if prediction is None:
                    continue
                scores = self.evaluate_batch(batch, prediction, prefix, log_examples=num_samples == 0)
                for name, value in scores.items():
                    totals[name] += value * batch_size
                num_samples += batch_size

            if num_seen == 0:
                raise ValueError(f"{prefix.capitalize()} loader yields no samples")
            self.logger.log_metrics(
                {"num_samples": float(num_samples)}, step=self.step, prefix=prefix
            )
            if num_samples == 0:
                return {}
            values = {name: total / num_samples for name, total in totals.items()}
            self.logger.log_metrics(
                {
                    (self.metrics[name].name if name in self.metrics else name): value
                    for name, value in values.items()
                },
                step=self.step,
                prefix=prefix,
            )
            return values
        finally:
            for name, model in self.models.items():
                model.train(training_modes[name])

    def save_checkpoint(self, filename: str = "last.pt") -> Path:
        numpy_state = np.random.get_state()
        state = {
            "models": {name: model.state_dict() for name, model in self.models.items()},
            "optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
            "schedulers": {name: scheduler.state_dict() for name, scheduler in self.schedulers.items()},
            "step": self.step,
            "best_metric": self.best_metric,
            "trainer_config": self.config.model_dump(mode="json"),
            "experiment_key": self.logger.experiment_key,
            "rng": {
                "python": random.getstate(),
                "numpy": (
                    numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                    int(numpy_state[3]), float(numpy_state[4]),
                ),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
            },
        }
        if self.scaler is not None and self.scaler.is_enabled():
            state["scaler"] = self.scaler.state_dict()
        return self._write_checkpoint(filename, state)

    def _write_checkpoint(self, filename: str, state: dict) -> Path:
        path = self.config.run_dir.expanduser().resolve() / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        for name, components in (
            ("models", self.models), ("optimizers", self.optimizers), ("schedulers", self.schedulers),
        ):
            if set(state[name]) != set(components):
                raise ValueError(f"Checkpoint {name} do not match the current experiment")
        for name, model in self.models.items():
            model.load_state_dict(state["models"][name])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        for name, scheduler in self.schedulers.items():
            scheduler.load_state_dict(state["schedulers"][name])
        if self.scaler is not None and self.scaler.is_enabled() and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.best_metric = state["best_metric"]
        rng = state["rng"]
        random.setstate(rng["python"])
        numpy_state = rng["numpy"]
        np.random.set_state((
            numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
            numpy_state[2], numpy_state[3], numpy_state[4],
        ))
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng["mps"] is not None and torch.backends.mps.is_available():
            torch.mps.set_rng_state(rng["mps"])

    @abstractmethod
    def train_step(self, batch: BatchT) -> dict[str, float]:
        """Update parameters and return scalar values for logging."""
        ...

    @abstractmethod
    def predict(self, batch: BatchT) -> torch.Tensor:
        """Return model predictions for the batch."""
        ...
