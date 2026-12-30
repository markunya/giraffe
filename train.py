import copy
import json
import random
from pathlib import Path
from uuid import uuid4

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from src.datasets.loader import InfiniteDataloader
from src.training.trainer import resolve_device


def build_optimization(config: DictConfig, model: torch.nn.Module):
    optimizer = instantiate(
        config.optimizer,
        params=(parameter for parameter in model.parameters() if parameter.requires_grad),
        _convert_="all",
    )
    scheduler = (
        instantiate(config.scheduler, optimizer=optimizer)
        if config.get("scheduler") is not None else None
    )
    return optimizer, scheduler


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(config: DictConfig) -> None:
    name = config.logger.config.experiment_name
    if name is None:
        choices = HydraConfig.get().runtime.choices
        name = "-".join(
            [choices["model"], choices["dataset"], choices["criterion"], uuid4().hex[:4]]
        )
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Experiment name must be a non-empty directory name")

    run_dir = Path(config.training.run_dir).expanduser().resolve() / name
    run_dir.mkdir(parents=True, exist_ok=False)
    config.training.run_dir = str(run_dir)
    config.logger.config.experiment_name = name
    config.evaluation_transform = OmegaConf.merge(
        config.evaluation_transform, {"config": {"deterministic": True}}
    )
    if "discriminator" in config and config.get("scheduler") is not None and config.scheduler.T_max is None:
        config.scheduler.T_max = (
            config.training.max_iterations - config.training.discriminator_warmup
        )
    OmegaConf.resolve(config)
    OmegaConf.save(config, run_dir / "config.yaml")
    print(f"Experiment: {name}\nRun directory: {run_dir}", flush=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    training_config = instantiate(config.training)
    loader_config = instantiate(config.loader)
    dataset = instantiate(config.dataset)
    validation_size = int(len(dataset) * loader_config.validation_fraction)
    if not 0 < validation_size < len(dataset):
        raise ValueError("The split must contain at least one train and validation image")
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(config.seed)
    ).tolist()
    validation_indices = indices[:validation_size][:loader_config.validation_limit]
    train_indices = indices[validation_size:]
    (run_dir / "split_indices.json").write_text(
        json.dumps({"train": train_indices, "validation": validation_indices})
    )

    validation_dataset = dataset.for_evaluation((instantiate(config.evaluation_transform),))
    train_loader = InfiniteDataloader(
        dataset,
        batch_size=loader_config.batch_size,
        num_workers=loader_config.num_workers,
        sampler=SubsetRandomSampler(
            train_indices, generator=torch.Generator().manual_seed(config.seed)
        ),
        drop_last=True,
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices),
        batch_size=loader_config.eval_batch_size,
        num_workers=loader_config.num_workers,
        collate_fn=validation_dataset.collate_fn,
        # Extra validation passes must not advance the training RNG.
        generator=torch.Generator().manual_seed(config.seed),
        shuffle=False,
    )
    print(
        f"Train: {len(train_indices)}, validation: {len(validation_indices)}",
        flush=True,
    )

    device = resolve_device(training_config.device)
    model = instantiate(config.model).to(device)
    criterion = instantiate(config.criterion).to(device)
    optimizer, scheduler = build_optimization(config, model)
    trainer_kwargs = {}
    if "discriminator" in config:
        # FiLM consumes extra random draws after the shared U-Net is initialized.
        torch.manual_seed(config.seed + 1)
        disc = config.discriminator
        discriminator = instantiate(disc.model).to(device)
        disc_optimizer, disc_scheduler = build_optimization(disc, discriminator)
        trainer_kwargs = {
            "discriminator": discriminator,
            "discriminator_optimizer": disc_optimizer,
            "discriminator_scheduler": disc_scheduler,
            "discriminator_criterion": instantiate(disc.criterion).to(device),
        }
        print(discriminator, flush=True)
    metrics = instantiate(config.metrics, _convert_="all")
    print(f"Device: {device}\n{model}", flush=True)

    logger = instantiate(config.logger)
    try:
        logger.log_config(config)
        trainer = instantiate(
            config.trainer,
            training_config,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=validation_loader,
            metrics=metrics,
            logger=logger,
            _convert_="all",
            **trainer_kwargs,
        )
        # Start data augmentation from the same seed regardless of model size.
        torch.manual_seed(config.seed)
        trainer.fit()

        checkpoint_name = "best.pt" if training_config.monitor is not None else "last.pt"
        checkpoint = run_dir / "checkpoints" / checkpoint_name
        trainer.load_checkpoint(checkpoint)
        test_config = copy.deepcopy(config.dataset)
        test_config.config.split = "test"
        test_config.transforms = [config.evaluation_transform]
        test_dataset = instantiate(test_config).for_evaluation(
            (instantiate(config.evaluation_transform),)
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=loader_config.eval_batch_size,
            num_workers=loader_config.num_workers,
            collate_fn=test_dataset.collate_fn,
            shuffle=False,
        )
        results = trainer.evaluate(test_loader, prefix="test")
        (run_dir / "test_metrics.json").write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "iteration": trainer.step,
            "metrics": results,
        }, indent=2))
        print(f"Test ({checkpoint_name}, iteration {trainer.step}): {results}", flush=True)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
