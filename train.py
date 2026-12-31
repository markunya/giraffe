import copy
import json
import os
import random
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import hydra
import numpy as np
import torch
import torch.distributed as dist
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler, Subset, SubsetRandomSampler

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
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        run(config, rank=0, world_size=1)
        return
    if HydraConfig.get().runtime.choices["trainer"] != "flow":
        raise ValueError("Distributed training is supported only by the flow trainer")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    config.device = f"cuda:{local_rank}"
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        run(config, rank=dist.get_rank(), world_size=world_size)
    finally:
        dist.destroy_process_group()


def run(config: DictConfig, rank: int, world_size: int) -> None:
    name = config.logger.config.experiment_name
    if name is None:
        choices = HydraConfig.get().runtime.choices
        name = "-".join(
            [choices["model"], choices["dataset"], choices["criterion"], uuid4().hex[:4]]
        )
    if world_size > 1:
        names = [name]
        dist.broadcast_object_list(names, src=0)
        name = names[0]
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Experiment name must be a non-empty directory name")

    run_dir = Path(config.training.run_dir).expanduser().resolve() / name
    if rank == 0:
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
    if rank == 0:
        OmegaConf.save(config, run_dir / "config.yaml")
        print(f"Experiment: {name}\nRun directory: {run_dir}", flush=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    training_config = instantiate(config.training)
    loader_config = instantiate(config.loader)
    if loader_config.batch_size % world_size:
        raise ValueError("Global batch size must be divisible by the number of ranks")
    # Only rank zero downloads and indexes the shared dataset.
    if rank != 0:
        dist.barrier()
    dataset = instantiate(config.dataset)
    if world_size > 1 and rank == 0:
        dist.barrier()
    validation_size = loader_config.validation_size or int(len(dataset) * loader_config.validation_fraction)
    if not 0 < validation_size < len(dataset):
        raise ValueError("The split must contain at least one train and validation image")
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(config.seed)
    ).tolist()
    validation_indices = indices[:validation_size][:loader_config.validation_limit]
    train_indices = indices[validation_size:]
    if rank == 0:
        (run_dir / "split_indices.json").write_text(
            json.dumps({"train": train_indices, "validation": validation_indices})
        )

    validation_dataset = dataset.for_evaluation((instantiate(config.evaluation_transform),))
    if world_size > 1:
        train_dataset = Subset(dataset, train_indices)
        sampler = DistributedSampler(train_dataset, seed=config.seed, drop_last=True)
    else:
        train_dataset = dataset
        sampler = SubsetRandomSampler(
            train_indices, generator=torch.Generator().manual_seed(config.seed)
        )
    local_batch = loader_config.batch_size // world_size
    print(f"Rank {rank}/{world_size}, local batch {local_batch}, device {config.device}", flush=True)
    workers = loader_config.num_workers
    worker_options = {}
    if world_size > 1 and workers:
        # Forking a process after NCCL initialization can deadlock.
        worker_options = {"multiprocessing_context": "spawn", "prefetch_factor": 1}
    train_loader = InfiniteDataloader(
        train_dataset,
        batch_size=local_batch,
        num_workers=workers,
        sampler=sampler,
        drop_last=True,
        persistent_workers=bool(worker_options),
        **worker_options,
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices),
        batch_size=loader_config.eval_batch_size,
        num_workers=loader_config.num_workers,
        collate_fn=validation_dataset.collate_fn,
        # Extra validation passes must not advance the training RNG.
        generator=torch.Generator().manual_seed(config.seed),
        shuffle=False,
        **worker_options,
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
    if rank == 0:
        print(f"Device: {device}\n{model}", flush=True)

    logger = instantiate(config.logger) if rank == 0 else None
    try:
        if logger is not None:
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
        torch.manual_seed(config.seed + rank)
        if world_size > 1:
            random.seed(config.seed + rank)
            np.random.seed(config.seed + rank)
        trainer.fit()
        if rank != 0:
            return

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
            **worker_options,
        )
        results = trainer.evaluate(test_loader, prefix="test")
        (run_dir / "test_metrics.json").write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "iteration": trainer.step,
            "metrics": results,
        }, indent=2))
        print(f"Test ({checkpoint_name}, iteration {trainer.step}): {results}", flush=True)
    finally:
        if logger is not None:
            logger.close()


if __name__ == "__main__":
    main()
