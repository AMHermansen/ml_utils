"""Modules and utilities for PyTorch Lightning integration."""

from argparse import Namespace
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch as th
from lightning import LightningModule, Trainer
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from torch.nn import Module
from typing_extensions import override

from ml_utils.torch_utils.optim import AdamWS, Muon, suitable_for_muon

if TYPE_CHECKING:
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.utilities.types import (
        OptimizerLRSchedulerConfig,
    )
    from wandb.sdk.wandb_run import Run


class WandbCSVLogger(Logger):
    """Lightning logger that duplicates logging to WandB and a local CSV file.

    Composes a ``WandbLogger`` and a ``CSVLogger`` and forwards every call to
    both. This is deliberately composition rather than multiple inheritance:
    ``WandbLogger`` and ``CSVLogger`` both override the same methods (e.g.
    ``log_metrics``, ``log_hyperparams``) without calling ``super()``, so
    inheriting from both would silently drop one implementation depending on
    MRO. Explicit forwarding avoids that hazard.
    """

    def __init__(
        self,
        save_dir: str | Path,
        name: str | None = None,
        project: str | None = None,
        version: str | None = None,
        tags: list[str] | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
        csv_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Constructs the combined WandB and CSV logger.

        Args:
            save_dir: Directory under which both the WandB run and the CSV
                logs are saved.
            name: Experiment name, forwarded to both loggers.
            project: WandB project name.
            version: Shared run id/version used for both loggers. If None,
                one is generated so the CSV log directory and the WandB run
                id always match.
            tags: Tags to attach to the WandB run.
            wandb_kwargs: Additional keyword arguments forwarded to
                ``WandbLogger``.
            csv_kwargs: Additional keyword arguments forwarded to
                ``CSVLogger``.
        """
        if version is None:
            import wandb.util

            version = wandb.util.generate_id()

        self._wandb_logger = WandbLogger(
            save_dir=str(save_dir),
            name=name,
            project=project,
            version=version,
            tags=tags,
            **(wandb_kwargs or {}),
        )
        self._csv_logger = CSVLogger(
            save_dir=str(save_dir),
            name=name or "csv_logs",
            version=version,
            **(csv_kwargs or {}),
        )

    @property
    def wandb_logger(self) -> WandbLogger:
        """The underlying ``WandbLogger`` instance."""
        return self._wandb_logger

    @property
    def csv_logger(self) -> CSVLogger:
        """The underlying ``CSVLogger`` instance."""
        return self._csv_logger

    @property
    def experiment(self) -> "Run":
        """The WandB run object.

        For direct CSV file access, use ``csv_logger.experiment`` instead.
        """
        return self._wandb_logger.experiment

    @property
    @override
    def name(self) -> str | None:
        """The experiment name, as reported by the WandB logger."""
        return self._wandb_logger.name

    @property
    @override
    def version(self) -> str | int | None:
        """The shared run id/version used by both loggers."""
        return self._wandb_logger.version

    @property
    @override
    def save_dir(self) -> str | None:
        """The directory both loggers save into."""
        return self._wandb_logger.save_dir

    @override
    def log_metrics(
        self, metrics: Mapping[str, float], step: int | None = None
    ) -> None:
        """Logs metrics to both WandB and the CSV file."""
        self._wandb_logger.log_metrics(metrics, step)
        self._csv_logger.log_metrics(
            cast("dict[str, th.Tensor | float]", dict(metrics)), step
        )

    @override
    def log_hyperparams(
        self, params: dict[str, Any] | Namespace, *args: Any, **kwargs: Any
    ) -> None:
        """Logs hyperparameters to both WandB and the CSV file."""
        self._wandb_logger.log_hyperparams(params, *args, **kwargs)
        self._csv_logger.log_hyperparams(params)

    @override
    def log_graph(self, model: Module, input_array: th.Tensor | None = None) -> None:
        """Logs the model graph to WandB (unsupported by the CSV logger)."""
        self._wandb_logger.log_graph(model, input_array)

    @override
    def save(self) -> None:
        """Flushes both loggers to disk/network."""
        self._wandb_logger.save()
        self._csv_logger.save()

    @override
    def finalize(self, status: str) -> None:
        """Finalizes both loggers at the end of a run."""
        self._wandb_logger.finalize(status)
        self._csv_logger.finalize(status)

    @override
    def after_save_checkpoint(self, checkpoint_callback: "ModelCheckpoint") -> None:
        """Notifies both loggers that a checkpoint was saved."""
        self._wandb_logger.after_save_checkpoint(checkpoint_callback)
        self._csv_logger.after_save_checkpoint(checkpoint_callback)


class WandBSaveConfigCallback(SaveConfigCallback):
    @override
    def save_config(
        self, trainer: Trainer, pl_module: LightningModule, stage: str
    ) -> None:
        if isinstance(trainer.logger, (WandbLogger, WandbCSVLogger)):
            logger = cast("WandbLogger", trainer.logger)
            assert trainer.log_dir is not None, "Trainer log_dir is None."
            experiment = logger.experiment
            experiment.log_artifact(
                artifact_or_path=Path(trainer.log_dir, self.config_filename),
                name="cli_config",
            )


@dataclass
class LightningConfig:
    """Configuration for PyTorch Lightning training.

    Attributes:
        optimizer_class: The optimizer class to use (default: AdamW).
        optimizer_kwargs: Keyword arguments for the optimizer.
        scheduler_class: The learning rate scheduler class.
        scheduler_kwargs: Keyword arguments for the scheduler.
        scheduler_config: Configuration for the scheduler.
    """

    optimizer_class: type[th.optim.Optimizer] = field(default=AdamWS)
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    scheduler_class: type[th.optim.lr_scheduler.LRScheduler] | None = None
    scheduler_kwargs: dict[str, Any] = field(default_factory=dict)
    scheduler_config: dict[str, Any] = field(default_factory=dict)


def configure_optimizer_standard(
    model: LightningModule, lightning_config: LightningConfig
) -> "OptimizerLRSchedulerConfig":
    optimizer = lightning_config.optimizer_class(
        filter(lambda p: p.requires_grad, model.parameters()),
        **lightning_config.optimizer_kwargs,
    )
    config = {
        "optimizer": optimizer,
    }
    if lightning_config.scheduler_class is not None:
        scheduler = lightning_config.scheduler_class(
            optimizer, **lightning_config.scheduler_kwargs
        )
        config.update({  # type: ignore
            "lr_scheduler": {  # type: ignore
                "scheduler": scheduler,
                **lightning_config.scheduler_config,
            }
        })
    return cast("OptimizerLRSchedulerConfig", config)


def configure_muon_optimizer(
    muon_parameter_candidates: Iterable[th.nn.Parameter],
    remaining_parameters: Iterable[th.nn.Parameter],
    lightning_config: LightningConfig,
):
    """Configure optimizer and scheduler for Muon optimizer.

    This function sets up the optimizer and learning rate scheduler
    specifically for Muon models, using the provided Lightning configuration.
    """
    muon_params = filter(
        lambda p: p.requires_grad and suitable_for_muon(p), muon_parameter_candidates
    )
    adam_params1 = filter(
        lambda p: p.requires_grad and not suitable_for_muon(p), muon_params
    )
    adam_params2 = filter(lambda p: p.requires_grad, remaining_parameters)

    muon_group = {
        "params": muon_params,
        "lr": lightning_config.optimizer_kwargs.get(
            "muon_lr",
            0.001,
        ),
        "momentum": lightning_config.optimizer_kwargs.get(
            "muon_momentum",
            0.95,
        ),
        "weight_decay": lightning_config.optimizer_kwargs.get(
            "muon_weight_decay",
            0.01,
        ),
        "use_muon": True,
    }

    adam_group = {
        "params": chain(adam_params1, adam_params2),
        "lr": lightning_config.optimizer_kwargs.get(
            "adam_lr",
            3e-4,
        ),
        "betas": lightning_config.optimizer_kwargs.get(
            "adam_betas",
            (0.9, 0.95),
        ),
        "eps": lightning_config.optimizer_kwargs.get(
            "adam_eps",
            1e-10,
        ),
        "weight_decay": lightning_config.optimizer_kwargs.get(
            "adam_weight_decay", 0.01
        ),
        "use_muon": False,
    }
    optimizer = Muon([muon_group, adam_group])
    config = {
        "optimizer": optimizer,
    }
    if lightning_config.scheduler_class is not None:
        scheduler = lightning_config.scheduler_class(
            optimizer, **lightning_config.scheduler_kwargs
        )
        config.update({  # type: ignore
            "lr_scheduler": {  # type: ignore
                "scheduler": scheduler,
                **lightning_config.scheduler_config,
            }
        })
    return cast("OptimizerLRSchedulerConfig", config)
