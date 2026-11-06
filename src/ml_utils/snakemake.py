"""Module containing functionality to help with Snakemake workflows."""

import inspect
import json
import warnings
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
)
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from typing_extensions import override

from ml_utils.callbacks.rolling_last_checkpoint import RollingLastModelCheckpoint
from ml_utils.callbacks.training_health import TrainingHealthMonitor

if TYPE_CHECKING:
    import lightning.pytorch as pl


class SnakemakeConfirmFinish(Callback):
    """A callback to confirm the completion of a training run in Snakemake.

    This callback is used to signal that the training process has finished successfully.
    This callback should only be used in Snakemake workflows in conjunction with
    LightningCLI.
    """

    def __init__(
        self,
        output_file: str | Path,
        msg: str | None = None,
    ):
        """Constructs the SnakemakeConfirmFinish callback.

        A callback to help snakemake confirm that a training has finished successfully.

        Args:
            output_file: The path to the output file that will be created to signal
                completion.
            msg: A message to write into the output file. If None, a default message is
                used.
        """
        super().__init__()
        self._output_file = Path(output_file)
        self._msg = (
            msg
            if msg is not None
            else "Run completed successfully.\nOnly needed for snakemake.\n"
        )

    def _write_confirmation(self):
        if not self._output_file.parent.exists():
            self._output_file.parent.mkdir(parents=True, exist_ok=True)
        with self._output_file.open("w") as f:
            f.write(self._msg)

    @override
    def teardown(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str
    ) -> None:
        """Writes the confirmation file upon training completion.

        Args:
            trainer: The Trainer instance.
            pl_module: The LightningModule instance.
            stage: The stage of training ('fit', 'validate', 'test', or 'predict').
        """
        self._write_confirmation()


def process_additional_params(prefix: str, **kwargs) -> list[str]:
    """Processes additional parameters for command generation.

    Args:
        prefix: The prefix to use for the parameters.
        **kwargs: Additional keyword arguments to process.

    Returns:
        A list of strings representing the additional parameters in command format.
    """
    params = []
    for key, value in kwargs.items():
        if isinstance(value, str):
            value_str = f'"{value}"'
        elif isinstance(value, (list, tuple)):
            value_str = f"'{json.dumps(list(value), separators=(',', ':'))}'"
        else:
            value_str = str(value)
        params.append(f"--{prefix}.{key}={value_str}")
    return params


def _unknown_constructor_kwargs(cls: type, kwargs: Mapping[str, object]) -> set[str]:
    """Return the kwarg names not accepted by the class constructor."""
    parameters = inspect.signature(cls.__init__).parameters.values()
    if any(param.kind is param.VAR_KEYWORD for param in parameters):
        return set()
    valid_names = {param.name for param in parameters if param.name != "self"}
    return set(kwargs) - valid_names


def build_class_command(key: str, cls: type, append: bool = True, /, **kwargs) -> str:
    """Builds a LightningCLI override string that instantiates a class at a config path.

    The class import path is derived by reflection from ``cls``, and the keyword
    arguments are formatted as LightningCLI constructor overrides. ``key``, ``cls``,
    and ``append`` are positional-only so that a constructor argument named ``key``,
    ``cls``, or ``append`` cannot collide with this function's own parameters.

    Args:
        key: The jsonargparse config target, e.g. "trainer.callbacks" or
            "trainer.logger".
        cls: The class to instantiate; its import path is derived from
            ``cls.__module__`` and ``cls.__name__``.
        append: If True, emit the list-append form (``--key+=path`` with parameters
            under ``--key.<param>``), used for list fields such as callbacks. If False,
            emit the single-assign form (``--key.class_path=path`` with parameters under
            ``--key.init_args.<param>``), used for single-object fields such as the
            logger.
        **kwargs: Constructor arguments for ``cls``, validated against its ``__init__``
            signature and formatted as LightningCLI overrides.

    Returns:
        A command string to be used in a Snakemake workflow for instantiating ``cls``.

    Raises:
        TypeError: If a keyword argument is not accepted by the ``cls`` constructor
            (unless the constructor accepts arbitrary keyword arguments).
    """
    unknown = _unknown_constructor_kwargs(cls, kwargs)
    if unknown:
        raise TypeError(
            f"{cls.__name__} does not accept constructor argument(s): "
            f"{', '.join(sorted(unknown))}"
        )
    class_path = f"{cls.__module__}.{cls.__name__}"
    if append:
        parts = [f"--{key}+={class_path}"]
        param_prefix = key
    else:
        parts = [f"--{key}.class_path={class_path}"]
        param_prefix = f"{key}.init_args"
    parts.extend(process_additional_params(param_prefix, **kwargs))
    return " ".join(parts)


def add_snakemake_confirm_callback_command(output_file: str | Path) -> str:
    """Generates a command string to add the SnakemakeConfirmFinish callback.

    Args:
        output_file: The path to the output file that signals completion.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        SnakemakeConfirmFinish callback.

    See Also:
        SnakemakeConfirmFinish
    """
    return build_class_command(
        "trainer.callbacks",
        SnakemakeConfirmFinish,
        True,
        output_file=output_file,
    )


def add_checkpoint_command(
    dir_path: Path,
    monitor: str,
    mode: str = "min",
    filename: str = "{epoch:02d}",
    save_top_k: int = 3,
    save_last: bool = True,
    **kwargs,
) -> str:
    """Builds a Snakemake command string adding a RollingLastModelCheckpoint callback.

    Args:
        dir_path: The directory path where checkpoints will be saved.
        monitor: The metric name to monitor for saving checkpoints.
        mode: The mode for monitoring ('min' or 'max').
        filename: The filename template for saved checkpoints.
        save_top_k: The number of top checkpoints to save.
        save_last: If True, ``last.ckpt`` is rewritten at every validation, whether or
            not the monitored metric improved.
        **kwargs: Additional keyword arguments passed to the callback.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        RollingLastModelCheckpoint callback

    See Also:
        ml_utils.callbacks.RollingLastModelCheckpoint
    """
    return build_class_command(
        "trainer.callbacks",
        RollingLastModelCheckpoint,
        True,
        dirpath=dir_path,
        monitor=monitor,
        mode=mode,
        filename=filename,
        save_top_k=save_top_k,
        save_last=save_last,
        **kwargs,
    )


# Convenience partial functions for common checkpoint configurations
add_best_checkpoint_command = partial(
    add_checkpoint_command, save_top_k=1, filename="best"
)


def add_early_stopping_command(
    monitor: str,
    patience: int,
    mode: str = "min",
    **kwargs,
) -> str:
    """Builds a command string adding an EarlyStopping callback to a Snakemake workflow.

    Args:
        monitor: The metric name to monitor for early stopping.
        patience: Number of epochs with no improvement after which training stops.
        mode: The mode for monitoring ('min' or 'max').
        **kwargs: Additional keyword arguments to pass to the EarlyStopping callback.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        EarlyStopping callback.

    See Also:
        lightning.pytorch.callbacks.EarlyStopping
    """
    return build_class_command(
        "trainer.callbacks",
        EarlyStopping,
        True,
        monitor=monitor,
        patience=patience,
        mode=mode,
        **kwargs,
    )


def add_learning_rate_monitor_command(
    logging_interval: str = "step",
    **kwargs,
) -> str:
    """Builds a Snakemake command string adding a LearningRateMonitor callback.

    Args:
        logging_interval: Interval at which to log the learning rate ('step'/'epoch').
        **kwargs: Extra keyword arguments passed to the LearningRateMonitor callback.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        LearningRateMonitor callback.

    See Also:
        lightning.pytorch.callbacks.LearningRateMonitor
    """
    return build_class_command(
        "trainer.callbacks",
        LearningRateMonitor,
        True,
        logging_interval=logging_interval,
        **kwargs,
    )


def add_training_health_monitor_command(
    activation_modules: Sequence[str] = (),
    **kwargs,
) -> str:
    """Builds a Snakemake command string adding a TrainingHealthMonitor callback.

    Args:
        activation_modules: Dotted submodule names whose output magnitudes are logged.
        **kwargs: Extra keyword arguments passed to the TrainingHealthMonitor callback.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        TrainingHealthMonitor callback.

    See Also:
        ml_utils.callbacks.TrainingHealthMonitor
    """
    return build_class_command(
        "trainer.callbacks",
        TrainingHealthMonitor,
        True,
        activation_modules=list(activation_modules),
        **kwargs,
    )


def _tags_append_command(key: str, tags: list[str] | None) -> str:
    """Builds the ``--<key>.tags+='<tag>'`` override fragment for each tag.

    Args:
        key: The jsonargparse config target owning the ``tags`` field, e.g.
            "trainer.logger.init_args".
        tags: A list of tags to append, or None/empty for no override.

    Returns:
        A space-separated string of append overrides, or an empty string if
        ``tags`` is None or empty.
    """
    if not tags:
        return ""
    return " ".join(f"--{key}.tags+='{tag}'" for tag in tags)


def add_wandb_logger_command(
    project: str,
    name: str,
    save_dir: Path,
    tags: list[str] | None = None,
    **kwargs,
) -> str:
    """Generates a command string to add a WandbLogger to a Snakemake workflow.

    Args:
        project: The name of the Weights & Biases project.
        name: The name of the experiment/run.
        save_dir: The directory where logs will be saved.
        tags: A list of tags to associate with the run.
        **kwargs: Additional keyword arguments to pass to the WandbLogger.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        WandbLogger.
    """
    base_command = build_class_command(
        "trainer.logger",
        WandbLogger,
        False,
        project=project,
        name=name,
        save_dir=save_dir,
        **kwargs,
    )
    tags_command = _tags_append_command("trainer.logger.init_args", tags)
    if not tags_command:
        return base_command
    return f"{base_command} {tags_command}"


def add_csv_logger_command(save_dir: Path) -> str:
    """Generates a command string to add a CSVLogger to a Snakemake workflow.

    Args:
        save_dir: The directory where logs will be saved.

    Returns:
        A command string to be used in a Snakemake workflow for adding the
        CSVLogger.
    """
    return build_class_command(
        "trainer.logger",
        CSVLogger,
        False,
        save_dir=save_dir,
        name="csv_logs",
    )


def add_wandb_and_csv_logger_command(
    project: str,
    name: str,
    save_dir: Path,
    tags: list[str] | None = None,
    wandb_kwargs: dict[str, Any] | None = None,
    csv_kwargs: dict[str, Any] | None = None,
) -> str:
    """Generates a command string registering both a WandbLogger and CSVLogger.

    Registers both loggers as a Lightning logger list (``trainer.logger``
    accepts an ``Iterable[Logger]``), so each is constructed independently -
    its own run id/version - exactly as if used standalone. This is the
    recommended replacement for the deprecated ``add_wandb_csv_logger_command``.

    Args:
        project: The name of the Weights & Biases project.
        name: The name of the experiment/run.
        save_dir: The directory where logs will be saved.
        tags: A list of tags to associate with the WandB run.
        wandb_kwargs: Additional keyword arguments to pass to the WandbLogger.
        csv_kwargs: Additional keyword arguments to pass to the CSVLogger.

    Returns:
        A command string to be used in a Snakemake workflow for adding both
        the WandbLogger and CSVLogger.
    """
    wandb_command = build_class_command(
        "trainer.logger",
        WandbLogger,
        True,
        project=project,
        name=name,
        save_dir=save_dir,
        **(wandb_kwargs or {}),
    )
    tags_command = _tags_append_command("trainer.logger", tags)
    csv_command = build_class_command(
        "trainer.logger",
        CSVLogger,
        True,
        save_dir=save_dir,
        name="csv_logs",
        **(csv_kwargs or {}),
    )
    return " ".join(part for part in (wandb_command, tags_command, csv_command) if part)


def add_wandb_csv_logger_command(
    project: str,
    name: str,
    save_dir: Path,
    tags: list[str] | None = None,
    **kwargs,
) -> str:
    """Deprecated: use ``add_wandb_and_csv_logger_command`` instead.

    Args:
        project: The name of the Weights & Biases project.
        name: The name of the experiment/run.
        save_dir: The directory where logs will be saved.
        tags: A list of tags to associate with the WandB run.
        **kwargs: Additional keyword arguments to pass through to
            ``add_wandb_and_csv_logger_command``.

    Returns:
        A command string to be used in a Snakemake workflow for adding both
        the WandbLogger and CSVLogger.
    """
    warnings.warn(
        "add_wandb_csv_logger_command is deprecated; use "
        "add_wandb_and_csv_logger_command instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return add_wandb_and_csv_logger_command(
        project=project, name=name, save_dir=save_dir, tags=tags, **kwargs
    )
