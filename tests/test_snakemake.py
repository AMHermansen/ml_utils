"""Tests for the Snakemake command builders in ``ml_utils.snakemake``.

The generated command strings are validated by parsing them back with the same
``LightningArgumentParser`` that ``LightningCLI`` uses internally, so the tests lock
down the real contract: that each string instantiates the intended class with the
intended constructor arguments.
"""

import shlex
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.cli import LightningArgumentParser
from lightning.pytorch.loggers import WandbLogger

from ml_utils.snakemake import (
    SnakemakeConfirmFinish,
    add_best_checkpoint_command,
    add_checkpoint_command,
    add_csv_logger_command,
    add_early_stopping_command,
    add_learning_rate_monitor_command,
    add_snakemake_confirm_callback_command,
    add_training_health_monitor_command,
    add_wandb_and_csv_logger_command,
    add_wandb_csv_logger_command,
    add_wandb_logger_command,
    build_class_command,
)


def _parse(command: str):
    """Parses a LightningCLI override string into a Trainer config namespace."""
    parser = LightningArgumentParser()
    parser.add_lightning_class_args(Trainer, "trainer")
    return parser.parse_args(shlex.split(command))


def _first_callback(command: str):
    """Parses the command and returns the single appended callback namespace."""
    callbacks = _parse(command).trainer.callbacks
    assert len(callbacks) == 1
    return callbacks[0]


def test_checkpoint_command_round_trips() -> None:
    callback = _first_callback(
        add_checkpoint_command(
            dir_path=Path("ckpt_dir"), monitor="val/loss", mode="max", save_top_k=2
        )
    )
    assert callback.class_path.endswith("ModelCheckpoint")
    assert callback.init_args.monitor == "val/loss"
    assert callback.init_args.mode == "max"
    assert callback.init_args.save_top_k == 2
    assert callback.init_args.dirpath == "ckpt_dir"


def test_best_checkpoint_command_uses_partial_defaults() -> None:
    callback = _first_callback(
        add_best_checkpoint_command(dir_path=Path("ckpt_dir"), monitor="val_loss")
    )
    assert callback.class_path.endswith("ModelCheckpoint")
    assert callback.init_args.save_top_k == 1
    assert callback.init_args.filename == "best"


def test_early_stopping_command_round_trips() -> None:
    callback = _first_callback(
        add_early_stopping_command(monitor="val_loss", patience=5, mode="max")
    )
    assert callback.class_path.endswith("EarlyStopping")
    assert callback.init_args.monitor == "val_loss"
    assert callback.init_args.patience == 5
    assert callback.init_args.mode == "max"


def test_learning_rate_monitor_command_round_trips() -> None:
    callback = _first_callback(
        add_learning_rate_monitor_command(logging_interval="epoch")
    )
    assert callback.class_path.endswith("LearningRateMonitor")
    assert callback.init_args.logging_interval == "epoch"


def test_snakemake_confirm_callback_command_round_trips() -> None:
    callback = _first_callback(
        add_snakemake_confirm_callback_command("confirm.txt")
    )
    assert callback.class_path == (
        f"{SnakemakeConfirmFinish.__module__}.{SnakemakeConfirmFinish.__name__}"
    )
    assert callback.init_args.output_file == "confirm.txt"


def test_wandb_logger_command_round_trips() -> None:
    logger = _parse(
        add_wandb_logger_command(project="proj", name="run1", save_dir=Path("log_dir"))
    ).trainer.logger
    assert logger.class_path.endswith("WandbLogger")
    assert logger.init_args.project == "proj"
    assert logger.init_args.name == "run1"
    assert logger.init_args.save_dir == "log_dir"


def test_wandb_logger_command_appends_tags() -> None:
    command = add_wandb_logger_command(
        project="proj", name="run1", save_dir=Path("log_dir"), tags=["a", "b"]
    )
    assert command.endswith(
        "--trainer.logger.init_args.tags+='a' --trainer.logger.init_args.tags+='b'"
    )


def test_csv_logger_command_round_trips() -> None:
    logger = _parse(add_csv_logger_command(save_dir=Path("log_dir"))).trainer.logger
    assert logger.class_path.endswith("CSVLogger")
    assert logger.init_args.save_dir == "log_dir"
    assert logger.init_args.name == "csv_logs"


def test_wandb_and_csv_logger_command_round_trips() -> None:
    loggers = _parse(
        add_wandb_and_csv_logger_command(
            project="proj", name="run1", save_dir=Path("log_dir")
        )
    ).trainer.logger
    assert len(loggers) == 2
    wandb_logger, csv_logger = loggers
    assert wandb_logger.class_path.endswith("WandbLogger")
    assert wandb_logger.init_args.project == "proj"
    assert wandb_logger.init_args.name == "run1"
    assert wandb_logger.init_args.save_dir == "log_dir"
    assert csv_logger.class_path.endswith("CSVLogger")
    assert csv_logger.init_args.save_dir == "log_dir"
    assert csv_logger.init_args.name == "csv_logs"


def test_wandb_and_csv_logger_command_appends_tags() -> None:
    command = add_wandb_and_csv_logger_command(
        project="proj", name="run1", save_dir=Path("log_dir"), tags=["a", "b"]
    )
    assert "--trainer.logger.tags+='a' --trainer.logger.tags+='b'" in command


def test_wandb_csv_logger_command_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="add_wandb_and_csv_logger_command"):
        command = add_wandb_csv_logger_command(
            project="proj", name="run1", save_dir=Path("log_dir")
        )
    loggers = _parse(command).trainer.logger
    assert len(loggers) == 2
    assert loggers[0].class_path.endswith("WandbLogger")
    assert loggers[1].class_path.endswith("CSVLogger")


def test_build_class_command_append_form() -> None:
    command = build_class_command(
        "trainer.callbacks", EarlyStopping, True, monitor="val_loss"
    )
    assert command == (
        f"--trainer.callbacks+={EarlyStopping.__module__}.{EarlyStopping.__name__} "
        '--trainer.callbacks.monitor="val_loss"'
    )


def test_build_class_command_single_assign_form() -> None:
    command = build_class_command(
        "trainer.logger", WandbLogger, False, project="proj"
    )
    assert command == (
        f"--trainer.logger.class_path={WandbLogger.__module__}.{WandbLogger.__name__} "
        '--trainer.logger.init_args.project="proj"'
    )


def test_build_class_command_rejects_unknown_kwarg() -> None:
    with pytest.raises(TypeError, match="does not accept constructor argument"):
        build_class_command("trainer.callbacks", EarlyStopping, True, nonsense=1)


def test_build_class_command_accepts_var_keyword_class() -> None:
    # WandbLogger.__init__ accepts **kwargs, so arbitrary keys must pass validation.
    command = build_class_command("trainer.logger", WandbLogger, False, arbitrary="x")
    assert '--trainer.logger.init_args.arbitrary="x"' in command


# Realistic metric-name characters; jsonargparse reserves a few literals as null/bool.
_METRIC_NAME = st.from_regex(r"[a-zA-Z][a-zA-Z0-9_/-]*", fullmatch=True).filter(
    lambda name: name.lower() not in {"null", "true", "false"}
)


@given(monitor=_METRIC_NAME, patience=st.integers(min_value=0, max_value=1000))
def test_early_stopping_command_formats_arbitrary_params(
    monitor: str, patience: int
) -> None:
    callback = _first_callback(
        add_early_stopping_command(monitor=monitor, patience=patience)
    )
    assert callback.init_args.monitor == monitor
    assert callback.init_args.patience == patience


def test_training_health_monitor_command_round_trips() -> None:
    callback = _first_callback(
        add_training_health_monitor_command(
            activation_modules=["encoder", "head"], group_depth=3
        )
    )
    assert callback.class_path.endswith("TrainingHealthMonitor")
    assert list(callback.init_args.activation_modules) == ["encoder", "head"]
    assert callback.init_args.group_depth == 3
