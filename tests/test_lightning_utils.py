"""Tests for ``ml_utils.lightning_utils.WandbCSVLogger``.

Exercises the real ``WandbLogger``/``CSVLogger`` delegates in offline mode (no
network calls, everything written to a temp directory) rather than mocking
them, so the tests lock down the actual forwarding behavior.
"""

from pathlib import Path

import pytest

from ml_utils.lightning_utils import WandbCSVLogger


@pytest.fixture
def logger(tmp_path: Path) -> WandbCSVLogger:
    return WandbCSVLogger(
        save_dir=tmp_path,
        project="test-project",
        name="test-run",
        wandb_kwargs={"offline": True},
    )


def test_shared_version_links_wandb_and_csv_logs(logger: WandbCSVLogger) -> None:
    assert logger.wandb_logger.version == logger.csv_logger.version
    assert logger.version == logger.wandb_logger.version


def test_tags_are_forwarded_to_wandb_logger(tmp_path: Path) -> None:
    logger = WandbCSVLogger(
        save_dir=tmp_path,
        project="test-project",
        name="test-run",
        tags=["a", "b"],
        wandb_kwargs={"offline": True},
    )
    assert set(logger.wandb_logger.experiment.tags) == {"a", "b"}


def test_explicit_version_is_passed_through_unchanged(tmp_path: Path) -> None:
    logger = WandbCSVLogger(
        save_dir=tmp_path,
        project="test-project",
        name="test-run",
        version="fixed-version",
        wandb_kwargs={"offline": True},
    )
    assert logger.wandb_logger.version == "fixed-version"
    assert logger.csv_logger.version == "fixed-version"


def test_log_metrics_writes_csv_and_forwards_to_wandb(logger: WandbCSVLogger) -> None:
    logger.log_metrics({"loss": 1.0}, step=0)
    logger.save()

    metrics_file = Path(logger.csv_logger.log_dir) / "metrics.csv"
    assert metrics_file.exists()
    assert "loss" in metrics_file.read_text()
    assert logger.wandb_logger.experiment.summary["loss"] == 1.0


def test_log_hyperparams_does_not_raise(logger: WandbCSVLogger) -> None:
    logger.log_hyperparams({"lr": 1e-3})


def test_finalize_does_not_raise(logger: WandbCSVLogger) -> None:
    logger.log_metrics({"loss": 1.0}, step=0)
    logger.finalize("success")
