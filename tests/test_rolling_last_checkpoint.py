"""Tests for ``ml_utils.callbacks.RollingLastModelCheckpoint``."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch as th
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from typing_extensions import override

from ml_utils.callbacks import RollingLastModelCheckpoint
from ml_utils.snakemake import add_best_checkpoint_command

MONITOR = "val/score"
MetricFunction = Callable[[int], float]


def _improving(step: int) -> float:
    return float(step)


def _plateau_after_step_two(step: int) -> float:
    return 1.0 if step <= 2 else 0.5


class _TinyModel(LightningModule):
    """Logs a validation metric that is a function of the global step."""

    def __init__(self, metric_function: MetricFunction) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self._metric_function = metric_function

    @override
    def training_step(
        self, batch: tuple[th.Tensor, th.Tensor], batch_idx: int
    ) -> th.Tensor:
        features, target = batch
        return nn.functional.mse_loss(self.linear(features), target)

    @override
    def validation_step(
        self, batch: tuple[th.Tensor, th.Tensor], batch_idx: int
    ) -> None:
        self.log(MONITOR, self._metric_function(self.global_step))

    @override
    def configure_optimizers(self) -> th.optim.Optimizer:
        return th.optim.SGD(self.parameters(), lr=0.01)

    @override
    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(TensorDataset(th.randn(8, 4), th.randn(8, 2)), batch_size=1)

    @override
    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(TensorDataset(th.randn(2, 4), th.randn(2, 2)), batch_size=1)


class _LastStepProbe(Callback):
    """Records the distinct global_step values stored in last.ckpt over a fit.

    Lightning runs ModelCheckpoint hooks after all other callbacks, so the file is
    sampled at the next batch start and at fit end, after the checkpoint has written.
    """

    def __init__(self, last_path: Path) -> None:
        self._last_path = last_path
        self.steps: list[int] = []

    @override
    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self._sample()

    @override
    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._sample()

    def _sample(self) -> None:
        """Appends the stored step if it differs from the previous sample."""
        stored = _stored_step(self._last_path)
        if stored is not None and (not self.steps or self.steps[-1] != stored):
            self.steps.append(stored)


def _stored_step(path: Path) -> int | None:
    if not path.exists():
        return None
    return int(th.load(path, weights_only=False)["global_step"])


def _make_checkpoint(directory: Path, **overrides: Any) -> RollingLastModelCheckpoint:
    arguments: dict[str, Any] = {
        "dirpath": directory,
        "monitor": MONITOR,
        "mode": "max",
        "filename": "best",
        "save_top_k": 1,
        "save_last": True,
    }
    arguments.update(overrides)
    return RollingLastModelCheckpoint(**arguments)


def _make_trainer(
    callbacks: list[Callback], max_steps: int, val_check_interval: float = 2
) -> Trainer:
    return Trainer(
        accelerator="cpu",
        max_steps=max_steps,
        val_check_interval=val_check_interval,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


def test_last_is_refreshed_when_metric_plateaus(tmp_path: Path) -> None:
    probe = _LastStepProbe(tmp_path / "last.ckpt")
    checkpoint = _make_checkpoint(tmp_path)
    trainer = _make_trainer([checkpoint, probe], max_steps=8)
    trainer.fit(_TinyModel(_plateau_after_step_two))
    assert probe.steps == [2, 4, 6, 8]
    assert _stored_step(tmp_path / "best.ckpt") == 2


def test_last_and_best_both_update_when_metric_improves(tmp_path: Path) -> None:
    probe = _LastStepProbe(tmp_path / "last.ckpt")
    checkpoint = _make_checkpoint(tmp_path)
    trainer = _make_trainer([checkpoint, probe], max_steps=6)
    trainer.fit(_TinyModel(_improving))
    assert probe.steps == [2, 4, 6]
    assert _stored_step(tmp_path / "best.ckpt") == 6
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "best.ckpt",
        "last.ckpt",
    ]


def test_last_is_refreshed_at_epoch_end(tmp_path: Path) -> None:
    checkpoint = _make_checkpoint(tmp_path)
    trainer = _make_trainer([checkpoint], max_steps=16, val_check_interval=1.0)
    trainer.fit(_TinyModel(_plateau_after_step_two))
    assert _stored_step(tmp_path / "last.ckpt") == 16
    assert _stored_step(tmp_path / "best.ckpt") == 8


def test_save_last_false_writes_no_last(tmp_path: Path) -> None:
    checkpoint = _make_checkpoint(tmp_path, save_last=False)
    trainer = _make_trainer([checkpoint], max_steps=4)
    trainer.fit(_TinyModel(_plateau_after_step_two))
    assert not (tmp_path / "last.ckpt").exists()


def test_save_last_link_is_rejected(tmp_path: Path) -> None:
    checkpoint = _make_checkpoint(tmp_path, save_last="link")
    trainer = _make_trainer([checkpoint], max_steps=4)
    with pytest.raises(ValueError, match="save_last='link'"):
        trainer.fit(_TinyModel(_plateau_after_step_two))


def test_resume_from_last_continues_from_stored_step(tmp_path: Path) -> None:
    first_trainer = _make_trainer([_make_checkpoint(tmp_path)], max_steps=8)
    first_trainer.fit(_TinyModel(_plateau_after_step_two))
    resumed_trainer = _make_trainer([_make_checkpoint(tmp_path)], max_steps=12)
    resumed_trainer.fit(
        _TinyModel(_plateau_after_step_two), ckpt_path=tmp_path / "last.ckpt"
    )
    assert _stored_step(tmp_path / "last.ckpt") == 12
    assert _stored_step(tmp_path / "best.ckpt") == 2


def test_state_key_matches_model_checkpoint(tmp_path: Path) -> None:
    arguments: dict[str, Any] = {"dirpath": tmp_path, "monitor": MONITOR, "mode": "max"}
    assert (
        RollingLastModelCheckpoint(**arguments).state_key
        == ModelCheckpoint(**arguments).state_key
    )


def test_resume_from_plain_model_checkpoint_restores_best_score(
    tmp_path: Path,
) -> None:
    plain = ModelCheckpoint(
        dirpath=tmp_path,
        monitor=MONITOR,
        mode="max",
        filename="best",
        save_top_k=1,
        save_last=True,
    )
    _make_trainer([plain], max_steps=6).fit(_TinyModel(_improving))
    rolling = _make_checkpoint(tmp_path)
    _make_trainer([rolling], max_steps=10).fit(
        _TinyModel(_plateau_after_step_two), ckpt_path=tmp_path / "last.ckpt"
    )
    assert rolling.best_model_score == pytest.approx(6.0)
    assert _stored_step(tmp_path / "best.ckpt") == 6


def test_snakemake_command_targets_rolling_class(tmp_path: Path) -> None:
    command = add_best_checkpoint_command(dir_path=tmp_path, monitor=MONITOR)
    assert "RollingLastModelCheckpoint" in command


def test_private_members_used_by_callback_exist() -> None:
    for name in (
        "_save_last_checkpoint",
        "_monitor_candidates",
        "_should_skip_saving_checkpoint",
        "_should_save_on_train_epoch_end",
    ):
        assert callable(getattr(ModelCheckpoint, name))
