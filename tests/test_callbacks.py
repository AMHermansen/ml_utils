"""Tests for ``ml_utils.callbacks.LoadPretrainedWeights``.

Exercises real ``LightningModule``/``Trainer`` objects (no mocking) so the tests
lock down the actual checkpoint-loading behavior against Lightning's own hooks.
"""

from pathlib import Path
from typing import Any

import torch as th
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from typing_extensions import override

from ml_utils.callbacks import LoadPretrainedWeights


class _TinyModel(LightningModule):
    def __init__(self, extra_layer: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.extra = nn.Linear(2, 2) if extra_layer else None

    @override
    def training_step(
        self, batch: tuple[th.Tensor, th.Tensor], batch_idx: int
    ) -> th.Tensor:
        x, y = batch
        loss = nn.functional.mse_loss(self.linear(x), y)
        self.log("train/loss", loss)
        return loss

    @override
    def configure_optimizers(self) -> th.optim.Optimizer:
        return th.optim.SGD(self.parameters(), lr=0.1)

    @override
    def train_dataloader(self) -> DataLoader[Any]:
        dataset = TensorDataset(th.randn(4, 4), th.randn(4, 2))
        return DataLoader(dataset, batch_size=4)


class _WeightCapture(Callback):
    """Clones `linear.weight` right as the first training batch starts."""

    def __init__(self) -> None:
        self.captured: th.Tensor | None = None

    @override
    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        assert isinstance(pl_module, _TinyModel)
        if self.captured is None:
            self.captured = pl_module.linear.weight.detach().clone()


def _train_one_step(
    model: LightningModule, callbacks: list[Callback] | None = None, max_epochs: int = 1
) -> Trainer:
    trainer = Trainer(
        max_epochs=max_epochs,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=callbacks,
    )
    trainer.fit(model)
    return trainer


def test_load_pretrained_weights_overrides_random_init(tmp_path: Path) -> None:
    source = _TinyModel()
    trainer = _train_one_step(source)
    ckpt_path = tmp_path / "source.ckpt"
    trainer.save_checkpoint(ckpt_path)
    expected_weight = source.linear.weight.detach().clone()

    target = _TinyModel()
    capture = _WeightCapture()
    _train_one_step(
        target, callbacks=[LoadPretrainedWeights(str(ckpt_path)), capture]
    )

    assert capture.captured is not None
    th.testing.assert_close(capture.captured.cpu(), expected_weight.cpu())


def test_load_pretrained_weights_does_not_restore_optimizer_state(
    tmp_path: Path,
) -> None:
    # Train the source model for more steps than the continued run, so a
    # global_step/epoch leaking through from the checkpoint would be detectable.
    source = _TinyModel()
    source_trainer = _train_one_step(source, max_epochs=3)
    ckpt_path = tmp_path / "source.ckpt"
    source_trainer.save_checkpoint(ckpt_path)
    assert source_trainer.global_step == 3

    target = _TinyModel()
    trainer = _train_one_step(
        target, callbacks=[LoadPretrainedWeights(str(ckpt_path))], max_epochs=1
    )

    assert trainer.global_step == 1
    assert trainer.current_epoch == 1


def test_load_pretrained_weights_strict_false_tolerates_missing_keys(
    tmp_path: Path,
) -> None:
    source = _TinyModel(extra_layer=False)
    source_trainer = _train_one_step(source)
    ckpt_path = tmp_path / "source.ckpt"
    source_trainer.save_checkpoint(ckpt_path)
    expected_weight = source.linear.weight.detach().clone()

    target = _TinyModel(extra_layer=True)
    capture = _WeightCapture()
    _train_one_step(
        target,
        callbacks=[
            LoadPretrainedWeights(str(ckpt_path), strict=False),
            capture,
        ],
    )

    assert capture.captured is not None
    th.testing.assert_close(capture.captured.cpu(), expected_weight.cpu())
