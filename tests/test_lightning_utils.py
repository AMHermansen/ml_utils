"""Tests for checkpoint safe-global registration in `ml_utils.lightning_utils`."""

from pathlib import Path

import pytest
import torch as th

from ml_utils.lightning_utils import (
    LightningConfig,
    allow_lightning_config_in_checkpoints,
)
from ml_utils.torch_utils.optim import AdamWS, Muon


@pytest.mark.parametrize("optimizer_class", [AdamWS, th.optim.AdamW])
def test_lightning_config_checkpoint_loads_with_weights_only(
    tmp_path: Path, optimizer_class: type[th.optim.Optimizer]
) -> None:
    config = LightningConfig(
        optimizer_class=optimizer_class,
        optimizer_kwargs={"lr": 1e-3},
        scheduler_class=th.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_kwargs={"T_max": 10},
    )
    path = tmp_path / "best.ckpt"
    th.save({"hyper_parameters": {"lightning_config": config}}, path)
    allow_lightning_config_in_checkpoints()
    loaded = th.load(path, weights_only=True, map_location="cpu")
    assert loaded["hyper_parameters"]["lightning_config"] == config


def test_registered_classes_include_ml_utils_optimizers() -> None:
    allow_lightning_config_in_checkpoints()
    safe_globals = th.serialization.get_safe_globals()
    assert LightningConfig in safe_globals
    assert AdamWS in safe_globals
    assert Muon in safe_globals
    assert th.optim.lr_scheduler.CosineAnnealingLR in safe_globals
