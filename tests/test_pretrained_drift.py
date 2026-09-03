"""Tests for ``ml_utils.callbacks.PretrainedDriftMonitor``.

Drives the callback's hooks directly against a stand-in module that records
what it is asked to log, so the reported drift can be checked against a
hand-applied perturbation of known size.
"""

from typing import Any

import pytest
import torch as th
from lightning import LightningModule
from torch import nn

from ml_utils.callbacks import PretrainedDriftMonitor


class _RecordingModule(LightningModule):
    """LightningModule with a two-block `backbone` that records its logged values."""

    def __init__(self, with_backbone: bool = True) -> None:
        super().__init__()
        self.logged: dict[str, float] = {}
        if with_backbone:
            self._backbone = nn.ModuleList([
                nn.Sequential(nn.Linear(4, 4)),
                nn.Sequential(nn.Linear(4, 4)),
            ])

    @property
    def backbone(self) -> nn.Module:
        """The pretrained unit the monitor snapshots."""
        return self._backbone

    def log(self, name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        """Records the logged value instead of routing it to a logger."""
        del args, kwargs
        self.logged[name] = float(value)


def _monitored(
    module: _RecordingModule, group_depth: int = 2
) -> PretrainedDriftMonitor:
    """Returns a monitor that has already snapshotted `module`'s backbone."""
    monitor = PretrainedDriftMonitor(group_depth=group_depth)
    monitor.on_fit_start(trainer=None, pl_module=module)  # type: ignore[arg-type]
    return monitor


def test_an_unchanged_backbone_reports_zero_drift() -> None:
    """A backbone that never trained must report exactly zero."""
    module = _RecordingModule()
    monitor = _monitored(module)

    monitor.on_validation_epoch_end(trainer=None, pl_module=module)  # type: ignore[arg-type]

    assert module.logged["drift/total"] == pytest.approx(0.0)


def test_doubling_every_weight_reports_unit_relative_drift() -> None:
    """||2W - W|| / ||W|| is 1 by construction."""
    module = _RecordingModule()
    monitor = _monitored(module)
    with th.no_grad():
        for parameter in module.backbone.parameters():
            parameter.mul_(2.0)

    monitor.on_validation_epoch_end(trainer=None, pl_module=module)  # type: ignore[arg-type]

    assert module.logged["drift/total"] == pytest.approx(1.0, abs=1e-6)


def test_drift_is_reported_per_name_group() -> None:
    """Only the perturbed group moves."""
    module = _RecordingModule()
    monitor = _monitored(module)
    with th.no_grad():
        for parameter in module.backbone[0].parameters():
            parameter.mul_(2.0)

    monitor.on_validation_epoch_end(trainer=None, pl_module=module)  # type: ignore[arg-type]

    assert module.logged["drift/0.0"] == pytest.approx(1.0, abs=1e-6)
    assert module.logged["drift/1.0"] == pytest.approx(0.0)
    assert 0.0 < module.logged["drift/total"] < 1.0


def test_a_module_without_a_backbone_is_rejected() -> None:
    """The monitor has nothing to snapshot, so it must fail loudly at fit start."""
    module = _RecordingModule(with_backbone=False)

    with pytest.raises(TypeError, match="backbone"):
        _monitored(module)
