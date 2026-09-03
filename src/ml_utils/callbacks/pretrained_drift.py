"""Relative-drift logging for a warm-started backbone."""

from collections.abc import Iterator

import torch as th
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback
from torch import nn

# override added to typing in 3.12, needs backport for 3.11 target version.
from typing_extensions import override

__all__ = ["PretrainedDriftMonitor"]


class PretrainedDriftMonitor(Callback):
    """Logs how far a `LightningModule`'s `backbone` has moved from its initial weights.

    Snapshots `pl_module.backbone`'s parameters at the start of the fit and
    logs the relative Frobenius drift `||W - W0|| / ||W0||` at the end of every
    validation run, once per parameter-name group and once over the whole
    backbone.
    """

    def __init__(self, group_depth: int = 2, prefix: str = "drift") -> None:
        """Constructs the PretrainedDriftMonitor callback.

        Args:
            group_depth: Number of leading dot-separated segments of a parameter
                name to group by. Raise it to resolve individual transformer
                blocks, whose names end in `blocks.<index>`.
            prefix: Logged-metric namespace, as `{prefix}/{group}`.
        """
        super().__init__()
        self._group_depth = group_depth
        self._prefix = prefix
        self._reference: dict[str, th.Tensor] = {}

    @override
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Snapshot the backbone's parameters to measure later drift against.

        Raises:
            TypeError: If `pl_module` has no `nn.Module` `backbone` attribute.
        """
        backbone = getattr(pl_module, "backbone", None)
        if not isinstance(backbone, nn.Module):
            raise TypeError("The LightningModule should have a `backbone` attribute")
        self._reference = {
            name: parameter.detach().clone().float()
            for name, parameter in backbone.named_parameters()
        }

    @override
    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Log the per-group and total relative drift of the backbone."""
        if not self._reference:
            return
        for group, drift in self._compute_drifts(pl_module).items():
            pl_module.log(
                f"{self._prefix}/{group}", drift, on_step=False, on_epoch=True
            )

    def _compute_drifts(self, pl_module: LightningModule) -> dict[str, float]:
        """Relative Frobenius drift per name group, plus a `total` entry."""
        squared_deltas: dict[str, float] = {}
        squared_references: dict[str, float] = {}
        for group, delta, reference in self._iter_squared_norms(pl_module):
            squared_deltas[group] = squared_deltas.get(group, 0.0) + delta
            squared_references[group] = squared_references.get(group, 0.0) + reference
        squared_deltas["total"] = sum(squared_deltas.values())
        squared_references["total"] = sum(squared_references.values())
        return {
            group: (squared_deltas[group] / squared_references[group]) ** 0.5
            if squared_references[group] > 0.0
            else 0.0
            for group in squared_deltas
        }

    def _iter_squared_norms(
        self, pl_module: LightningModule
    ) -> Iterator[tuple[str, float, float]]:
        """Yields (group, squared delta norm, squared reference norm) per parameter."""
        backbone = pl_module.backbone
        assert isinstance(backbone, nn.Module)
        for name, parameter in backbone.named_parameters():
            reference = self._reference.get(name)
            if reference is None:
                continue
            current = parameter.detach().float().to(reference.device)
            group = ".".join(name.split(".")[: self._group_depth])
            yield (
                group,
                float((current - reference).pow(2).sum()),
                float(reference.pow(2).sum()),
            )
