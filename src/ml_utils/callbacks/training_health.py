"""Gradient, parameter and activation scale logging for training diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch as th
from lightning.pytorch.callbacks import Callback
from torch import Tensor, nn

# override added to typing in 3.12, needs backport for 3.11 target version.
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from lightning import LightningModule, Trainer
    from torch.utils.hooks import RemovableHandle

__all__ = ["TrainingHealthMonitor"]


class TrainingHealthMonitor(Callback):
    """Logs gradient, parameter and activation magnitudes on logging steps.

    Observational only: it reads gradients, parameters and module outputs and never
    modifies them. Logged per logging step, under `{prefix}/`:

    - `grad_norm`: pre-clipping global gradient norm.
    - `param_norm/{group}` and `param_norm/total`: parameter L2 norm per name group.
    - `param_abs_max`: largest absolute parameter value.
    - `act_max/{module}/{index}`: largest absolute value of each tensor output of the
      modules named in `activation_modules`.
    """

    def __init__(
        self,
        activation_modules: Sequence[str] = (),
        group_depth: int = 2,
        prefix: str = "health",
    ) -> None:
        """Constructs the TrainingHealthMonitor callback.

        Args:
            activation_modules: Dotted submodule names of the LightningModule whose
                forward outputs are tracked.
            group_depth: Number of leading dot-separated segments of a parameter name
                to group parameter norms by.
            prefix: Logged-metric namespace.
        """
        super().__init__()
        self._activation_modules = tuple(activation_modules)
        self._group_depth = group_depth
        self._prefix = prefix
        self._recording = False
        self._activation_max: dict[str, Tensor] = {}
        self._handles: list[RemovableHandle] = []

    @override
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Register forward hooks on the tracked modules."""
        for name in self._activation_modules:
            module = pl_module.get_submodule(name)
            self._handles.append(
                module.register_forward_hook(self._make_activation_hook(name))
            )

    @override
    def teardown(
        self, trainer: Trainer, pl_module: LightningModule, stage: str
    ) -> None:
        """Remove the forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @override
    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Record activations only on steps whose logged values reach the logger."""
        # Lightning forwards only the metrics logged on steps where
        # `(optimizer steps taken + 1) % log_every_n_steps == 0` to the logger.
        log_every_n_steps: int = (
            trainer.log_every_n_steps  # pyright: ignore[reportAttributeAccessIssue]
        )
        self._recording = (
            log_every_n_steps > 0 and (trainer.global_step + 1) % log_every_n_steps == 0
        )
        self._activation_max.clear()

    @override
    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: LightningModule, optimizer: object
    ) -> None:
        """Log gradient, parameter and activation magnitudes before clipping."""
        if not self._recording:
            return
        self._log(pl_module, "grad_norm", self._global_grad_norm(pl_module))
        for group, norm in self._parameter_norms(pl_module).items():
            self._log(pl_module, f"param_norm/{group}", norm)
        self._log(pl_module, "param_abs_max", self._parameter_abs_max(pl_module))
        for name, value in self._activation_max.items():
            self._log(pl_module, f"act_max/{name}", value)
        self._recording = False

    def _log(self, pl_module: LightningModule, name: str, value: Tensor) -> None:
        """Logs one scalar under the monitor's prefix at the current step."""
        pl_module.log(
            f"{self._prefix}/{name}", value, on_step=True, on_epoch=False, logger=True
        )

    def _make_activation_hook(
        self, name: str
    ) -> Callable[[nn.Module, object, object], None]:
        """Builds a forward hook storing the max absolute output value."""

        def hook(module: nn.Module, inputs: object, output: object) -> None:
            if not self._recording:
                return
            outputs = output if isinstance(output, tuple) else (output,)
            for index, tensor in enumerate(outputs):
                if isinstance(tensor, Tensor) and tensor.is_floating_point():
                    self._activation_max[f"{name}/{index}"] = (
                        tensor.detach().abs().amax().float()
                    )

        return hook

    @staticmethod
    def _global_grad_norm(pl_module: LightningModule) -> Tensor:
        """L2 norm over all parameter gradients, accumulated in float32."""
        norms = [
            th.linalg.vector_norm(parameter.grad.detach().float())
            for parameter in pl_module.parameters()
            if parameter.grad is not None
        ]
        return th.linalg.vector_norm(th.stack(norms))

    def _parameter_norms(self, pl_module: LightningModule) -> dict[str, Tensor]:
        """Parameter L2 norm per name group, plus a `total` entry."""
        squared: dict[str, Tensor] = {}
        for name, parameter in pl_module.named_parameters():
            group = ".".join(name.split(".")[: self._group_depth])
            value = parameter.detach().float().pow(2).sum()
            squared[group] = squared[group] + value if group in squared else value
        norms = {group: value.sqrt() for group, value in squared.items()}
        norms["total"] = th.stack(list(squared.values())).sum().sqrt()
        return norms

    @staticmethod
    def _parameter_abs_max(pl_module: LightningModule) -> Tensor:
        """Largest absolute parameter value."""
        return th.stack(
            [
                parameter.detach().abs().amax().float()
                for parameter in pl_module.parameters()
            ]
        ).amax()
