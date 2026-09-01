# This file includes code adapted from:
#   https://github.com/https://github.com/mattcleigh/jetssl-lite
# Copyright (c) 2025 Matthew Leigh
# Licensed under the MIT License (See LICENSE file for details).


import logging

from lightning.pytorch.callbacks import BaseFinetuning
from torch import nn

# override added to typing in 3.12, needs backport for 3.11 target version.
from typing_extensions import override

logger = logging.getLogger(__name__)


class CatchupToLR(BaseFinetuning):
    """Finetuning callback that has the backbone linearly catch up to the model."""

    def __init__(self, unfreeze_at_step: int = 1000, catchup_steps: int = 1000) -> None:
        """Constructs the CatchupToLR callback.

        Args:
            unfreeze_at_step: When to unfreeze the backbone.
            catchup_steps: How many steps to catch up to the model learning rate.
        """
        super().__init__()
        self.unfreeze_at_step = unfreeze_at_step
        self.catchup_steps = catchup_steps
        self.steps_done = 0
        self.backbone_lr = 0
        self.frozen = True

    @override
    def on_fit_start(self, trainer, pl_module) -> None:
        """Raises
        MisconfigurationException:
            If LightningModule has no nn.Module `backbone` attribute.
        """
        if hasattr(pl_module, "backbone") and isinstance(pl_module.backbone, nn.Module):
            return super().on_fit_start(trainer, pl_module)
        raise ValueError("The LightningModule should have a `backbone` attribute")

    @override
    def freeze_before_training(self, pl_module) -> None:
        """Prevent the backbone from training initially.

        Called before `configure_optimizers`
        """
        self.freeze(pl_module.backbone)

    @override
    def finetune_function(self, pl_module, step, optimizer) -> None:
        """Used to update the learning rate of the backbone."""
        # Still in the frozen stage
        if step < self.unfreeze_at_step or self.unfreeze_at_step < 0:
            return

        # Time to thaw, initial learning rate is negligable
        if self.frozen:
            logger.info(
                "Unfreezing the backbone and starting catchup to model learning rate"
            )
            self.unfreeze_and_add_param_group(
                pl_module.backbone,
                optimizer,
                1e-8,  # Start with no learning rate
            )
            self.frozen = False

            # Add the group keys that are missing else many schedulers will fail
            original = optimizer.param_groups[0]
            for key in original:
                if key not in optimizer.param_groups[-1]:
                    optimizer.param_groups[-1][key] = original[key]

        # Linearly ramp up
        elif self.steps_done < self.catchup_steps:
            model_lr = optimizer.param_groups[0]["lr"]
            delta = model_lr - self.backbone_lr
            steps_left = self.catchup_steps - self.steps_done
            increment = delta / steps_left
            self.backbone_lr = min(model_lr, self.backbone_lr + increment)
            optimizer.param_groups[-1]["lr"] = self.backbone_lr
            self.steps_done += 1

        # Fully caught up, ensure learning rates are always synced
        else:
            optimizer.param_groups[-1]["lr"] = optimizer.param_groups[0]["lr"]

    @override
    def on_train_batch_end(
        self, trainer, pl_module, _outputs, _batch, _batch_idx
    ) -> None:
        """Update the learning rate of the group after each batch pass.

        Serves the same purpose as the parent's `on_train_epoch_start` hook, but
        keyed on the global step rather than the epoch.
        """
        for opt_idx, optimizer in enumerate(trainer.optimizers):
            num_param_groups = len(optimizer.param_groups)
            self.finetune_function(pl_module, trainer.global_step, optimizer)
            current_param_groups = optimizer.param_groups
            self._store(pl_module, opt_idx, num_param_groups, current_param_groups)

    @override
    def on_train_epoch_start(self, trainer, pl_module) -> None:
        """Called when the epoch begins.

        Overloaded from parent to prevent anything happening
        """
