import torch as th
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities import rank_zero_info

# override added to typing in 3.12, needs backport for 3.11 target version.
from typing_extensions import override


class LoadPretrainedWeights(Callback):
    """Loads only the model ``state_dict`` from a checkpoint before a fresh fit.

    Unlike ``Trainer.fit(ckpt_path=...)``, this ignores any optimizer, LR
    scheduler, epoch, and global_step state stored in the checkpoint. Use it to
    warm-start training from pretrained weights while building a brand-new
    optimizer and LR schedule from the current config - for example when the
    checkpoint's optimizer/scheduler state is near the end of its original
    schedule and resuming it verbatim would leave little useful learning rate.
    """

    def __init__(self, checkpoint_path: str, strict: bool = True) -> None:
        """Constructs the LoadPretrainedWeights callback.

        Args:
            checkpoint_path: Path to a Lightning checkpoint file containing a
                ``state_dict`` key.
            strict: Whether the loaded state dict's keys must exactly match the
                model's, forwarded to ``LightningModule.load_state_dict``.
        """
        super().__init__()
        self._checkpoint_path = checkpoint_path
        self._strict = strict

    @override
    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Load the checkpoint's ``state_dict`` into ``pl_module`` before fitting.

        Runs before ``configure_optimizers`` so the freshly loaded weights are
        what the optimizer ends up wrapping. No-op outside the ``fit`` stage.
        """
        if stage != "fit":
            return
        rank_zero_info(f"LoadPretrainedWeights: loading {self._checkpoint_path}")
        checkpoint = th.load(
            self._checkpoint_path, map_location="cpu", weights_only=True
        )
        pl_module.load_state_dict(checkpoint["state_dict"], strict=self._strict)
