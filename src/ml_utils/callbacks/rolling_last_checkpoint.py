"""ModelCheckpoint variant whose ``last.ckpt`` is written at every validation."""

from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import ModelCheckpoint
from typing_extensions import override

if TYPE_CHECKING:
    import lightning.pytorch as pl


class RollingLastModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that refreshes ``last.ckpt`` after every validation or epoch end.

    With ``save_last=True``, stock ``ModelCheckpoint`` may write ``last.ckpt`` only
    at steps where a top-k checkpoint was also written (Lightning 2.6.x with a
    monitored metric). This subclass writes ``last.ckpt`` at every point where the
    parent would have evaluated a save, independent of whether the monitored metric
    improved. Constructor arguments are identical to ``ModelCheckpoint``;
    ``save_last="link"`` is not supported.

    Compatibility surface: relies on the private ``ModelCheckpoint`` members
    ``_save_last_checkpoint``, ``_monitor_candidates``,
    ``_should_skip_saving_checkpoint`` and ``_should_save_on_train_epoch_end``.
    """

    @property
    @override
    def state_key(self) -> str:
        """Identical to the ``ModelCheckpoint`` key so existing checkpoints restore."""
        parent_key = super().state_key
        return "ModelCheckpoint" + parent_key.removeprefix(type(self).__qualname__)

    @override
    def setup(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str
    ) -> None:
        """Rejects ``save_last="link"`` and runs the parent setup.

        Args:
            trainer: The Trainer instance.
            pl_module: The LightningModule instance.
            stage: The stage of the run ('fit', 'validate', 'test', or 'predict').

        Raises:
            ValueError: If ``save_last`` is ``"link"``.
        """
        if self.save_last == "link":
            raise ValueError(
                "RollingLastModelCheckpoint does not support save_last='link'; "
                "use save_last=True."
            )
        super().setup(trainer, pl_module, stage)

    @override
    def on_validation_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        """Runs the parent hook, then writes ``last.ckpt`` if it was not written.

        Args:
            trainer: The Trainer instance.
            pl_module: The LightningModule instance.
        """
        super().on_validation_end(trainer, pl_module)
        if not self._should_save_on_train_epoch_end(trainer):
            self._ensure_last_saved(trainer)

    @override
    def on_train_epoch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        """Runs the parent hook, then writes ``last.ckpt`` if it was not written.

        Args:
            trainer: The Trainer instance.
            pl_module: The LightningModule instance.
        """
        super().on_train_epoch_end(trainer, pl_module)
        if self._should_save_on_train_epoch_end(trainer):
            self._ensure_last_saved(trainer)

    def _ensure_last_saved(self, trainer: "pl.Trainer") -> None:
        """Writes ``last.ckpt`` unless a checkpoint was already saved at this step."""
        if not self.save_last or self._should_skip_saving_checkpoint(trainer):
            return
        self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
