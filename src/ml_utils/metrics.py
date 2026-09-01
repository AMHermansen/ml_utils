import jaxtyping as jt
import torch as th
from torchmetrics import Metric
from typing_extensions import override


class RejectionAtFixedEfficiency(Metric):
    def __init__(
        self,
        signal_indices: list[int] | int,
        background_indices: list[int] | int,
        target_efficiency: float = 0.9,
        from_logits: bool = True,
        dist_sync_on_step: bool = False,
    ):
        """Initializes the metric state.

        Args:
            signal_indices: Class index (or indices) treated as signal.
            background_indices: Class index (or indices) treated as
                background.
            target_efficiency: Signal efficiency at which to evaluate
                background rejection.
            from_logits: Whether `preds` passed to `update` are raw logits
                (softmax is applied internally) rather than probabilities.
            dist_sync_on_step: Forwarded to `torchmetrics.Metric`.
        """
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.signal_indices = (
            signal_indices if isinstance(signal_indices, list) else [signal_indices]
        )
        self.background_indices = (
            background_indices
            if isinstance(background_indices, list)
            else [background_indices]
        )
        self.target_efficiency = target_efficiency
        self.from_logits = from_logits

        self.add_state("predictions", default=[], dist_reduce_fx=None)
        self.add_state("targets", default=[], dist_reduce_fx=None)

    @override
    def update(
        self,
        preds: jt.Float[th.Tensor, " batch_size num_classes"],
        targets: jt.Int[th.Tensor, " batch_size"],
    ) -> None:
        if self.from_logits:
            preds = th.softmax(preds, dim=-1)
        self.predictions.append(preds)
        self.targets.append(targets)

    @override
    def compute(self) -> th.Tensor:
        """Computes background rejection at the fixed signal efficiency.

        Returns:
            A scalar tensor holding the rejection ``1 / background_efficiency``.
            ``nan`` if there is no signal or no background in the accumulated
            data, and ``inf`` if the background efficiency at the chosen
            threshold is exactly zero. A tensor rather than a float because
            Lightning rejects a non-tensor from a logged metric's `compute`.
        """
        preds = th.cat(self.predictions, dim=0)
        targets = th.cat(self.targets, dim=0)

        signal_mask = th.isin(
            targets, th.tensor(self.signal_indices, device=targets.device)
        )
        background_mask = th.isin(
            targets, th.tensor(self.background_indices, device=targets.device)
        )

        if signal_mask.sum() == 0 or background_mask.sum() == 0:
            return self._scalar(float("nan"), preds)

        sorted_scores, _ = th.sort(preds[signal_mask], dim=0, descending=True)
        threshold_index = int(self.target_efficiency * signal_mask.sum())
        threshold_index = min(threshold_index, signal_mask.sum() - 1)
        threshold = sorted_scores[threshold_index]

        background_efficiency = (
            (preds[background_mask] >= threshold).float().mean().item()
        )
        if background_efficiency == 0:
            return self._scalar(float("inf"), preds)
        return self._scalar(1.0 / background_efficiency, preds)

    def _scalar(self, value: float, reference: th.Tensor) -> th.Tensor:
        """Wraps a Python float as a scalar tensor on the reference's device."""
        return th.tensor(value, dtype=th.float32, device=reference.device)


class SicAtFixedFPR(Metric):
    """Significance improvement characteristic at a fixed false-positive rate.

    SIC = TPR * sqrt(1 / FPR), evaluated at the operating point whose false
    positive rate is nearest a fixed ``target_fpr``. This measures how much a
    classifier improves the significance of a rare-signal search over doing
    nothing, at a given background-rejection operating point.
    """

    def __init__(
        self,
        signal_indices: list[int] | int,
        background_indices: list[int] | int,
        target_fpr: float = 0.01,
        from_logits: bool = True,
        dist_sync_on_step: bool = False,
    ):
        """Initializes the metric state.

        Args:
            signal_indices: Class index (or indices) treated as signal.
            background_indices: Class index (or indices) treated as
                background.
            target_fpr: False-positive rate at which to evaluate SIC.
            from_logits: Whether ``preds`` passed to `update` are raw logits
                (softmax is applied internally) rather than probabilities.
            dist_sync_on_step: Forwarded to `torchmetrics.Metric`.
        """
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.signal_indices = (
            signal_indices if isinstance(signal_indices, list) else [signal_indices]
        )
        self.background_indices = (
            background_indices
            if isinstance(background_indices, list)
            else [background_indices]
        )
        self.target_fpr = target_fpr
        self.from_logits = from_logits

        self.add_state("predictions", default=[], dist_reduce_fx=None)
        self.add_state("targets", default=[], dist_reduce_fx=None)

    @override
    def update(
        self,
        preds: jt.Float[th.Tensor, " batch_size num_classes"],
        targets: jt.Int[th.Tensor, " batch_size"],
    ) -> None:
        """Accumulates a batch of predictions and targets.

        Args:
            preds: Class logits or probabilities, shape
                ``(batch_size, num_classes)``.
            targets: Integer class labels, shape ``(batch_size,)``.
        """
        if self.from_logits:
            preds = th.softmax(preds, dim=-1)
        signal_score = preds[:, self.signal_indices].sum(dim=-1)
        self.predictions.append(signal_score)
        self.targets.append(targets)

    @override
    def compute(self) -> th.Tensor:
        """Computes SIC at the operating point nearest ``target_fpr``.

        Returns:
            A scalar tensor holding the SIC value. ``nan`` if there is no
            signal or no background in the accumulated data, and ``inf`` if
            the false-positive rate at the chosen threshold is exactly zero.
            A tensor rather than a float because Lightning rejects a
            non-tensor from a logged metric's `compute`.
        """
        preds = th.cat(self.predictions, dim=0)
        targets = th.cat(self.targets, dim=0)

        signal_mask = th.isin(
            targets, th.tensor(self.signal_indices, device=targets.device)
        )
        background_mask = th.isin(
            targets, th.tensor(self.background_indices, device=targets.device)
        )

        if signal_mask.sum() == 0 or background_mask.sum() == 0:
            return self._scalar(float("nan"), preds)

        signal_scores = preds[signal_mask]
        background_scores = preds[background_mask]

        sorted_background, _ = th.sort(background_scores, descending=True)
        threshold_index = int(self.target_fpr * background_mask.sum())
        threshold_index = min(threshold_index, background_mask.sum() - 1)
        threshold = sorted_background[threshold_index]

        fpr = (background_scores >= threshold).float().mean().item()
        tpr = (signal_scores >= threshold).float().mean().item()

        if fpr == 0:
            return self._scalar(float("inf"), preds)
        return self._scalar(tpr * (1.0 / fpr) ** 0.5, preds)

    def _scalar(self, value: float, reference: th.Tensor) -> th.Tensor:
        """Wraps a Python float as a scalar tensor on the reference's device."""
        return th.tensor(value, dtype=th.float32, device=reference.device)
