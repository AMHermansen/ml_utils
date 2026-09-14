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

    SIC = TPR * sqrt(1 / FPR), evaluated at the ROC operating point whose
    false positive rate equals a fixed ``target_fpr`` (TPR linearly
    interpolated between the two bracketing ROC points). This measures how
    much a classifier improves the significance of a rare-signal search over
    doing nothing, at a given background-rejection operating point.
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
        """Computes SIC at ``target_fpr``.

        The ROC curve is built with tied scores collapsed to a single point,
        then TPR is linearly interpolated at exactly ``target_fpr``. A
        constant/degenerate score therefore yields the no-skill value
        ``sqrt(target_fpr)`` rather than an inflated one.

        Returns:
            A scalar tensor holding the SIC value. ``nan`` if there is no
            signal or no background in the accumulated data, ``inf`` if
            ``target_fpr`` is zero. A tensor rather than a float because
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

        target_fpr = min(float(self.target_fpr), 1.0)
        if target_fpr == 0.0:
            return self._scalar(float("inf"), preds)

        tpr_at_target = self._interpolate_tpr_at_fpr(
            preds[signal_mask], preds[background_mask], target_fpr
        )
        return self._scalar(tpr_at_target * (1.0 / target_fpr) ** 0.5, preds)

    def _interpolate_tpr_at_fpr(
        self,
        signal_scores: th.Tensor,
        background_scores: th.Tensor,
        target_fpr: float,
    ) -> float:
        """Linearly interpolate the tie-collapsed ROC curve's TPR at a fixed FPR."""
        scores = th.cat([signal_scores, background_scores])
        is_signal = th.cat([
            th.ones_like(signal_scores),
            th.zeros_like(background_scores),
        ])
        _, order = th.sort(scores, descending=True, stable=True)
        scores = scores[order]
        is_signal = is_signal[order]

        true_positives = th.cumsum(is_signal, dim=0)
        false_positives = th.cumsum(1.0 - is_signal, dim=0)

        last_of_tie_run = th.ones_like(scores, dtype=th.bool)
        last_of_tie_run[:-1] = scores[1:] != scores[:-1]

        origin = th.zeros(1, device=scores.device)
        tpr = th.cat([origin, true_positives[last_of_tie_run] / true_positives[-1]])
        fpr = th.cat([origin, false_positives[last_of_tie_run] / false_positives[-1]])

        upper = int(
            th.searchsorted(fpr, th.tensor(target_fpr, device=fpr.device)).item()
        )
        upper = min(max(upper, 1), fpr.numel() - 1)
        fpr_lo, fpr_hi = fpr[upper - 1].item(), fpr[upper].item()
        tpr_lo, tpr_hi = tpr[upper - 1].item(), tpr[upper].item()
        if fpr_hi == fpr_lo:
            return tpr_hi
        return tpr_lo + (tpr_hi - tpr_lo) * (target_fpr - fpr_lo) / (fpr_hi - fpr_lo)

    def _scalar(self, value: float, reference: th.Tensor) -> th.Tensor:
        """Wraps a Python float as a scalar tensor on the reference's device."""
        return th.tensor(value, dtype=th.float32, device=reference.device)
