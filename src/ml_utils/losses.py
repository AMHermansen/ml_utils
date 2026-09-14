"""General-purpose loss functions."""

import torch as th
import torch.nn.functional as F
from torch import Tensor


def bce_with_randomized_label_smoothing(
    logits: Tensor,
    target: Tensor,
    smoothing: float = 0.05,
    reduction: str = "mean",
) -> Tensor:
    """Binary cross-entropy from logits with per-element randomized label smoothing.

    Each target is moved toward 0.5 by an independent random fraction drawn
    uniformly from ``[0, smoothing)``:
    ``target' = target - sign(target - 0.5) * U[0, smoothing) * 1``.
    With ``smoothing=0`` this is exactly
    ``binary_cross_entropy_with_logits``.

    Args:
        logits: Raw logits, any shape.
        target: Binary targets (0. or 1.) broadcastable to `logits`'s shape.
        smoothing: Upper bound on the per-element shift toward 0.5.
        reduction: Reduction applied to the per-element loss: "mean", "sum",
            or "none".

    Returns:
        Scalar loss tensor, or the per-element loss tensor if
        `reduction="none"`.
    """
    if smoothing > 0:
        target = target - (target - 0.5).sign() * th.rand_like(target) * smoothing
    return F.binary_cross_entropy_with_logits(
        logits, target.view_as(logits), reduction=reduction
    )


def focal_loss_with_logits(
    input_: Tensor,
    target: Tensor,
    pos_weight: float = 1.0,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> Tensor:
    """Binary focal loss (Lin et al. 2017) computed from raw logits.

    A binary cross-entropy variant that down-weights easy/well-classified
    examples via a ``(1 - p_t) ** gamma`` modulating factor, and up-weights
    the positive class via ``pos_weight``. Useful for class-imbalanced binary
    classification (e.g. sparse positive edges in a graph).

    Args:
        input_: Raw logits, any shape.
        target: Binary targets (0. or 1.) matching `input_`'s shape.
        pos_weight: Multiplicative weight applied to positive-class terms
            (class-imbalance correction, analogous to BCE's `pos_weight`).
        gamma: Focusing parameter; higher values down-weight easy examples
            more aggressively. `gamma=0` reduces to plain weighted BCE.
        reduction: Reduction to apply to the per-element loss: "mean", "sum",
            or "none".

    Returns:
        Scalar loss tensor, or the per-element loss tensor if
        `reduction="none"`.
    """
    p = th.sigmoid(input_)
    ce = F.binary_cross_entropy_with_logits(input_, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = pos_weight * target + (1 - target)
    loss = alpha_t * (1 - p_t).pow(gamma) * ce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
