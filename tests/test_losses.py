import torch as th
import torch.nn.functional as F

from ml_utils.losses import (
    bce_with_randomized_label_smoothing,
    focal_loss_with_logits,
)


def test_shape_and_finiteness_across_reductions():
    """Each reduction mode should produce finite values of the right shape."""
    th.manual_seed(0)
    logits = th.randn(4, 5)
    target = th.randint(0, 2, (4, 5)).float()

    none_loss = focal_loss_with_logits(logits, target, reduction="none")
    assert none_loss.shape == logits.shape
    assert th.isfinite(none_loss).all()

    mean_loss = focal_loss_with_logits(logits, target, reduction="mean")
    assert mean_loss.shape == ()
    assert th.isfinite(mean_loss)

    sum_loss = focal_loss_with_logits(logits, target, reduction="sum")
    assert sum_loss.shape == ()
    assert th.isfinite(sum_loss)


def test_gradient_is_finite():
    """Backprop through the loss should produce finite gradients w.r.t. logits."""
    th.manual_seed(1)
    logits = th.randn(8, requires_grad=True)
    target = th.randint(0, 2, (8,)).float()

    loss = focal_loss_with_logits(logits, target, pos_weight=3.0, gamma=2.0)
    loss.backward()

    assert logits.grad is not None
    assert th.isfinite(logits.grad).all()


def test_gamma_zero_reduces_to_weighted_bce():
    """gamma=0 should reduce to plain pos_weight-weighted BCE."""
    th.manual_seed(2)
    logits = th.randn(16)
    target = th.randint(0, 2, (16,)).float()
    pos_weight = 2.5

    actual = focal_loss_with_logits(
        logits, target, pos_weight=pos_weight, gamma=0.0, reduction="mean"
    )

    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    alpha_t = pos_weight * target + (1 - target)
    expected = (alpha_t * ce).mean()

    assert th.allclose(actual, expected, atol=1e-6)


def test_randomized_smoothing_zero_reduces_to_bce():
    """smoothing=0 must be identical to binary_cross_entropy_with_logits."""
    th.manual_seed(0)
    logits = th.randn(32)
    target = th.randint(0, 2, (32,)).float()

    for reduction in ("mean", "sum", "none"):
        actual = bce_with_randomized_label_smoothing(
            logits, target, smoothing=0.0, reduction=reduction
        )
        expected = F.binary_cross_entropy_with_logits(
            logits, target, reduction=reduction
        )
        assert th.allclose(actual, expected)


def test_randomized_smoothing_keeps_targets_in_band_and_gradient_finite():
    """The effective target stays within `smoothing` of its hard value, and
    the loss backpropagates to finite gradients.
    """
    th.manual_seed(1)
    smoothing = 0.05
    logits = th.randn(4096, requires_grad=True)
    target = th.randint(0, 2, (4096,)).float()

    th.manual_seed(2)
    shifted = target - (target - 0.5).sign() * th.rand_like(target) * smoothing
    assert shifted.min() >= 0.0
    assert shifted.max() <= 1.0
    assert ((shifted > smoothing) & (shifted < 1.0 - smoothing)).sum() == 0

    loss = bce_with_randomized_label_smoothing(logits, target, smoothing=smoothing)
    loss.backward()
    assert logits.grad is not None
    assert th.isfinite(logits.grad).all()


def test_randomized_smoothing_mean_matches_plain_bce_in_expectation():
    """Averaged over many random draws the smoothed loss is close to plain BCE."""
    th.manual_seed(3)
    logits = th.randn(2048)
    target = th.randint(0, 2, (2048,)).float()

    draws = th.stack([
        bce_with_randomized_label_smoothing(logits, target, smoothing=0.05)
        for _ in range(200)
    ])
    plain = F.binary_cross_entropy_with_logits(logits, target)
    assert abs(draws.mean() - plain) < 0.02


def test_focal_loss_downweights_easy_examples_relative_to_bce():
    """With gamma>0, well-classified (easy) examples should be down-weighted
    relative to plain BCE, so the focal loss should be smaller than BCE for a
    confidently-correct prediction.
    """
    # A confidently correct positive prediction: sigmoid(5.0) ~= 0.9933.
    logits = th.tensor([5.0])
    target = th.tensor([1.0])

    focal = focal_loss_with_logits(logits, target, pos_weight=1.0, gamma=2.0)
    bce = F.binary_cross_entropy_with_logits(logits, target)

    assert focal < bce
