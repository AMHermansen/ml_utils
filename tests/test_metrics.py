import math

import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.metrics import SicAtFixedFPR


def _make_binary_preds(background_scores: th.Tensor, signal_scores: th.Tensor):
    """Build a (preds, targets) pair for a 2-class problem (0=background, 1=signal).

    The score for each example is placed in column 1 (the signal column); it
    is what `SicAtFixedFPR` reads when `signal_indices=[1]` and
    `from_logits=False`. Column 0 is unused filler.
    """
    scores = th.cat([background_scores, signal_scores])
    targets = th.cat([
        th.zeros(background_scores.shape[0]),
        th.ones(signal_scores.shape[0]),
    ]).long()
    preds = th.zeros(scores.shape[0], 2)
    preds[:, 1] = scores
    return preds, targets


def test_sic_large_and_finite_for_separable_distributions():
    """A clearly-separated signal/background score distribution should give a
    large, finite SIC: near-perfect signal retention (TPR ~ 1) at the fixed
    background rejection point implies SIC ~ 1 / sqrt(target_fpr).
    """
    th.manual_seed(0)
    target_fpr = 0.01
    background_scores = th.randn(20_000)
    signal_scores = th.randn(20_000) + 6.0  # Far from the background mode.

    metric = SicAtFixedFPR(
        signal_indices=[1],
        background_indices=[0],
        target_fpr=target_fpr,
        from_logits=False,
    )
    preds, targets = _make_binary_preds(background_scores, signal_scores)
    metric.update(preds, targets)
    sic = metric.compute()

    assert math.isfinite(sic)
    # With near-total separation, TPR ~ 1, so SIC should approach
    # 1 / sqrt(target_fpr) = 10.
    assert sic > 8.0


def test_sic_matches_sqrt_target_fpr_for_random_classifier():
    """For a non-separable ("random") classifier, signal and background scores
    are drawn from the identical distribution. At the threshold nearest
    `target_fpr`, TPR ~ FPR ~ target_fpr by symmetry (same distribution), so
    SIC = TPR / sqrt(FPR) ~ target_fpr / sqrt(target_fpr) = sqrt(target_fpr).
    This is the well-known SIC-of-a-random-classifier baseline.
    """
    th.manual_seed(1)
    target_fpr = 0.05
    background_scores = th.randn(20_000)
    signal_scores = th.randn(20_000)  # Identical distribution: no separation.

    metric = SicAtFixedFPR(
        signal_indices=[1],
        background_indices=[0],
        target_fpr=target_fpr,
        from_logits=False,
    )
    preds, targets = _make_binary_preds(background_scores, signal_scores)
    metric.update(preds, targets)
    sic = metric.compute()

    expected = math.sqrt(target_fpr)
    assert math.isfinite(sic)
    assert abs(sic - expected) < 0.03


def test_sic_is_nan_when_no_signal_present():
    """If the accumulated targets contain no signal-class examples, SIC is
    undefined and the metric should report NaN (mirroring
    `RejectionAtFixedEfficiency`'s handling of the analogous edge case).
    """
    metric = SicAtFixedFPR(
        signal_indices=[1], background_indices=[0], from_logits=False
    )
    preds = th.zeros(10, 2)
    targets = th.zeros(10).long()  # All background, no signal.
    metric.update(preds, targets)

    assert math.isnan(metric.compute())


def test_sic_is_nan_when_no_background_present():
    """Symmetric edge case: no background-class examples present."""
    metric = SicAtFixedFPR(
        signal_indices=[1], background_indices=[0], from_logits=False
    )
    preds = th.zeros(10, 2)
    targets = th.ones(10).long()  # All signal, no background.
    metric.update(preds, targets)

    assert math.isnan(metric.compute())


def test_sic_from_logits_applies_softmax():
    """When `from_logits=True`, raw logits should be softmaxed before scoring,
    matching `RejectionAtFixedEfficiency`'s handling.
    """
    th.manual_seed(2)
    target_fpr = 0.1
    background_logits = th.randn(5_000, 2) + th.tensor([2.0, -2.0])
    signal_logits = th.randn(5_000, 2) + th.tensor([-2.0, 2.0])

    metric = SicAtFixedFPR(
        signal_indices=[1],
        background_indices=[0],
        target_fpr=target_fpr,
        from_logits=True,
    )
    preds = th.cat([background_logits, signal_logits])
    targets = th.cat([th.zeros(5_000), th.ones(5_000)]).long()
    metric.update(preds, targets)
    sic = metric.compute()

    assert math.isfinite(sic)
    assert sic > 1.0


def test_sic_compute_returns_a_scalar_tensor():
    """Lightning rejects a non-tensor from a logged metric's `compute`."""
    metric = SicAtFixedFPR(signal_indices=1, background_indices=0, from_logits=False)
    preds, targets = _make_binary_preds(
        background_scores=th.rand(100) * 0.5,
        signal_scores=0.5 + th.rand(100) * 0.5,
    )
    metric.update(preds, targets)
    value = metric.compute()
    assert isinstance(value, th.Tensor)
    assert value.ndim == 0


def test_sic_compute_returns_a_tensor_for_the_degenerate_cases():
    """The nan and inf branches must stay tensors too."""
    signal_only = SicAtFixedFPR(
        signal_indices=1, background_indices=0, from_logits=False
    )
    preds, targets = _make_binary_preds(
        background_scores=th.empty(0), signal_scores=th.rand(20)
    )
    signal_only.update(preds, targets)
    missing_class = signal_only.compute()
    assert isinstance(missing_class, th.Tensor)
    assert th.isnan(missing_class)


def test_sic_constant_prediction_is_no_skill_not_one():
    """A collapsed classifier that emits one score for every jet must report
    the no-skill SIC (~sqrt(target_fpr)), not the inflated 1.0 the tied
    threshold used to produce.
    """
    target_fpr = 0.01
    metric = SicAtFixedFPR(
        signal_indices=[1],
        background_indices=[0],
        target_fpr=target_fpr,
        from_logits=False,
    )
    preds, targets = _make_binary_preds(
        background_scores=th.full((5_000,), 3.14),
        signal_scores=th.full((5_000,), 3.14),
    )
    metric.update(preds, targets)
    sic = metric.compute()

    assert abs(float(sic) - math.sqrt(target_fpr)) < 0.02
    assert float(sic) < 0.5


@settings(deadline=None, max_examples=50)
@given(
    constant=st.floats(min_value=-20.0, max_value=20.0),
    signal_fraction=st.floats(min_value=0.1, max_value=0.9),
)
def test_sic_constant_prediction_is_finite_no_skill(constant, signal_fraction):
    """For any constant score and any class balance, SIC is finite and equal to
    the no-skill baseline.
    """
    target_fpr = 0.01
    total = 4_000
    num_signal = max(1, int(signal_fraction * total))
    metric = SicAtFixedFPR(
        signal_indices=[1],
        background_indices=[0],
        target_fpr=target_fpr,
        from_logits=False,
    )
    preds, targets = _make_binary_preds(
        background_scores=th.full((total - num_signal,), constant),
        signal_scores=th.full((num_signal,), constant),
    )
    metric.update(preds, targets)
    sic = float(metric.compute())

    assert math.isfinite(sic)
    assert abs(sic - math.sqrt(target_fpr)) < 0.05


@settings(deadline=None, max_examples=30)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_sic_invariant_under_monotonic_score_transform(seed):
    """SIC only depends on score ranking, so a strictly-monotonic transform of
    every score must leave it unchanged.
    """
    generator = th.Generator().manual_seed(seed)
    background_scores = th.randn(6_000, generator=generator)
    signal_scores = th.randn(6_000, generator=generator) + 1.5

    def sic_for(transform):
        metric = SicAtFixedFPR(
            signal_indices=[1],
            background_indices=[0],
            target_fpr=0.05,
            from_logits=False,
        )
        preds, targets = _make_binary_preds(
            transform(background_scores), transform(signal_scores)
        )
        metric.update(preds, targets)
        return float(metric.compute())

    identity = sic_for(lambda scores: scores)
    scaled = sic_for(lambda scores: 2.0 * scores + 1.0)
    exponentiated = sic_for(th.exp)

    assert abs(identity - scaled) < 1e-4
    assert abs(identity - exponentiated) < 1e-4
