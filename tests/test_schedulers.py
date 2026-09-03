"""Tests for the custom learning rate schedulers."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch as th
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from ml_utils.torch_utils.optim import FlatThenExponentialDecay

BASE_LR = 1e-3


def _optimizer() -> SGD:
    """Single-parameter optimizer to attach a scheduler to."""
    return SGD([th.nn.Parameter(th.zeros(1))], lr=BASE_LR)


def _factors(total_steps: int, **kwargs: float) -> list[float]:
    """Learning rate factors of a FlatThenExponentialDecay over [0, total_steps]."""
    scheduler = FlatThenExponentialDecay(
        _optimizer(), total_steps=total_steps, **kwargs
    )
    (lr_lambda,) = scheduler.lr_lambdas
    return [lr_lambda(step) for step in range(total_steps + 1)]


def test_the_rate_is_flat_over_the_leading_fraction() -> None:
    """No warmup: the factor is exactly 1.0 up to the end of the flat phase."""
    factors = _factors(1000, flat_fraction=0.7)

    assert all(factor == 1.0 for factor in factors[:701])
    assert factors[701] < 1.0


def test_the_final_factor_is_reached_exactly() -> None:
    """The factor equals final_factor at total_steps and stays there afterwards."""
    scheduler = FlatThenExponentialDecay(
        _optimizer(), total_steps=1000, final_factor=0.01
    )
    (lr_lambda,) = scheduler.lr_lambdas

    assert lr_lambda(1000) == pytest.approx(0.01)
    assert lr_lambda(5000) == pytest.approx(0.01)


def test_the_decay_is_monotonic() -> None:
    """The factor never increases across the whole schedule."""
    factors = _factors(1000)

    assert all(later <= earlier for earlier, later in pairwise(factors))


def test_it_matches_a_multistep_staircase_up_to_one_tick_of_phase() -> None:
    """The factors reproduce weaver's flat+decay staircase, offset by a single tick.

    weaver ticks a MultiStepLR a fixed number of times per run, decaying over the
    final 30 percent of ticks with gamma = final_factor ** (1 / num_decay_ticks).
    A per-step lambda traverses the same envelope continuously, so its factor at
    tick t equals the staircase's at tick t - 1.
    """
    num_ticks, steps_per_tick, final_factor = 100, 100, 0.01
    num_decay_ticks = int(num_ticks * 0.3)
    gamma = final_factor ** (1.0 / num_decay_ticks)

    optimizer = _optimizer()
    staircase = MultiStepLR(
        optimizer,
        milestones=list(range(num_ticks - num_decay_ticks, num_ticks)),
        gamma=gamma,
    )
    optimizer.step()
    staircase_factors = []
    for _ in range(num_ticks + 1):
        staircase_factors.append(staircase.get_last_lr()[0] / BASE_LR)
        staircase.step()

    scheduler = FlatThenExponentialDecay(
        _optimizer(),
        total_steps=num_ticks * steps_per_tick,
        flat_fraction=0.7,
        final_factor=final_factor,
    )
    (lr_lambda,) = scheduler.lr_lambdas
    continuous_factors = [lr_lambda(tick * steps_per_tick) for tick in range(num_ticks)]

    assert continuous_factors[1:] == pytest.approx(
        staircase_factors[: num_ticks - 1], rel=1e-12
    )
    assert staircase_factors[-1] == pytest.approx(final_factor)
    assert lr_lambda(num_ticks * steps_per_tick) == pytest.approx(final_factor)


def test_it_scales_the_optimizer_rate() -> None:
    """Stepping the scheduler drives the optimizer's own learning rate."""
    optimizer = _optimizer()
    scheduler = FlatThenExponentialDecay(optimizer, total_steps=10, flat_fraction=0.0)
    optimizer.step()

    for _ in range(10):
        scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR * 0.01)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"total_steps": 0}, "total_steps must be positive"),
        ({"total_steps": 100, "flat_fraction": 1.0}, "flat_fraction must be in"),
        ({"total_steps": 100, "flat_fraction": -0.1}, "flat_fraction must be in"),
        ({"total_steps": 100, "final_factor": 0.0}, "final_factor must be positive"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict[str, float], match: str) -> None:
    """Out-of-range arguments raise rather than producing a silent no-op schedule."""
    with pytest.raises(ValueError, match=match):
        FlatThenExponentialDecay(_optimizer(), **kwargs)
