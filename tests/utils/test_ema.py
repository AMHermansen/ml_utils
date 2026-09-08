import itertools
import unittest

import pytest
import torch as th
from hypothesis import given
from hypothesis import strategies as st
from torch import nn

from ml_utils.torch_utils.ema import cosine_schedule_value, ema_update_


class TestEMAUpdate(unittest.TestCase):
    def test_matches_formula(self):
        target = nn.Linear(4, 4, bias=False)
        source = nn.Linear(4, 4, bias=False)
        with th.no_grad():
            target.weight.fill_(1.0)
            source.weight.fill_(3.0)
        momentum = 0.75
        expected = momentum * 1.0 + (1.0 - momentum) * 3.0

        ema_update_(target, source, momentum)

        th.testing.assert_close(target.weight, th.full_like(target.weight, expected))

    def test_momentum_one_leaves_target_unchanged(self):
        target = nn.Linear(4, 4, bias=False)
        source = nn.Linear(4, 4, bias=False)
        original = target.weight.clone()

        ema_update_(target, source, momentum=1.0)

        th.testing.assert_close(target.weight, original)

    def test_momentum_zero_copies_source(self):
        target = nn.Linear(4, 4, bias=False)
        source = nn.Linear(4, 4, bias=False)

        ema_update_(target, source, momentum=0.0)

        th.testing.assert_close(target.weight, source.weight)

    def test_source_unmodified(self):
        target = nn.Linear(4, 4, bias=False)
        source = nn.Linear(4, 4, bias=False)
        original_source = source.weight.clone()

        ema_update_(target, source, momentum=0.5)

        th.testing.assert_close(source.weight, original_source)

    def test_mismatched_parameter_names_raises(self):
        target = nn.Linear(4, 4)
        source = nn.Linear(4, 4, bias=False)

        with pytest.raises(ValueError, match="identical parameter names"):
            ema_update_(target, source, momentum=0.5)


class TestCosineScheduleValue(unittest.TestCase):
    def test_start_at_step_zero(self):
        assert cosine_schedule_value(0, 100, start=0.992, end=1.0) == 0.992

    def test_end_at_total_steps(self):
        value = cosine_schedule_value(100, 100, start=0.992, end=1.0)
        assert abs(value - 1.0) < 1e-9

    def test_held_at_end_beyond_total_steps(self):
        value = cosine_schedule_value(1000, 100, start=0.992, end=1.0)
        assert abs(value - 1.0) < 1e-9

    def test_monotonic_increase(self):
        steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        values = [
            cosine_schedule_value(step, 100, start=0.0, end=1.0) for step in steps
        ]
        assert all(a <= b for a, b in itertools.pairwise(values))

    def test_nonpositive_total_steps_raises(self):
        with pytest.raises(ValueError, match="total_steps must be positive"):
            cosine_schedule_value(0, 0, start=0.0, end=1.0)

    @given(
        st.integers(min_value=0, max_value=10_000),
        st.integers(min_value=1, max_value=10_000),
    )
    def test_always_between_start_and_end(self, step, total_steps):
        start, end = 0.04, 0.07
        value = cosine_schedule_value(step, total_steps, start=start, end=end)
        assert start - 1e-9 <= value <= end + 1e-9
