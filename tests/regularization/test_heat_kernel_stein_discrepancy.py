import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.regularization import HeatKernelSteinDiscrepancy
from tests.regularization.helpers import sample_uniform_sphere

th.manual_seed(0)


def test_heat_ksd_dirac_batch_equals_one() -> None:
    """The reference implementation normalizes so a collapsed (Dirac) batch
    scores exactly 1.
    """
    dim = 8
    regularizer = HeatKernelSteinDiscrepancy.construct_heat_ksd(
        in_features=dim, lmax=64, grid_size=512
    )
    dirac = th.zeros(64, dim)
    dirac[:, 0] = 1.0
    th.testing.assert_close(regularizer(dirac), th.tensor(1.0), atol=1e-3, rtol=1e-3)


@given(dim=st.integers(min_value=3, max_value=16))
@settings(deadline=None, max_examples=10)
def test_heat_ksd_near_zero_for_on_target_uniform_sphere_batch(dim: int) -> None:
    regularizer = HeatKernelSteinDiscrepancy.construct_heat_ksd(
        in_features=dim, lmax=64, grid_size=512
    )
    loss = regularizer(sample_uniform_sphere(2048, dim))
    assert loss.item() < 5e-2


def test_heat_ksd_rejects_dim_below_three() -> None:
    """`scipy.special.eval_gegenbauer` does not implement the `alpha=0`
    (`dim=2`) limiting case.
    """
    with pytest.raises(ValueError, match="dim"):
        HeatKernelSteinDiscrepancy.construct_heat_ksd(in_features=2)


def test_heat_ksd_collapsed_batch_scores_higher_than_spread() -> None:
    dim = 8
    regularizer = HeatKernelSteinDiscrepancy.construct_heat_ksd(
        in_features=dim, lmax=64, grid_size=512
    )
    collapsed = th.ones(256, dim) + th.randn(256, dim) * 1e-4
    spread = sample_uniform_sphere(256, dim)
    assert regularizer(collapsed) > regularizer(spread)


def test_heat_ksd_out_features_is_scalar() -> None:
    regularizer = HeatKernelSteinDiscrepancy.construct_heat_ksd(
        in_features=8, lmax=64, grid_size=512
    )
    assert regularizer.in_features == 8
    assert regularizer.out_features == 1
