import torch as th
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.regularization import SlicedEppsPulley
from ml_utils.regularization.sliced_epps_pulley import (
    _hypersphere_characteristic_function as hypersphere_cf,  # noqa: PLC2701
)
from ml_utils.regularization.sliced_epps_pulley import (
    _trapezoid_knots_weights as trapezoid_knots_weights,  # noqa: PLC2701
)
from tests.regularization.helpers import sample_isotropic_laplace, sample_uniform_sphere

th.manual_seed(0)


def test_sigreg_out_features_is_scalar() -> None:
    regularizer = SlicedEppsPulley.construct_sigreg(in_features=8)
    assert regularizer.in_features == 8
    assert regularizer.out_features == 1


def test_sigreg_matches_reference_epps_pulley_statistic() -> None:
    """Reproduces LeJEPA's actual `EppsPulley.forward` (trapezoidal
    quadrature over `t = linspace(0, t_max, knots)`, both cos and sin
    error terms, `* N` scaling) directly, not just its docstring claim.
    """
    proj = th.randn(200, 6)

    th.manual_seed(1)
    directions = F.normalize(th.randn(6, 64), dim=0)
    t, weights = trapezoid_knots_weights(17, 3.0)
    phi = th.exp(-t.square() / 2)
    x_t = (proj @ directions).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - phi).square() + x_t.sin().mean(-3).square()
    expected = ((err @ weights) * proj.size(-2)).mean()

    regularizer = SlicedEppsPulley.construct_sigreg(
        in_features=6, knots=17, t_max=3.0, num_slices=64
    )
    th.manual_seed(1)
    actual = regularizer(proj)
    th.testing.assert_close(actual, expected)


@given(dim=st.integers(min_value=2, max_value=16))
@settings(deadline=None, max_examples=10)
def test_sigreg_on_target_scores_far_below_collapsed_batch(dim: int) -> None:
    """The `* N`-scaled Epps-Pulley statistic is a goodness-of-fit test
    statistic: it stays O(1) under the null rather than shrinking toward
    zero as the batch grows, so on-target correctness is checked relative
    to a collapsed batch rather than against an absolute threshold.
    """
    regularizer = SlicedEppsPulley.construct_sigreg(in_features=dim, num_slices=256)
    on_target = regularizer(th.randn(1024, dim))
    collapsed = regularizer(th.ones(1024, dim) + th.randn(1024, dim) * 1e-4)
    assert on_target * 10 < collapsed


def test_sigreg_collapsed_batch_scores_higher_than_spread() -> None:
    dim = 8
    regularizer = SlicedEppsPulley.construct_sigreg(in_features=dim, num_slices=512)
    collapsed = th.ones(256, dim) + th.randn(256, dim) * 1e-4
    spread = th.randn(256, dim)
    assert regularizer(collapsed) > regularizer(spread)


@given(dim=st.integers(min_value=2, max_value=16))
@settings(deadline=None, max_examples=10)
def test_laplace_sigreg_on_target_scores_far_below_collapsed_batch(dim: int) -> None:
    scale = 1.0
    regularizer = SlicedEppsPulley.construct_laplace_sigreg(
        in_features=dim, scale=scale, num_slices=256
    )
    on_target = regularizer(sample_isotropic_laplace(1024, dim, scale))
    collapsed = regularizer(th.ones(1024, dim) + th.randn(1024, dim) * 1e-4)
    assert on_target * 10 < collapsed


def test_hypersphere_sigreg_on_target_scores_far_below_collapsed_batch() -> None:
    dim = 8
    regularizer = SlicedEppsPulley.construct_hypersphere_sigreg(
        in_features=dim, num_slices=256
    )
    on_target = regularizer(sample_uniform_sphere(1024, dim))
    collapsed = regularizer(th.ones(1024, dim) + th.randn(1024, dim) * 1e-4)
    assert th.isfinite(on_target)
    assert on_target * 10 < collapsed


def test_hypersphere_sigreg_normalizes_unnormalized_input() -> None:
    """Callers must not need to normalize embeddings themselves."""
    dim = 8
    th.manual_seed(2)
    regularizer = SlicedEppsPulley.construct_hypersphere_sigreg(
        in_features=dim, num_slices=256
    )
    on_sphere = sample_uniform_sphere(2048, dim)
    radii = 0.1 + 10 * th.rand(2048, 1)

    th.manual_seed(3)
    normalized_loss = regularizer(on_sphere)
    th.manual_seed(3)
    unnormalized_loss = regularizer(on_sphere * radii)
    th.testing.assert_close(normalized_loss, unnormalized_loss)


@given(dim=st.integers(min_value=2, max_value=32))
@settings(deadline=None, max_examples=10)
def test_hypersphere_characteristic_function_matches_monte_carlo(dim: int) -> None:
    samples = sample_uniform_sphere(300_000, dim)
    direction = F.normalize(th.randn(dim), dim=0)
    projected = samples @ direction
    t_values = th.tensor([-3.0, -1.5, -0.7, -0.3, 0.0, 0.3, 0.7, 1.5, 3.0])
    empirical_cf = th.cos(projected[:, None] * t_values[None, :]).mean(dim=0)
    closed_form_cf = hypersphere_cf(t_values, dim, gaussian_approximation_min_dim=256)
    th.testing.assert_close(empirical_cf, closed_form_cf, atol=5e-3, rtol=5e-3)


@given(dim=st.integers(min_value=2, max_value=512))
@settings(deadline=None, max_examples=25)
def test_hypersphere_characteristic_function_is_even(dim: int) -> None:
    """Guards against `scipy.special.jv`'s branch cut at negative arguments
    for non-integer order (every odd `dim`).
    """
    t_values = th.tensor([0.3, 0.7, 1.5, 3.0, 5.0])
    positive = hypersphere_cf(t_values, dim, gaussian_approximation_min_dim=256)
    negative = hypersphere_cf(-t_values, dim, gaussian_approximation_min_dim=256)
    th.testing.assert_close(positive, negative)
    assert th.isfinite(positive).all()


@given(
    dim=st.integers(min_value=2, max_value=255),
    t=st.floats(min_value=0.01, max_value=1.0),
)
@settings(deadline=None, max_examples=50)
def test_hypersphere_characteristic_function_stays_finite_and_in_range_at_small_t(
    dim: int, t: float
) -> None:
    """The Taylor-series branch must stay finite and bounded across the
    full small-`t` range it covers, for every `dim` below
    `gaussian_approximation_min_dim`.
    """
    value = hypersphere_cf(th.tensor([t]), dim, gaussian_approximation_min_dim=256)
    assert th.isfinite(value).all()
    assert (value.abs() <= 1.0001).all()
