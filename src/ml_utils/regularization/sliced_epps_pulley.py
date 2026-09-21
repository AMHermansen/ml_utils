"""Sliced Epps-Pulley characteristic-function test (LeJEPA SIGReg / KerJEPA
generalization).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import scipy.special
import torch as th
import torch.nn.functional as F
from typing_extensions import override

from ml_utils.regularization.base import DistributionRegularizer

if TYPE_CHECKING:
    import jaxtyping as jt
    from torch import Tensor


def _trapezoid_knots_weights(knots: int, t_max: float) -> tuple[Tensor, Tensor]:
    """Trapezoidal-rule knots/weights for `integral_{-t_max}^{t_max} f(t) dt`,
    exploiting evenness: only `t >= 0` is stored, with doubled weights (half
    weight at the `t=0` endpoint). The returned weights already include the
    `exp(-t^2/2)` window used to weight the characteristic-function
    comparison.
    """
    t = th.linspace(0, t_max, knots, dtype=th.float32)
    dt = t_max / (knots - 1)
    weights = th.full((knots,), 2 * dt, dtype=th.float32)
    weights[[0, -1]] = dt
    window = th.exp(-t.square() / 2)
    return t, weights * window


class SlicedEppsPulley(DistributionRegularizer):
    """Sliced Epps-Pulley characteristic-function test (LeJEPA arxiv
    2511.08544 / KerJEPA arxiv 2512.19605).

    Projects embeddings onto random directions and compares the empirical
    characteristic function against `phi` (the target's, evaluated at `t`)
    via trapezoidal quadrature.

    Args:
        in_features: Embedding dimensionality.
        t: Quadrature knots, shape `(num_knots,)`.
        weights: Quadrature weights, shape `(num_knots,)`.
        phi: Target characteristic function evaluated at `t`, shape
            `(num_knots,)`.
        num_slices: Number of random projection directions per call.
        normalize: L2-normalize embeddings before projecting (for targets
            supported only on the unit hypersphere).
    """

    def __init__(
        self,
        in_features: int,
        t: Tensor,
        weights: Tensor,
        phi: Tensor,
        num_slices: int = 256,
        normalize: bool = False,
    ) -> None:
        """Initialize SlicedEppsPulley.

        Args:
            in_features: Embedding dimensionality.
            t: Quadrature knots.
            weights: Quadrature weights.
            phi: Target characteristic function evaluated at `t`.
            num_slices: Number of random projection directions per call.
            normalize: L2-normalize embeddings before projecting.
        """
        super().__init__(in_features)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights)
        self._num_slices = num_slices
        self._normalize = normalize

    @classmethod
    def construct_sigreg(
        cls,
        in_features: int,
        knots: int = 17,
        t_max: float = 3.0,
        num_slices: int = 256,
    ) -> SlicedEppsPulley:
        """Isotropic-Gaussian target - this is LeJEPA's SIGReg exactly.

        Args:
            in_features: Embedding dimensionality.
            knots: Number of trapezoidal quadrature knots.
            t_max: Quadrature range `[0, t_max]`.
            num_slices: Number of random projection directions per call.

        Returns:
            A `SlicedEppsPulley` regularizer targeting `N(0, I)`.

        References:
            - LeJEPA: https://arxiv.org/abs/2511.08544.
        """
        t, weights = _trapezoid_knots_weights(knots, t_max)
        phi = th.exp(-t.square() / 2)
        return cls(in_features, t, weights, phi, num_slices)

    @classmethod
    def construct_laplace_sigreg(
        cls,
        in_features: int,
        scale: float = 1.0,
        knots: int = 17,
        t_max: float = 3.0,
        num_slices: int = 256,
    ) -> SlicedEppsPulley:
        """Multivariate Laplace target `Lap(0, scale*I)`, per KerJEPA
        Appendix B (arxiv 2512.19605).

        Args:
            in_features: Embedding dimensionality.
            scale: Laplace scale parameter.
            knots: Number of trapezoidal quadrature knots.
            t_max: Quadrature range `[0, t_max]`.
            num_slices: Number of random projection directions per call.

        Returns:
            A `SlicedEppsPulley` regularizer targeting `Lap(0, scale*I)`.
        """
        t, weights = _trapezoid_knots_weights(knots, t_max)
        phi = (1.0 + scale**2 * t**2) ** (-(in_features + 1) / 2)
        return cls(in_features, t, weights, phi, num_slices)

    @classmethod
    def construct_hypersphere_sigreg(
        cls,
        in_features: int,
        knots: int = 17,
        t_max: float = 3.0,
        num_slices: int = 256,
        gaussian_approximation_min_dim: int = 256,
    ) -> SlicedEppsPulley:
        """Uniform distribution on the hypersphere `S^{in_features-1}`.

        Normalizes embeddings onto the sphere internally - callers pass raw
        embeddings, not pre-normalized ones.

        Args:
            in_features: Embedding dimensionality.
            knots: Number of trapezoidal quadrature knots.
            t_max: Quadrature range `[0, t_max]`.
            num_slices: Number of random projection directions per call.
            gaussian_approximation_min_dim: Above this dim, the exact
                Bessel-function characteristic function overflows in float64 -
                approximated as `N(0, 1/in_features)` instead.

        Returns:
            A `SlicedEppsPulley` regularizer targeting `Unif(S^{in_features-1})`.
        """
        t, weights = _trapezoid_knots_weights(knots, t_max)
        phi = _hypersphere_characteristic_function(
            t, in_features, gaussian_approximation_min_dim
        )
        return cls(in_features, t, weights, phi, num_slices, normalize=True)

    @override
    def forward(
        self, proj: jt.Float[Tensor, "*leading batch_size in_features"]
    ) -> Tensor:
        if self._normalize:
            proj = F.normalize(proj, dim=-1)
        directions = th.randn(
            proj.size(-1), self._num_slices, device=proj.device, dtype=proj.dtype
        )
        directions = F.normalize(directions, dim=0)

        x_t = (proj @ directions).unsqueeze(-1) * self.t  # type: ignore
        cos_mean = x_t.cos().mean(-3)
        sin_mean = x_t.sin().mean(-3)
        err = (cos_mean - self.phi).square() + sin_mean.square()  # type: ignore
        statistic = (err @ self.weights) * proj.size(-2)  # type: ignore
        return statistic.mean()


def _hypersphere_characteristic_function(
    t: Tensor, dim: int, gaussian_approximation_min_dim: int
) -> Tensor:
    """`Gamma(dim/2) * (2/t)^(dim/2-1) * J_{dim/2-1}(t)`, the projected
    characteristic function of `Unif(S^{dim-1})`.

    Above `gaussian_approximation_min_dim`, approximated as `N(0, 1/dim)`
    (the exact formula overflows `Gamma(dim/2)` in float64 well before
    that). Below it, evaluated exactly: a Taylor series for small `|t|` and
    a log-domain Bessel evaluation otherwise, avoiding the overflow/branch-
    cut issues a direct evaluation hits.
    """
    if dim > gaussian_approximation_min_dim:
        return th.exp(-(t**2) / (2 * dim))

    order = dim / 2 - 1
    t_numpy = np.abs(t.detach().cpu().numpy().astype(np.float64))
    value = np.empty_like(t_numpy)
    zero = t_numpy == 0
    value[zero] = 1.0

    nonzero_index = np.where(~zero)[0]
    nonzero_t = t_numpy[nonzero_index]
    small = np.abs(nonzero_t) < 0.5
    large = ~small

    if np.any(small):
        index = nonzero_index[small]
        squared_quarter = (t_numpy[index] ** 2) / 4.0
        shape_param = dim / 2.0
        series = np.ones_like(t_numpy[index])
        term = np.ones_like(t_numpy[index])
        factorial, pochhammer = 1.0, 1.0
        for k in range(1, 6):
            factorial *= k
            pochhammer *= shape_param + (k - 1)
            term *= -squared_quarter
            series += term / (factorial * pochhammer)
        value[index] = series

    if np.any(large):
        index = nonzero_index[large]
        bessel = scipy.special.jv(order, t_numpy[index])
        log_abs_bessel = np.log(np.maximum(np.abs(bessel), 1e-300))
        log_abs_value = (
            math.lgamma(dim / 2) + order * np.log(2.0 / t_numpy[index]) + log_abs_bessel
        )
        value[index] = np.sign(bessel) * np.exp(log_abs_value)

    return th.as_tensor(value, dtype=t.dtype, device=t.device)
