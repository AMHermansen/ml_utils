"""Kernel Stein Discrepancy regularizer (KerJEPA) arxiv 2512.19605."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch as th
from typing_extensions import override

from ml_utils.regularization.base import DistributionRegularizer
from ml_utils.utils import default

if TYPE_CHECKING:
    from collections.abc import Callable

    import jaxtyping as jt
    from torch import Tensor


def gaussian_score(scale: float = 1.0) -> Callable[[Tensor], Tensor]:
    """`grad_x log p(x)` for `N(0, scale**2 * I)`."""
    return lambda x: -x / scale**2


def laplace_score(scale: float = 1.0) -> Callable[[Tensor], Tensor]:
    """`grad_x log p(x)` for `Lap(0, scale*I)`."""

    def score(x: Tensor) -> Tensor:
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return -x / (scale * norm)

    return score


class GaussianKernel:
    """Gaussian Stein kernel, per KerJEPA Table 3 (arxiv 2512.19605).

    Args:
        gamma: Bandwidth: `k(x, y) = exp(-gamma * ||x - y||^2)`.
    """

    def __init__(self, gamma: float = 1.0) -> None:
        """Initialize GaussianKernel.

        Args:
            gamma: Bandwidth: `k(x, y) = exp(-gamma * ||x - y||^2)`.
        """
        self._gamma = gamma

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        squared_distance = (x - y).pow(2).sum(dim=-1)
        return th.exp(-self._gamma * squared_distance)

    def grad_x(self, x: Tensor, y: Tensor) -> Tensor:
        gamma = self._gamma
        squared_distance = (x - y).pow(2).sum(dim=-1, keepdim=True)
        return -2 * gamma * (x - y) * th.exp(-gamma * squared_distance)

    def trace_grad_xy(self, x: Tensor, y: Tensor) -> Tensor:
        gamma = self._gamma
        dim = x.shape[-1]
        squared_distance = (x - y).pow(2).sum(dim=-1)
        return (2 * gamma * dim - 4 * gamma**2 * squared_distance) * th.exp(
            -gamma * squared_distance
        )


class InverseMultiquadricKernel:
    """Inverse multiquadric Stein kernel, per KerJEPA Table 3 (arxiv 2512.19605).

    Args:
        alpha: `k(x, y) = (1 + alpha * ||x - y||^2) ** -beta`.
        beta: See `alpha`.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0) -> None:
        """Initialize InverseMultiquadricKernel.

        Args:
            alpha: `k(x, y) = (1 + alpha * ||x - y||^2) ** -beta`.
            beta: See `alpha`.
        """
        self._alpha = alpha
        self._beta = beta

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        alpha, beta = self._alpha, self._beta
        squared_distance = (x - y).pow(2).sum(dim=-1)
        return (1 + alpha * squared_distance) ** (-beta)

    def grad_x(self, x: Tensor, y: Tensor) -> Tensor:
        alpha, beta = self._alpha, self._beta
        squared_distance = (x - y).pow(2).sum(dim=-1, keepdim=True)
        return (
            -2
            * alpha
            * beta
            * (x - y)
            * (1 + alpha * squared_distance) ** (-(beta + 1))
        )

    def trace_grad_xy(self, x: Tensor, y: Tensor) -> Tensor:
        # KerJEPA Table 3 lists only the second term below; it omits the first
        # (dimension-dependent) term of this divergence-of-a-radial-vector-field
        # expansion. Both terms are required to match autograd - see
        # tests/test_regularization.py's autograd cross-check.
        alpha, beta = self._alpha, self._beta
        dim = x.shape[-1]
        squared_distance = (x - y).pow(2).sum(dim=-1)
        base = 1 + alpha * squared_distance
        dim_term = 2 * alpha * beta * dim * base ** (-(beta + 1))
        distance_term = 4 * alpha**2 * beta * (beta + 1) * squared_distance
        return dim_term - distance_term * base ** (-(beta + 2))


class KernelSteinDiscrepancy(DistributionRegularizer):
    """Unbiased KSD U-statistic (KerJEPA eq. 25-26, arxiv 2512.19605).

    Args:
        in_features: Embedding dimensionality.
        kernel: Stein kernel (`GaussianKernel`/`InverseMultiquadricKernel`).
        score_fn: Target's score function, `grad_x log p(x)`.
    """

    def __init__(
        self,
        in_features: int,
        kernel: GaussianKernel | InverseMultiquadricKernel,
        score_fn: Callable[[Tensor], Tensor],
    ) -> None:
        """Initialize KernelSteinDiscrepancy.

        Args:
            in_features: Embedding dimensionality.
            kernel: Stein kernel.
            score_fn: Target's score function, `grad_x log p(x)`.
        """
        super().__init__(in_features)
        self._kernel = kernel
        self._score_fn = score_fn

    @classmethod
    def construct_gaussian_ksd(
        cls,
        in_features: int,
    ) -> KernelSteinDiscrepancy:
        """Kernel Stein Discrepancy against an isotropic Gaussian (KerJEPA).

        Args:
            in_features: Embedding dimensionality.

        Returns:
            A `KernelSteinDiscrepancy` regularizer using the default
            `GaussianKernel` and Gaussian score function.
        """
        return cls(
            in_features=in_features, 
            kernel=GaussianKernel(), 
            score_fn=gaussian_score(),
        )

    @override
    def forward(
        self, proj: jt.Float[Tensor, "*leading batch_size in_features"]
    ) -> Tensor:
        batch_size = proj.shape[-2]
        score = self._score_fn(proj)

        x = proj.unsqueeze(-2)  # (*leading, batch_size, 1, dim)
        y = proj.unsqueeze(-3)  # (*leading, 1, batch_size, dim)
        score_x = score.unsqueeze(-2)
        score_y = score.unsqueeze(-3)

        kernel_matrix = self._kernel(x, y)
        grad_x_matrix = self._kernel.grad_x(x, y)
        trace_matrix = self._kernel.trace_grad_xy(x, y)

        # grad_y k(x,y) = -grad_x k(x,y) for a radial kernel.
        stein_matrix = (
            (score_x * kernel_matrix.unsqueeze(-1) * score_y).sum(dim=-1)
            - (score_x * grad_x_matrix).sum(dim=-1)
            + (grad_x_matrix * score_y).sum(dim=-1)
            + trace_matrix
        )
        diagonal = th.eye(batch_size, dtype=th.bool, device=proj.device)
        off_diagonal = stein_matrix.masked_fill(diagonal, 0.0)
        per_leading = off_diagonal.sum(dim=(-2, -1)) / (batch_size * (batch_size - 1))
        return per_leading.mean()
