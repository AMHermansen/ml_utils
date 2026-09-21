"""Heat-kernel Stein Discrepancy on the hypersphere (SphereJEPA)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import scipy.special
import torch as th
import torch.nn.functional as F
from typing_extensions import override

from ml_utils.regularization.base import DistributionRegularizer
from ml_utils.utils import default

if TYPE_CHECKING:
    import jaxtyping as jt
    from torch import Tensor


class HeatKernel:
    """Spectral heat kernel on `S^{dim-1}` via an orthonormal Gegenbauer
    basis (SphereJEPA).

    Args:
        dim: Ambient dimension of the sphere `S^{dim-1}`. Must be at least
            3 - `scipy.special.eval_gegenbauer` does not implement the
            `alpha=0` (`dim=2`) limiting case, returning 0 for every mode
            beyond the zeroth.
        temperature: Heat-diffusion time; larger values concentrate the
            kernel closer to zonal mode 0.
        lmax: Number of Gegenbauer spectral modes to sum.
        grid_size: Resolution of the precomputed interpolation grid over
            `c in [-1, 1]`.

    Raises:
        ValueError: If `dim < 3`.
    """

    def __init__(
        self, dim: int, temperature: float, lmax: int = 512, grid_size: int = 4096
    ) -> None:
        """Initialize HeatKernel.

        Args:
            dim: Ambient dimension of the sphere `S^{dim-1}`. Must be at
                least 3.
            temperature: Heat-diffusion time.
            lmax: Number of Gegenbauer spectral modes to sum.
            grid_size: Resolution of the precomputed interpolation grid.

        Raises:
            ValueError: If `dim < 3`.
        """
        if dim < 3:
            raise ValueError(
                f"HeatKernel requires dim >= 3 (Gegenbauer alpha=(dim-2)/2 is "
                f"degenerate at dim=2), got dim={dim}."
            )
        alpha = (dim - 2) / 2
        degree = np.arange(lmax + 1)
        eigenvalue = degree * (degree + dim - 2)
        spectral_weight = np.exp(-eigenvalue * temperature)
        gegenbauer_at_one = np.array(
            [scipy.special.eval_gegenbauer(int(mode), alpha, 1.0) for mode in degree],
            dtype=np.float64,
        )
        normalization = np.sum(spectral_weight * gegenbauer_at_one)
        beta = spectral_weight * np.sqrt(gegenbauer_at_one) / normalization

        c_grid = np.linspace(-1.0, 1.0, grid_size)
        phi = np.zeros_like(c_grid)
        phi_prime = np.zeros_like(c_grid)
        phi_second = np.zeros_like(c_grid)
        for mode in range(lmax + 1):
            scale = math.sqrt(gegenbauer_at_one[mode])
            phi += (
                beta[mode] * scipy.special.eval_gegenbauer(mode, alpha, c_grid) / scale
            )
            if mode >= 1:
                phi_prime += (
                    beta[mode]
                    * (2.0 * alpha)
                    * scipy.special.eval_gegenbauer(mode - 1, alpha + 1.0, c_grid)
                    / scale
                )
            if mode >= 2:
                phi_second += (
                    beta[mode]
                    * (4.0 * alpha * (alpha + 1.0))
                    * scipy.special.eval_gegenbauer(mode - 2, alpha + 2.0, c_grid)
                    / scale
                )

        eps = 1e-15
        phi = np.maximum(phi, eps)
        phi_prime = np.maximum(phi_prime, eps)
        phi_second = np.maximum(phi_second, eps)
        log_phi_prime = phi_prime / phi

        self._c_grid = th.tensor(c_grid, dtype=th.float64)
        self._phi_table = th.tensor(phi, dtype=th.float64)
        self._phi_prime_table = th.tensor(phi_prime, dtype=th.float64)
        self._phi_second_table = th.tensor(phi_second, dtype=th.float64)
        self._log_phi_prime_table = th.tensor(log_phi_prime, dtype=th.float64)

    def phi(self, c: Tensor) -> Tensor:
        """Heat-kernel value at cosine similarity `c`."""
        return self._interpolate(c, self._phi_table)

    def phi_prime(self, c: Tensor) -> Tensor:
        """First derivative of `phi` with respect to `c`."""
        return self._interpolate(c, self._phi_prime_table)

    def phi_second(self, c: Tensor) -> Tensor:
        """Second derivative of `phi` with respect to `c`."""
        return self._interpolate(c, self._phi_second_table)

    def log_kernel_prime(self, c: Tensor) -> Tensor:
        """`d/dc log phi(c) = phi'(c) / phi(c)`."""
        return self._interpolate(c, self._log_phi_prime_table)

    def _interpolate(self, c: Tensor, table: Tensor) -> Tensor:
        """Linear interpolation of a precomputed grid function at `c`."""
        grid = self._c_grid.to(device=c.device, dtype=c.dtype)
        table = table.to(device=c.device, dtype=c.dtype)
        flat = c.reshape(-1)
        index = th.bucketize(flat, grid).clamp(1, grid.shape[0] - 1)
        lower, upper = index - 1, index
        weight_upper = (flat - grid[lower]) / (grid[upper] - grid[lower])
        interpolated = (1 - weight_upper) * table[lower] + weight_upper * table[upper]
        return interpolated.view_as(c)


class HeatKernelSteinDiscrepancy(DistributionRegularizer):
    """KSD against `Unif(S^{in_features-1})` using the spectral heat kernel
    (SphereJEPA).

    Operates on pairwise cosine similarities rather than a Euclidean score
    function, so (unlike `KernelSteinDiscrepancy`) it only supports
    hypersphere targets and normalizes embeddings internally.

    Args:
        in_features: Embedding dimensionality (sphere ambient dimension).
        kernel: Heat kernel on `S^{in_features-1}`.
    """

    def __init__(self, in_features: int, kernel: HeatKernel) -> None:
        """Initialize HeatKernelSteinDiscrepancy.

        Args:
            in_features: Embedding dimensionality (sphere ambient dimension).
            kernel: Heat kernel on `S^{in_features-1}`.
        """
        super().__init__(in_features)
        self._kernel = kernel
        one = th.tensor([1.0])
        dirac_constant = (
            0.5
            * kernel.phi(one)[0]
            * (in_features - 1)
            * kernel.log_kernel_prime(one)[0]
        )
        self.register_buffer("_dirac_constant", dirac_constant)

    @classmethod
    def construct_heat_ksd(
        cls,
        in_features: int,
        temperature: float | None = None,
        lmax: int = 512,
        grid_size: int = 4096,
    ) -> HeatKernelSteinDiscrepancy:
        """Kernel Stein Discrepancy against `Unif(S^{in_features-1})` using
        the spectral heat kernel (SphereJEPA).

        Args:
            in_features: Embedding dimensionality (sphere ambient
                dimension). Must be at least 3 (see `HeatKernel`).
            temperature: Heat-diffusion time. Defaults to `4 / in_features`.
            lmax: Number of Gegenbauer spectral modes to sum.
            grid_size: Resolution of the precomputed interpolation grid.

        Returns:
            A `HeatKernelSteinDiscrepancy` regularizer.
        """
        kernel = HeatKernel(
            in_features, default(temperature, 4.0 / in_features), lmax, grid_size
        )
        return cls(in_features, kernel)

    @override
    def forward(
        self, proj: jt.Float[Tensor, "*leading batch_size in_features"]
    ) -> Tensor:
        proj = F.normalize(proj, dim=-1)
        dim = proj.shape[-1]
        cosine = proj @ proj.transpose(-1, -2)
        cosine_flat = cosine.reshape(*cosine.shape[:-2], -1)
        phi_prime = self._kernel.phi_prime(cosine_flat)
        phi_second = self._kernel.phi_second(cosine_flat)
        stein = 0.5 * (
            (dim - 1) * cosine_flat * phi_prime
            + (cosine_flat.square() - 1) * phi_second
        )
        statistic = stein.mean(dim=-1)
        return (statistic / self._dirac_constant).mean()  # type: ignore
