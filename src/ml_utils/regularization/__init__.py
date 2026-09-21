"""Distribution regularization for anti-collapse SSL training.

`DistributionRegularizer` is the shared interface; `SlicedEppsPulley`
(LeJEPA SIGReg, arxiv 2511.08544), `KernelSteinDiscrepancy` (KerJEPA,
arxiv 2512.19605), and `HeatKernelSteinDiscrepancy` (SphereJEPA) are its
implementations. All are constructed via their `construct_*` classmethods
(`SlicedEppsPulley.construct_sigreg`/`construct_laplace_sigreg`/
`construct_hypersphere_sigreg`, `KernelSteinDiscrepancy.construct_ksd`,
`HeatKernelSteinDiscrepancy.construct_heat_ksd`) rather than directly.
"""

from ml_utils.regularization.base import DistributionRegularizer
from ml_utils.regularization.heat_kernel_stein_discrepancy import (
    HeatKernel,
    HeatKernelSteinDiscrepancy,
)
from ml_utils.regularization.kernel_stein_discrepancy import (
    GaussianKernel,
    InverseMultiquadricKernel,
    KernelSteinDiscrepancy,
    gaussian_score,
    laplace_score,
)
from ml_utils.regularization.sliced_epps_pulley import SlicedEppsPulley

__all__ = [
    "DistributionRegularizer",
    "GaussianKernel",
    "HeatKernel",
    "HeatKernelSteinDiscrepancy",
    "InverseMultiquadricKernel",
    "KernelSteinDiscrepancy",
    "SlicedEppsPulley",
    "gaussian_score",
    "laplace_score",
]
