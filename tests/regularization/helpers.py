import torch as th
import torch.nn.functional as F


def sample_uniform_sphere(num_samples: int, dim: int) -> th.Tensor:
    """Draw samples uniform on the unit hypersphere `S^{dim-1}`."""
    return F.normalize(th.randn(num_samples, dim), dim=-1)


def sample_isotropic_laplace(num_samples: int, dim: int, scale: float) -> th.Tensor:
    """Draw samples from KerJEPA's `Lap(0, scale*I)` via its radial
    decomposition (`direction ~ Unif(S^{dim-1})`, `radius ~ Gamma(dim, scale)`).
    """
    direction = F.normalize(th.randn(num_samples, dim), dim=-1)
    radius = th.distributions.Gamma(concentration=dim, rate=1.0 / scale).sample((
        num_samples,
    ))
    return direction * radius.unsqueeze(-1)
