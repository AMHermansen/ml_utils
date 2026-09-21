from collections.abc import Callable

import torch as th

from ml_utils.regularization import (
    GaussianKernel,
    InverseMultiquadricKernel,
    KernelSteinDiscrepancy,
    gaussian_score,
    laplace_score,
)
from tests.regularization.helpers import sample_isotropic_laplace

th.manual_seed(0)


def autograd_grad_x(
    kernel: GaussianKernel | InverseMultiquadricKernel, x: th.Tensor, y: th.Tensor
) -> th.Tensor:
    x = x.clone().requires_grad_(True)
    return th.autograd.grad(kernel(x, y).sum(), x)[0]


def autograd_trace_grad_xy(
    kernel: GaussianKernel | InverseMultiquadricKernel, x: th.Tensor, y: th.Tensor
) -> th.Tensor:
    batch_size, dim = x.shape
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    grad_y = th.autograd.grad(kernel(x, y).sum(), y, create_graph=True)[0]
    trace = th.zeros(batch_size)
    for component in range(dim):
        grad_x_of_grad_y_component = th.autograd.grad(
            grad_y[:, component].sum(), x, retain_graph=True
        )[0]
        trace = trace + grad_x_of_grad_y_component[:, component]
    return trace.detach()


def test_gaussian_kernel_matches_autograd() -> None:
    kernel = GaussianKernel(gamma=0.7)
    x, y = th.randn(16, 5), th.randn(16, 5)
    th.testing.assert_close(kernel.grad_x(x, y), autograd_grad_x(kernel, x, y))
    th.testing.assert_close(
        kernel.trace_grad_xy(x, y),
        autograd_trace_grad_xy(kernel, x, y),
        atol=1e-5,
        rtol=1e-4,
    )


def test_inverse_multiquadric_kernel_matches_autograd() -> None:
    """Guards the corrected trace formula: KerJEPA Table 3's published entry
    is missing a dimension-dependent term.
    """
    kernel = InverseMultiquadricKernel(alpha=0.6, beta=1.3)
    x, y = th.randn(16, 5), th.randn(16, 5)
    th.testing.assert_close(kernel.grad_x(x, y), autograd_grad_x(kernel, x, y))
    th.testing.assert_close(
        kernel.trace_grad_xy(x, y),
        autograd_trace_grad_xy(kernel, x, y),
        atol=1e-5,
        rtol=1e-4,
    )


def test_gaussian_score_matches_autograd_log_density() -> None:
    scale = 1.5
    x = th.randn(16, 4, requires_grad=True)
    log_density = -0.5 * (x / scale).pow(2).sum(dim=-1)
    expected = th.autograd.grad(log_density.sum(), x)[0]
    th.testing.assert_close(gaussian_score(scale=scale)(x), expected)


def test_laplace_score_matches_autograd_log_density() -> None:
    scale = 1.5
    x = th.randn(16, 4, requires_grad=True)
    log_density = -x.norm(dim=-1) / scale
    expected = th.autograd.grad(log_density.sum(), x)[0]
    th.testing.assert_close(laplace_score(scale=scale)(x), expected)


def brute_force_ksd(
    embeddings: th.Tensor,
    score_fn: Callable[[th.Tensor], th.Tensor],
    kernel: GaussianKernel | InverseMultiquadricKernel,
) -> th.Tensor:
    """Direct, unbatched eq. 25/26 reference: nested loop over pairs."""
    batch_size = embeddings.shape[0]
    score = score_fn(embeddings)
    total = th.zeros(())
    for i in range(batch_size):
        for j in range(batch_size):
            if i == j:
                continue
            x, y = embeddings[i], embeddings[j]
            grad_x = kernel.grad_x(x, y)
            grad_y = -grad_x
            total = total + (
                (score[i] @ score[j]) * kernel(x, y)
                + score[i] @ grad_y
                + grad_x @ score[j]
                + kernel.trace_grad_xy(x, y)
            )
    return total / (batch_size * (batch_size - 1))


def test_ksd_brute_force_matches_vectorized_gaussian() -> None:
    kernel = GaussianKernel(gamma=0.5)
    regularizer = KernelSteinDiscrepancy(
        in_features=4, kernel=kernel, score_fn=gaussian_score()
    )
    embeddings = th.randn(12, 4)
    th.testing.assert_close(
        regularizer(embeddings), brute_force_ksd(embeddings, gaussian_score(), kernel)
    )


def test_ksd_brute_force_matches_vectorized_imq_laplace() -> None:
    """Exercises the corrected IMQ trace formula end-to-end, not just in isolation."""
    kernel = InverseMultiquadricKernel(alpha=0.7, beta=1.4)
    regularizer = KernelSteinDiscrepancy(
        in_features=4, kernel=kernel, score_fn=laplace_score(scale=1.2)
    )
    embeddings = sample_isotropic_laplace(12, 4, scale=1.2)
    th.testing.assert_close(
        regularizer(embeddings),
        brute_force_ksd(embeddings, laplace_score(scale=1.2), kernel),
    )


def test_ksd_near_zero_for_on_target_gaussian_batch() -> None:
    regularizer = KernelSteinDiscrepancy.construct_ksd(in_features=8)
    loss = regularizer(th.randn(1024, 8))
    assert loss.item() < 5e-2


def test_ksd_collapsed_batch_scores_higher_than_spread() -> None:
    dim = 8
    regularizer = KernelSteinDiscrepancy.construct_ksd(in_features=dim)
    collapsed = th.ones(256, dim) + th.randn(256, dim) * 1e-4
    spread = th.randn(256, dim)
    assert regularizer(collapsed) > regularizer(spread)


def test_ksd_out_features_is_scalar() -> None:
    regularizer = KernelSteinDiscrepancy.construct_ksd(in_features=8)
    assert regularizer.in_features == 8
    assert regularizer.out_features == 1
