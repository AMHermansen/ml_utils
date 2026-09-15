from collections.abc import Callable

import pytest
import torch as th

from ml_utils.components.attention._backends import (
    bias_flash_attention,
    sdpa_bias_attention,
)
from ml_utils.components.attention._backends import (
    math_bias_attention as _ref_attention,
)

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

th.manual_seed(0)


def _cosine_similarity(x: th.Tensor, y: th.Tensor) -> th.Tensor:
    """Scale-independent similarity between two tensors, flattened."""
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    return (x * y).sum() / (x.norm() * y.norm() + 1e-8)


@pytest.mark.parametrize("backend", [bias_flash_attention, sdpa_bias_attention])
@pytest.mark.parametrize("dtype", [th.float16, th.bfloat16])
def test_bias_flash_attention_matches_math_reference(
    backend: Callable[..., th.Tensor], dtype: th.dtype
) -> None:
    """Lenient sanity check that a backend agrees with the math reference.

    Uses a single fixed, well-conditioned random example (not Hypothesis-fuzzed
    degenerate edge cases) with a generous cosine-similarity tolerance. This is a
    smoke test that the implementation is basically correct, not a tight
    numerical certification.
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for custom flash attention implementation")

    batch_size, num_heads, seq_len, head_dim = 2, 3, 17, 32

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    q = randn(batch_size, seq_len, num_heads, head_dim).requires_grad_(True)
    k = randn(batch_size, seq_len, num_heads, head_dim).requires_grad_(True)
    v = randn(batch_size, seq_len, num_heads, head_dim).requires_grad_(True)
    bias = randn(batch_size, num_heads, seq_len, seq_len).requires_grad_(True)

    # Mask out a couple of keys (never a fully-masked row) to exercise masking.
    mask = th.ones(
        batch_size, num_heads, seq_len, seq_len, dtype=th.bool, device=DEVICE
    )
    mask[..., -2:] = False

    def _copy(t: th.Tensor) -> th.Tensor:
        return t.detach().clone().requires_grad_(True)

    q2, k2, v2, bias2 = _copy(q), _copy(k), _copy(v), _copy(bias)

    out_flash = backend(q2, k2, v2, bias2, mask)
    out_ref = _ref_attention(q, k, v, bias, mask)

    assert th.isfinite(out_flash).all()
    assert _cosine_similarity(out_flash, out_ref) > 0.99

    out_flash.sum().backward()
    out_ref.sum().backward()

    for grad_flash, grad_ref in [
        (q2.grad, q.grad),
        (k2.grad, k.grad),
        (v2.grad, v.grad),
        (bias2.grad, bias.grad),
    ]:
        assert grad_flash is not None
        assert grad_ref is not None
        assert _cosine_similarity(grad_flash, grad_ref) > 0.95
