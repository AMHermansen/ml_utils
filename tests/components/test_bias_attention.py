import math

import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components.attention._backends import bias_flash_attention

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
MASK_SHAPES_KEYS = ["full", "bcast_head", "bcast_batch", "bcast_both", "2d"]


def _ref_attention(q, k, v, bias=None, mask=None, sm_scale=None):
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    scores = th.einsum("bhid,bhjd->bhij", q.float(), k.float()) * sm_scale
    if bias is not None:
        scores = scores + bias.float()
    if mask is not None:
        scores = scores.masked_fill(~mask.bool(), float("-inf"))
    # Rows that are fully masked produce nan from softmax; map them to 0.
    attn = th.softmax(scores, dim=-1).nan_to_num(0.0)
    return th.einsum("bhij,bhjd->bhid", attn, v.float()).to(q.dtype)


def _generate_sample(
    batch_size,
    num_heads,
    length_q,
    length_k,
    dimension,
    use_mask,
    mask_shape,
    use_bias,
    dtype,
):
    MASK_SHAPES = {
        "full": (batch_size, num_heads, length_q, length_k),
        "bcast_head": (batch_size, 1, length_q, length_k),
        "bcast_batch": (1, num_heads, length_q, length_k),
        "bcast_both": (1, 1, length_q, length_k),
        "2d": (length_q, length_k),
    }
    q = th.randn(
        batch_size,
        num_heads,
        length_q,
        dimension,
        dtype=dtype,
        requires_grad=True,
        device=DEVICE,
    )
    k = th.randn(
        batch_size,
        num_heads,
        length_k,
        dimension,
        dtype=dtype,
        requires_grad=True,
        device=DEVICE,
    )
    v = th.randn(
        batch_size,
        num_heads,
        length_k,
        dimension,
        dtype=dtype,
        requires_grad=True,
        device=DEVICE,
    )

    mask = (
        th.randint(0, 2, MASK_SHAPES[mask_shape], device=DEVICE).bool()
        if use_mask
        else None
    )
    bias = (
        th.randn(
            batch_size,
            num_heads,
            length_q,
            length_k,
            dtype=dtype,
            requires_grad=True,
            device=DEVICE,
        )
        if use_bias
        else None
    )
    return q, k, v, bias, mask


def _copy_values(
    q,
    k,
    v,
    bias,
    mask,
):
    return (
        q.detach().requires_grad_(True),
        k.detach().requires_grad_(True),
        v.detach().requires_grad_(True),
        bias.detach().requires_grad_(True) if bias is not None else None,
        mask.detach() if mask is not None else None,
    )


@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_heads=st.integers(min_value=1, max_value=4),
    length_q=st.integers(min_value=1, max_value=32),
    length_k=st.integers(min_value=1, max_value=32),
    dimension=st.integers(min_value=4, max_value=6),
    use_mask=st.booleans(),
    mask_shape=st.sampled_from(MASK_SHAPES_KEYS),
    use_bias=st.booleans(),
    dtype=st.sampled_from(["float16", "bfloat16"]),
)
@settings(deadline=None, max_examples=10)
def test_bias_flash_attention(
    batch_size,
    num_heads,
    length_q,
    length_k,
    dimension,
    use_mask,
    mask_shape,
    use_bias,
    dtype,
):
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for custom flash attention implementation")
    q, k, v, bias, mask = _generate_sample(
        batch_size=batch_size,
        num_heads=num_heads,
        length_q=length_q,
        length_k=length_k,
        dimension=2**dimension,
        use_mask=use_mask,
        mask_shape=mask_shape,
        use_bias=use_bias,
        dtype=getattr(th, dtype),
    )
    q2, k2, v2, bias2, mask2 = _copy_values(q, k, v, bias, mask)
    out_flash = bias_flash_attention(q2, k2, v2, bias2, mask2)
    out_ref = _ref_attention(q, k, v, bias, mask)

    # Test correct forward
    th.testing.assert_close(out_flash, out_ref, atol=1e-2, rtol=1.0)

    # Test correct backward
    out_flash.sum().backward()
    out_ref.sum().backward()

    th.testing.assert_close(q2.grad, q.grad, atol=1e-2, rtol=1.0)
    th.testing.assert_close(k2.grad, k.grad, atol=1e-2, rtol=1.0)
    th.testing.assert_close(v2.grad, v.grad, atol=1e-2, rtol=1.0)

    if bias is not None:
        th.testing.assert_close(bias2.grad, bias.grad, atol=1e-2, rtol=1.0)
