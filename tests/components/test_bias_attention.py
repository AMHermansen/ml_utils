import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components.attention import BiasAttentionConfig
from ml_utils.components.attention._backends import bias_flash_attention
from ml_utils.components.attention._backends import (
    math_bias_attention as _ref_attention,
)
from ml_utils.components.attention.self_attention_bias import SelfAttentionBias
from tests.helpers import bool_tensors, float_tensors

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

MASK_SHAPES_KEYS = ["full", "bcast_head", "bcast_batch", "bcast_both", "2d"]
BIAS_SHAPES_KEYS = ["full", "bcast_head", "bcast_batch", "bcast_both"]


def _compute_close_metrics(x, y):
    diff = x - y
    l1 = diff.abs().mean()
    rms = (diff.pow(2).mean()).sqrt()
    denom = (x.pow(2).mean()).sqrt() + 1e-8
    rel_rms = rms / denom
    cos_sim = (x * y).sum() / (x.norm() * y.norm() + 1e-8)
    return cos_sim, l1, rel_rms, rms


def _assert_close_metrics(
    x, y, l1_tol=5e-2, rms_tol=5e-2, rel_rms_tol=5e-2, cos_tol=1e-3
):
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    cos_sim, l1, rel_rms, rms = _compute_close_metrics(x, y)
    if x.norm() < 1e-6 or y.norm() < 1e-6:
        cos_sim = 1  # avoid instability around 0

    assert l1 < l1_tol, f"L1 too large: {l1}"
    assert rms < rms_tol, f"RMS too large: {rms}"
    assert rel_rms < rel_rms_tol, f"Rel RMS too large: {rel_rms}"
    assert cos_sim > (1 - cos_tol), f"Cosine similarity too low: {cos_sim}"


def _generate_sample(
    data,
    batch_size,
    num_heads,
    length_q,
    length_k,
    dimension,
    use_mask,
    shape,
    use_bias,
    dtype,
):
    SHAPES = {
        "full": (batch_size, num_heads, length_q, length_k),
        "bcast_head": (batch_size, 1, length_q, length_k),
        "bcast_batch": (1, num_heads, length_q, length_k),
        "bcast_both": (1, 1, length_q, length_k),
    }

    q = (
        data.draw(float_tensors(shape=(batch_size, length_q, num_heads, dimension)))
        .to(dtype=dtype, device=DEVICE)
        .requires_grad_(True)
    )
    k = (
        data.draw(float_tensors(shape=(batch_size, length_k, num_heads, dimension)))
        .to(dtype=dtype, device=DEVICE)
        .requires_grad_(True)
    )
    v = (
        data.draw(float_tensors(shape=(batch_size, length_k, num_heads, dimension)))
        .to(dtype=dtype, device=DEVICE)
        .requires_grad_(True)
    )

    mask = (
        data.draw(bool_tensors(shape=SHAPES[shape])).to(DEVICE) if use_mask else None
    )

    bias = (
        data.draw(float_tensors(shape=SHAPES[shape]))
        .to(dtype=dtype, device=DEVICE)
        .requires_grad_(True)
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


@pytest.mark.slow
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_heads=st.integers(min_value=1, max_value=4),
    length_q=st.integers(min_value=1, max_value=32),
    # length_k=st.integers(min_value=1, max_value=32),
    dimension=st.integers(min_value=4, max_value=6),
    use_mask=st.booleans(),
    shape=st.sampled_from(BIAS_SHAPES_KEYS),
    use_bias=st.booleans(),
    dtype=st.sampled_from(["float16", "bfloat16"]),
    data=st.data(),
)
@settings(deadline=None, max_examples=10)
def test_bias_flash_attention(
    batch_size,
    num_heads,
    length_q,
    # length_k,
    dimension,
    use_mask,
    shape,
    use_bias,
    dtype,
    data,
):
    length_k = length_q
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for custom flash attention implementation")

    q, k, v, bias, mask = _generate_sample(
        data,
        batch_size=batch_size,
        num_heads=num_heads,
        length_q=length_q,
        length_k=length_k,
        dimension=2**dimension,
        use_mask=use_mask,
        shape=shape,
        use_bias=use_bias,
        dtype=getattr(th, dtype),
    )

    q2, k2, v2, bias2, mask2 = _copy_values(q, k, v, bias, mask)
    out_flash = bias_flash_attention(q2, k2, v2, bias2, mask2)
    out_ref = _ref_attention(q, k, v, bias, mask)

    # TODO: Hypothesis's minimal shrunk counterexample here has `mask` entirely
    # False (fully-masked attention row). Softmax over an all -inf row is
    # mathematically undefined (0/0); the Triton kernel and the math reference
    # apparently resolve that degenerate case differently (cos_sim ~0.03 vs
    # required >0.999 with use_mask=True, use_bias=False, dtype=float16).
    # Needs a decision on the intended behavior for fully-masked rows (NaN vs.
    # zero-fill) and aligning both backends to it - not a data-generation issue.
    # Test correct forward
    _assert_close_metrics(out_flash, out_ref)

    # Test correct backward
    out_flash.sum().backward()
    out_ref.sum().backward()

    _assert_close_metrics(q2.grad, q.grad)
    _assert_close_metrics(k2.grad, k.grad)
    _assert_close_metrics(v2.grad, v.grad)

    if bias is not None:
        _assert_close_metrics(bias2.grad, bias.grad)


@pytest.mark.slow
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=16, max_value=64),
    in_features=st.sampled_from([16, 32]),
    bias_features=st.sampled_from([8, 16]),
    nheads=st.integers(min_value=1, max_value=4),
    # Triton requires head_dim to be a power of 2 and >= 16
    head_dim=st.sampled_from([16, 32, 64]),
    use_mask=st.booleans(),
    dtype=st.sampled_from([th.float16, th.bfloat16]),
    data=st.data(),
)
@settings(deadline=None, max_examples=10)
def test_bias_attention_module(
    batch_size,
    seq_len,
    in_features,
    bias_features,
    nheads,
    head_dim,
    use_mask,
    dtype,
    data,
):
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for custom flash attention implementation")

    x = data.draw(float_tensors(shape=(batch_size, seq_len, in_features))).to(
        dtype=dtype, device=DEVICE
    )
    bias = data.draw(
        float_tensors(shape=(batch_size, seq_len, seq_len, bias_features))
    ).to(dtype=dtype, device=DEVICE)
    mask = (
        data.draw(bool_tensors(shape=(batch_size, seq_len))).to(DEVICE)
        if use_mask
        else None
    )

    config = BiasAttentionConfig(
        nheads=nheads,
        head_dim=head_dim,
        bias_attention_mode="math",
    )

    module_math = (
        SelfAttentionBias(
            in_features=in_features, bias_features=bias_features, config=config
        )
        .to(DEVICE)
        .to(dtype)
    )
    module_triton = (
        SelfAttentionBias(
            in_features=in_features, bias_features=bias_features, config=config
        )
        .to(DEVICE)
        .to(dtype)
    )

    module_triton.load_state_dict(module_math.state_dict())
    module_triton.attention_bias_mode = "triton"

    out_math = module_math(x, bias, mask)
    out_triton = module_triton(x, bias, mask)
    assert out_math.shape == out_triton.shape
    _assert_close_metrics(out_triton, out_math)
    out_math.sum().backward()
    out_triton.sum().backward()

    for (name_math, param_math), (name_triton, param_triton) in zip(
        module_math.named_parameters(), module_triton.named_parameters()
    ):
        assert name_math == name_triton, "Module parameter structures do not match."

        if param_math.grad is not None and param_triton.grad is not None:
            _assert_close_metrics(
                param_triton.grad, param_math.grad, l1_tol=5e-2, rms_tol=5e-2
            )
        else:
            assert param_math.grad is None and param_triton.grad is None, (
                f"Gradient missing in one backend for parameter: {name_math}"
            )
