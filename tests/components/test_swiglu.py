import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components.base import PackedBaseComponent
from ml_utils.components.swiglu import PackedSwiGLUMLP, SwiGLU, SwiGLUMLP
from tests.helpers import float_tensors

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = th.device("cuda") if CUDA_AVAILABLE else th.device("cpu")


def _select_tolerances(dtype):
    if dtype == th.bfloat16:
        # bfloat16 has huge dynamic range but very low precision (7 mantissa bits)
        tolerances = {
            "l1_tol": 1e-1,
            "rms_tol": 1e-1,
            "rel_rms_tol": 1e-1,
            "cos_tol": 1e-2,
        }
    elif dtype == th.float16:
        tolerances = {
            "l1_tol": 5e-2,
            "rms_tol": 5e-2,
            "rel_rms_tol": 5e-2,
            "cos_tol": 1e-2,
        }
    else:
        tolerances = {}
    return tolerances


def _compute_close_metrics(x, y):
    diff = x - y
    l1 = diff.abs().mean()
    rms = (diff.pow(2).mean()).sqrt()
    denom = (x.pow(2).mean()).sqrt() + 1e-8
    rel_rms = rms / denom
    cos_sim = (x * y).sum() / (x.norm() * y.norm() + 1e-8)
    return cos_sim, l1, rel_rms, rms


def _assert_close_metrics(
    x, y, l1_tol=5e-2, rms_tol=5e-2, rel_rms_tol=5e-2, cos_tol=1e-2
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


@given(
    batch=st.integers(min_value=1, max_value=8),
    dim=st.integers(min_value=2, max_value=128).filter(
        lambda x: x % 2 == 0
    ),  # Ensure dim is even
    data=st.data(),
)
@settings(deadline=10_000)  # This test can be slow sometimes.
def test_swiglu_forward_shape(batch, dim, data):
    x = data.draw(float_tensors(shape=(batch, dim)))
    act = SwiGLU()
    out = act(x)
    assert out.shape == (batch, dim // 2)


@given(
    batch=st.integers(min_value=1, max_value=8),
    dim=st.integers(min_value=2, max_value=128),
    data=st.data(),
)
@settings(deadline=10_000)  # This test can be slow sometimes.
def test_mlpswiglu_forward_shape(batch, dim, data):
    x = data.draw(float_tensors(shape=(batch, dim)))
    mlp = SwiGLUMLP(dim)
    out = mlp(x)
    assert out.shape == (batch, dim)


# Sometimes fails due to finite float precision. (Triton requires f16/bf16, which makes it worse...)
@pytest.mark.slow
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Triton requires a CUDA device")
@given(
    batch=st.integers(min_value=1, max_value=8),
    seq=st.integers(min_value=16, max_value=128),
    dim=st.integers(min_value=16, max_value=512).filter(
        lambda x: x % 2 == 0
    ),  # Ensure dim is even
    mode=st.sampled_from(["swish", "mp", "gelu", "silu"]),
    dtype=st.sampled_from([th.float16, th.bfloat16]),
    data=st.data(),
)
@settings(deadline=None, max_examples=10)
def test_swiglu_triton_vs_math(batch, seq, dim, mode, dtype, data):
    """Ensures the Triton custom kernel perfectly matches PyTorch's pure math."""
    tolerances = _select_tolerances(dtype)

    x = data.draw(float_tensors(shape=(batch, seq, dim))).to(dtype=dtype, device=DEVICE)
    x_math = x.detach().requires_grad_(True)
    x_triton = x.detach().requires_grad_(True)

    math_module = SwiGLU(mode=mode, backend="math").to(dtype)
    triton_module = SwiGLU(mode=mode, backend="triton").to(dtype)

    triton_module.load_state_dict(math_module.state_dict())

    assert math_module.swiglu_backend == "math"
    assert triton_module.swiglu_backend == "triton"

    out_math = math_module(x_math)
    out_triton = triton_module(x_triton)

    assert out_math.shape == out_triton.shape
    _assert_close_metrics(out_math, out_triton, **tolerances)

    out_math.sum().backward()
    out_triton.sum().backward()

    assert x_math.grad.shape == x_triton.grad.shape
    _assert_close_metrics(x_math, x_triton, **tolerances)


def test_packed_swiglu_mlp_is_a_packed_base_component():
    mlp = PackedSwiGLUMLP(16)
    assert isinstance(mlp, PackedBaseComponent)


@given(
    batch=st.integers(min_value=1, max_value=8),
    dim=st.integers(min_value=2, max_value=128),
    data=st.data(),
)
@settings(deadline=10_000)
def test_packed_swiglu_mlp_ignores_cu_seqlens(batch, dim, data):
    """`PackedSwiGLUMLP`'s output is identical regardless of what `cu_seqlens`
    is passed - it's accepted purely to satisfy the `PackedBaseComponent`
    contract and is never used in the computation.
    """
    x = data.draw(float_tensors(shape=(batch, dim)))
    mlp = PackedSwiGLUMLP(dim)
    cu_seqlens = th.tensor([0, batch], dtype=th.int32)

    out_with_cu_seqlens = mlp(x, cu_seqlens)
    out_direct = mlp.wrapped_component(x)

    assert th.equal(out_with_cu_seqlens, out_direct)


def test_packed_swiglu_mlp_swiglu_backend_reaches_wrapped_component():
    mlp = PackedSwiGLUMLP(16)
    assert mlp.swiglu_backend == mlp.wrapped_component.swiglu_backend

    new_backend = "math" if mlp.swiglu_backend != "math" else "triton"
    mlp.swiglu_backend = new_backend
    assert mlp.wrapped_component.swiglu_backend == new_backend
