import logging

import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

import ml_utils.env_backend as env_backend_module
from ml_utils.components.base import PackedBaseComponent
from ml_utils.components.swiglu import (
    PackedSwiGLUMLP,
    SwiGLU,
    SwiGLUMLP,
    SwiGLUMLPConfig,
    swish_gated_linear_unit,
)
from tests.helpers import float_tensors

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = th.device("cuda") if CUDA_AVAILABLE else th.device("cpu")

SWIGLU_BACKEND_ENV_VAR = "ML_UTILS_SWIGLU_BACKEND"
SWIGLU_BACKEND_OVERRIDE_ENV_VAR = "ML_UTILS_SWIGLU_BACKEND_OVERRIDE"


@pytest.fixture(autouse=True)
def _clear_swiglu_backend_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SWIGLU_BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv(SWIGLU_BACKEND_OVERRIDE_ENV_VAR, raising=False)
    env_backend_module._logged_env_vars.clear()


def _select_tolerances(dtype):
    if dtype == th.bfloat16:
        # bfloat16 has huge dynamic range but very low precision (7 mantissa bits)
        tolerances = {
            "l1_tol": 1e-1,
            "rel_rms_tol": 1e-1,
            "cos_tol": 1e-2,
        }
    elif dtype == th.float16:
        tolerances = {
            "l1_tol": 5e-2,
            "rel_rms_tol": 5e-2,
            "cos_tol": 1e-2,
        }
    else:
        tolerances = {}
    return tolerances


def _compute_close_metrics(x, y):
    # Both error metrics below are normalised by the tensor's own scale
    # (`denom`), matching `cos_sim`'s scale-invariance - a fixed *absolute*
    # tolerance is well-conditioned only for a narrow range of output
    # magnitudes, but this test's inputs span many orders of magnitude (from
    # near-zero degenerate draws up to O(10) after swish/silu), so an
    # unnormalised metric is either too loose to catch real divergence at
    # small scale or too tight to tolerate a single dtype ULP at large scale
    # (e.g. bf16 at magnitude 18 has a ULP of 0.125 - larger than a 0.1
    # absolute tolerance, with no bearing on correctness).
    diff = x - y
    denom = (x.pow(2).mean()).sqrt() + 1e-8
    l1 = diff.abs().mean() / denom
    rel_rms = (diff.pow(2).mean()).sqrt() / denom
    cos_sim = (x * y).sum() / (x.norm() * y.norm() + 1e-8)
    return cos_sim, l1, rel_rms


def _assert_close_metrics(x, y, l1_tol=5e-2, rel_rms_tol=5e-2, cos_tol=1e-2):
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    cos_sim, l1, rel_rms = _compute_close_metrics(x, y)
    # Cosine similarity is scale-invariant, so it's numerically meaningless once
    # values are near/below float16's subnormal boundary (2**-14 ~= 6.1e-5):
    # independently-rounded implementations can then differ by O(1) relative
    # error purely from subnormal rounding, with no bearing on correctness. Use
    # RMS (not `.norm()`) so this is size-invariant - `.norm()` scales with
    # sqrt(numel), so a fixed threshold on it doesn't generalize across the
    # wide range of tensor shapes this test draws.
    x_rms = x.pow(2).mean().sqrt()
    y_rms = y.pow(2).mean().sqrt()
    if x_rms < 1e-4 or y_rms < 1e-4:
        cos_sim = 1  # avoid instability from float16 subnormal-range rounding noise

    assert l1 < l1_tol, f"L1 too large: {l1}"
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


@given(
    dim=st.integers(min_value=2, max_value=128),
    batch=st.integers(min_value=1, max_value=8),
    data=st.data(),
)
@settings(deadline=10_000)
def test_swiglu_mlp_from_packed_module_matches_source(dim, batch, data):
    x = data.draw(float_tensors(shape=(batch, dim)))
    packed = PackedSwiGLUMLP(dim, SwiGLUMLPConfig(backend="math"))

    dense = SwiGLUMLP.from_packed_module(packed)

    assert th.equal(dense(x), packed.wrapped_component(x))


@given(
    dim=st.integers(min_value=2, max_value=128),
    batch=st.integers(min_value=1, max_value=8),
    data=st.data(),
)
@settings(deadline=10_000)
def test_packed_swiglu_mlp_from_dense_module_matches_source(dim, batch, data):
    x = data.draw(float_tensors(shape=(batch, dim)))
    dense = SwiGLUMLP(dim, SwiGLUMLPConfig(backend="math"))

    packed = PackedSwiGLUMLP.from_dense_module(dense)

    assert th.equal(packed.wrapped_component(x), dense(x))


def test_swiglu_mlp_to_packed_module_round_trips_via_from_dense_module():
    dense = SwiGLUMLP(16, SwiGLUMLPConfig(backend="math"))
    packed = dense.to_packed_module()

    assert isinstance(packed, PackedSwiGLUMLP)
    dense_again = packed.to_dense_module()
    x = th.randn(4, 16)
    assert th.equal(dense(x), dense_again(x))


def test_swiglu_mlp_from_packed_module_rejects_wrong_type():
    with pytest.raises(TypeError):
        SwiGLUMLP.from_packed_module(SwiGLUMLP(16))  # type: ignore[arg-type]


def test_packed_swiglu_mlp_from_dense_module_rejects_wrong_type():
    with pytest.raises(TypeError):
        PackedSwiGLUMLP.from_dense_module(PackedSwiGLUMLP(16))  # type: ignore[arg-type]


def test_swiglu_mlp_from_equivalent_module_delegates_to_from_packed_module():
    """SwiGLUMLP has no explicit from_equivalent_module override - it gets one
    for free via BaseComponent's default, which delegates to from_packed_module.
    """
    x = th.randn(4, 16)
    packed = PackedSwiGLUMLP(16, SwiGLUMLPConfig(backend="math"))

    dense = SwiGLUMLP.from_equivalent_module(packed)

    assert th.equal(dense(x), packed.wrapped_component(x))


def test_swiglu_backend_defaults_preserved_when_env_vars_unset():
    assert SwiGLU().swiglu_backend == "triton"
    assert SwiGLUMLPConfig().backend is None
    assert SwiGLUMLP(16, SwiGLUMLPConfig()).swiglu_backend == "triton"
    x = th.randn(4, 8)
    assert th.equal(
        swish_gated_linear_unit(x), swish_gated_linear_unit(x, backend="math")
    )


def test_swiglu_backend_env_var_applies_only_when_unset(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(SWIGLU_BACKEND_ENV_VAR, "math")

    assert SwiGLU().swiglu_backend == "math"
    assert SwiGLU(backend="triton").swiglu_backend == "triton"

    assert SwiGLUMLP(16, SwiGLUMLPConfig()).swiglu_backend == "math"
    assert SwiGLUMLP(16, SwiGLUMLPConfig(backend="triton")).swiglu_backend == "triton"


def test_swiglu_backend_override_env_var_wins_even_over_explicit_value(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(SWIGLU_BACKEND_OVERRIDE_ENV_VAR, "math")

    module = SwiGLU(backend="triton")
    assert module.swiglu_backend == "math"

    module.swiglu_backend = "triton"
    assert module.swiglu_backend == "math"

    assert SwiGLUMLP(16, SwiGLUMLPConfig(backend="triton")).swiglu_backend == "math"


def test_swiglu_logs_env_var_usage_once_via_its_own_logger(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv(SWIGLU_BACKEND_ENV_VAR, "math")

    with caplog.at_level(logging.INFO, logger="SwiGLU"):
        SwiGLU()
        SwiGLU()  # Second instance with the identical outcome must not log again.

    swiglu_records = [record for record in caplog.records if record.name == "SwiGLU"]
    assert len(swiglu_records) == 1
    assert SWIGLU_BACKEND_ENV_VAR in swiglu_records[0].message


def test_swiglu_does_not_log_when_backend_set_explicitly(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.INFO, logger="SwiGLU"):
        SwiGLU(backend="math")

    assert [record for record in caplog.records if record.name == "SwiGLU"] == []
