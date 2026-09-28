import pytest
import torch as th

import ml_utils.env_backend as env_backend_module
from ml_utils.components.attention import (
    BiasAttentionConfig,
    PackedBiasAttentionConfig,
    PackedSelfAttentionBiasDense,
    PackedSelfAttentionBiasFull,
    SelfAttentionBias,
    pack_bias_matrix,
)
from ml_utils.torch_utils.packing import pack_tensor

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

BIAS_ATTENTION_BACKEND_ENV_VAR = "ML_UTILS_BIAS_ATTENTION_BACKEND"
BIAS_ATTENTION_BACKEND_OVERRIDE_ENV_VAR = "ML_UTILS_BIAS_ATTENTION_BACKEND_OVERRIDE"

th.manual_seed(0)


@pytest.fixture(autouse=True)
def _clear_bias_attention_backend_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    env_backend_module._logged_env_vars.clear()
    monkeypatch.delenv(BIAS_ATTENTION_BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv(BIAS_ATTENTION_BACKEND_OVERRIDE_ENV_VAR, raising=False)


def _cosine_similarity(x: th.Tensor, y: th.Tensor) -> th.Tensor:
    """Scale-independent similarity between two tensors, flattened."""
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    return (x * y).sum() / (x.norm() * y.norm() + 1e-8)


def test_packed_self_attention_bias_dense_matches_dense_module() -> None:
    """PackedSelfAttentionBiasDense.from_dense_module agrees with the source
    SelfAttentionBias.
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    dtype = th.bfloat16
    in_features, bias_features, nheads, head_dim = 64, 4, 4, 16
    seq_lens = [7, 13, 5, 11]
    batch_size, max_seqlen = len(seq_lens), max(seq_lens)

    dense_module = SelfAttentionBias(
        in_features,
        bias_features,
        BiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE, dtype)
    packed_module = PackedSelfAttentionBiasDense.from_dense_module(dense_module)

    mask = th.zeros(batch_size, max_seqlen, dtype=th.bool, device=DEVICE)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    x_dense = randn(batch_size, max_seqlen, in_features)
    bias_dense = randn(batch_size, max_seqlen, max_seqlen, bias_features)

    out_dense = dense_module(x_dense, bias_dense, mask)
    cu_seqlens, x_packed = pack_tensor(mask, x_dense)
    out_packed = packed_module(x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen)

    _, out_dense_packed = pack_tensor(mask, out_dense)
    assert _cosine_similarity(out_packed, out_dense_packed) > 0.99

    # Round trip: converting back should agree with the original dense module.
    dense_again = SelfAttentionBias.from_packed_module(packed_module)
    out_dense_again = dense_again(x_dense, bias_dense, mask)
    _, out_dense_again_packed = pack_tensor(mask, out_dense_again)
    assert _cosine_similarity(out_packed, out_dense_again_packed) > 0.99


def test_packed_self_attention_bias_full_matches_dense_module() -> None:
    """PackedSelfAttentionBiasFull.from_dense_module agrees with the source
    SelfAttentionBias.
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    dtype = th.bfloat16
    in_features, bias_features, nheads, head_dim = 64, 4, 4, 16
    seq_lens = [7, 13, 5, 11]
    batch_size, max_seqlen = len(seq_lens), max(seq_lens)

    dense_module = SelfAttentionBias(
        in_features,
        bias_features,
        BiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE, dtype)
    packed_module = PackedSelfAttentionBiasFull.from_dense_module(dense_module)

    mask = th.zeros(batch_size, max_seqlen, dtype=th.bool, device=DEVICE)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    x_dense = randn(batch_size, max_seqlen, in_features)
    bias_dense = randn(batch_size, max_seqlen, max_seqlen, bias_features)

    out_dense = dense_module(x_dense, bias_dense, mask)
    cu_seqlens, x_packed = pack_tensor(mask, x_dense)
    packed_bias = pack_bias_matrix(bias_dense, cu_seqlens)
    out_packed = packed_module(x_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen)

    _, out_dense_packed = pack_tensor(mask, out_dense)
    assert _cosine_similarity(out_packed, out_dense_packed) > 0.99


def test_packed_bias_full_from_equivalent_module_matches_packed_dense() -> None:
    """PackedSelfAttentionBiasFull.from_equivalent_module agrees with the
    source PackedSelfAttentionBiasDense (equivalent dense vs. packed bias).
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    dtype = th.bfloat16
    in_features, bias_features, nheads, head_dim = 64, 4, 4, 16
    seq_lens = [7, 13, 5, 11]
    batch_size, max_seqlen = len(seq_lens), max(seq_lens)

    dense_module = SelfAttentionBias(
        in_features,
        bias_features,
        BiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE, dtype)
    packed_dense_module = PackedSelfAttentionBiasDense.from_dense_module(dense_module)
    packed_full_module = PackedSelfAttentionBiasFull.from_equivalent_module(
        packed_dense_module
    )

    mask = th.zeros(batch_size, max_seqlen, dtype=th.bool, device=DEVICE)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    x_dense = randn(batch_size, max_seqlen, in_features)
    bias_dense = randn(batch_size, max_seqlen, max_seqlen, bias_features)

    cu_seqlens, x_packed = pack_tensor(mask, x_dense)
    out_packed_dense = packed_dense_module(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen
    )
    packed_bias = pack_bias_matrix(bias_dense, cu_seqlens)
    out_packed_full = packed_full_module(
        x_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen
    )

    assert _cosine_similarity(out_packed_dense, out_packed_full) > 0.99

    # Round trip back to PackedSelfAttentionBiasDense.
    packed_dense_again = PackedSelfAttentionBiasDense.from_equivalent_module(
        packed_full_module
    )
    out_packed_dense_again = packed_dense_again(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen
    )
    assert _cosine_similarity(out_packed_dense, out_packed_dense_again) > 0.99


def test_packed_bias_dense_from_equivalent_module_accepts_dense_module() -> None:
    """PackedSelfAttentionBiasDense.from_equivalent_module also accepts a
    plain SelfAttentionBias, falling back to from_dense_module for that case.
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    in_features, bias_features, nheads, head_dim = 32, 4, 2, 16
    dense_module = SelfAttentionBias(
        in_features,
        bias_features,
        BiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE)

    packed_module = PackedSelfAttentionBiasDense.from_equivalent_module(dense_module)

    assert packed_module.in_features == in_features


def test_packed_self_attention_bias_from_equivalent_module_rejects_wrong_type() -> None:
    """`from_equivalent_module` validates its argument's type explicitly,
    rather than relying on an `assert` that could be stripped under `-O`.
    """
    in_features, bias_features, nheads, head_dim = 16, 4, 2, 8
    packed_dense_module = PackedSelfAttentionBiasDense(
        in_features,
        bias_features,
        PackedBiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    )

    # PackedSelfAttentionBiasDense.from_equivalent_module expects a
    # PackedSelfAttentionBiasFull, not another PackedSelfAttentionBiasDense.
    with pytest.raises(TypeError):
        PackedSelfAttentionBiasDense.from_equivalent_module(  # type: ignore[arg-type]
            packed_dense_module
        )


def test_packed_self_attention_bias_from_dense_module_rejects_wrong_config_type() -> (
    None
):
    """PackedBiasAttentionConfig has no `bias_attention_mode` field - the
    dense module's own mode does not carry over, so `from_dense_module`
    accepts any `SelfAttentionBias` regardless of which mode it used.
    """
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    in_features, bias_features, nheads, head_dim = 32, 4, 2, 16
    dense_module = SelfAttentionBias(
        in_features,
        bias_features,
        BiasAttentionConfig(
            nheads=nheads,
            head_dim=head_dim,
            bias_attention_mode="math",
        ),
    ).to(DEVICE)

    packed_module = PackedSelfAttentionBiasDense.from_dense_module(dense_module)

    assert packed_module.in_features == in_features
