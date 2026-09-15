import pytest
import torch as th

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

th.manual_seed(0)


def _cosine_similarity(x: th.Tensor, y: th.Tensor) -> th.Tensor:
    """Scale-independent similarity between two tensors, flattened."""
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    return (x * y).sum() / (x.norm() * y.norm() + 1e-8)


def test_packed_self_attention_bias_dense_matches_dense_module() -> None:
    """PackedSelfAttentionBiasDense agrees with SelfAttentionBias given equal
    weights.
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
    packed_module = PackedSelfAttentionBiasDense(
        in_features,
        bias_features,
        PackedBiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE, dtype)
    packed_module.load_state_dict(dense_module.state_dict())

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


def test_packed_self_attention_bias_full_matches_dense_module() -> None:
    """PackedSelfAttentionBiasFull agrees with SelfAttentionBias given equal weights."""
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
    packed_module = PackedSelfAttentionBiasFull(
        in_features,
        bias_features,
        PackedBiasAttentionConfig(nheads=nheads, head_dim=head_dim),
    ).to(DEVICE, dtype)
    packed_module.load_state_dict(dense_module.state_dict())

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
    out_packed = packed_module(
        x_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen
    )

    _, out_dense_packed = pack_tensor(mask, out_dense)
    assert _cosine_similarity(out_packed, out_dense_packed) > 0.99
