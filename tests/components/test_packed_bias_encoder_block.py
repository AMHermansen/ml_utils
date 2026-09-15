import pytest
import torch as th

from ml_utils.components.attention import pack_bias_matrix
from ml_utils.components.transformer import (
    BiasTransformerEncoderBlock,
    BiasTransformerEncoderBlockConfig,
    PackedBiasTransformerEncoderBlockConfig,
    PackedBiasTransformerEncoderBlockDense,
    PackedBiasTransformerEncoderBlockFull,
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


def _packed_inputs(
    in_features: int = 32, bias_features: int = 4, seq_lens: tuple[int, ...] = (5, 7, 3)
):
    batch_size, max_seqlen = len(seq_lens), max(seq_lens)
    mask = th.zeros(batch_size, max_seqlen, dtype=th.bool, device=DEVICE)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True
    x_dense = th.randn(batch_size, max_seqlen, in_features, device=DEVICE)
    bias_dense = th.randn(
        batch_size, max_seqlen, max_seqlen, bias_features, device=DEVICE
    )
    cu_seqlens, x_packed = pack_tensor(mask, x_dense)
    return mask, x_dense, bias_dense, cu_seqlens, x_packed, max_seqlen


def test_packed_bias_encoder_block_dense_forward_shape():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features = 32, 4
    _, _, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    block = PackedBiasTransformerEncoderBlockDense(
        in_features, bias_features, PackedBiasTransformerEncoderBlockConfig()
    ).to(DEVICE)

    out = block(x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen)

    assert out.shape == x_packed.shape


def test_packed_bias_encoder_block_full_forward_shape():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features = 32, 4
    _, _, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    packed_bias = pack_bias_matrix(bias_dense, cu_seqlens)
    block = PackedBiasTransformerEncoderBlockFull(
        in_features, bias_features, PackedBiasTransformerEncoderBlockConfig()
    ).to(DEVICE)

    out = block(x_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen)

    assert out.shape == x_packed.shape


def test_packed_bias_encoder_block_context_round_trip():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features, context_dim = 32, 4, 16
    _, _, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    block_with_context = PackedBiasTransformerEncoderBlockDense(
        in_features,
        bias_features,
        PackedBiasTransformerEncoderBlockConfig(),
        context_dim=context_dim,
    ).to(DEVICE)
    block_without_context = PackedBiasTransformerEncoderBlockDense(
        in_features, bias_features, PackedBiasTransformerEncoderBlockConfig()
    ).to(DEVICE)
    context = th.randn(len(cu_seqlens) - 1, context_dim, device=DEVICE)

    out_with_context = block_with_context(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen, context=context
    )
    out_without_context = block_without_context(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen
    )

    assert out_with_context.shape == out_without_context.shape


def test_packed_bias_encoder_block_context_mismatch_raises():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features = 32, 4
    _, _, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    block = PackedBiasTransformerEncoderBlockDense(
        in_features, bias_features, PackedBiasTransformerEncoderBlockConfig()
    ).to(DEVICE)
    context = th.randn(len(cu_seqlens) - 1, 16, device=DEVICE)

    with pytest.raises(ValueError, match="Context dimension mismatch"):
        block(x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen, context=context)


def test_packed_bias_encoder_block_dense_from_dense_module_round_trips():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features = 32, 4
    mask, x_dense, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    dense_block = BiasTransformerEncoderBlock(
        in_features, bias_features, BiasTransformerEncoderBlockConfig()
    ).to(DEVICE)

    packed_block = PackedBiasTransformerEncoderBlockDense.from_dense_module(dense_block)

    out_dense = dense_block(x_dense, bias_dense, mask=mask)
    out_packed = packed_block(x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen)
    _, out_dense_packed = pack_tensor(mask, out_dense)
    assert _cosine_similarity(out_packed, out_dense_packed) > 0.99

    # Round trip back to BiasTransformerEncoderBlock.
    dense_again = packed_block.to_dense_module()
    out_dense_again = dense_again(x_dense, bias_dense, mask=mask)
    assert th.allclose(out_dense, out_dense_again, atol=1e-4)


def test_packed_bias_encoder_block_full_from_equivalent_module_matches_dense_variant():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features = 32, 4
    _, _, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    packed_bias = pack_bias_matrix(bias_dense, cu_seqlens)
    dense_variant = PackedBiasTransformerEncoderBlockDense(
        in_features, bias_features, PackedBiasTransformerEncoderBlockConfig()
    ).to(DEVICE)

    full_variant = PackedBiasTransformerEncoderBlockFull.from_equivalent_module(
        dense_variant
    )

    out_dense_variant = dense_variant(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen
    )
    out_full_variant = full_variant(
        x_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen
    )
    assert _cosine_similarity(out_dense_variant, out_full_variant) > 0.99

    # Round trip back to PackedBiasTransformerEncoderBlockDense.
    dense_variant_again = PackedBiasTransformerEncoderBlockDense.from_equivalent_module(
        full_variant
    )
    out_dense_variant_again = dense_variant_again(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen
    )
    assert _cosine_similarity(out_dense_variant, out_dense_variant_again) > 0.99


def test_packed_bias_encoder_block_context_conversion_round_trips():
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")
    in_features, bias_features, context_dim = 32, 4, 16
    mask, x_dense, bias_dense, cu_seqlens, x_packed, max_seqlen = _packed_inputs(
        in_features, bias_features
    )
    context_dense = th.randn(mask.shape[0], context_dim, device=DEVICE)
    dense_block = BiasTransformerEncoderBlock(
        in_features,
        bias_features,
        BiasTransformerEncoderBlockConfig(),
        context_dim=context_dim,
    ).to(DEVICE)

    packed_block = PackedBiasTransformerEncoderBlockDense.from_dense_module(dense_block)
    assert packed_block.using_context

    out_dense = dense_block(x_dense, bias_dense, mask=mask, context=context_dense)
    out_packed = packed_block(
        x_packed, cu_seqlens, bias_dense, max_seqlen=max_seqlen, context=context_dense
    )
    _, out_dense_packed = pack_tensor(mask, out_dense)
    assert _cosine_similarity(out_packed, out_dense_packed) > 0.99


def test_packed_bias_encoder_block_from_dense_module_rejects_wrong_type():
    with pytest.raises(TypeError):
        PackedBiasTransformerEncoderBlockDense.from_dense_module(
            PackedBiasTransformerEncoderBlockDense(  # type: ignore[arg-type]
                16, 4, PackedBiasTransformerEncoderBlockConfig()
            )
        )


def test_packed_bias_encoder_block_dense_from_equivalent_module_rejects_wrong_type():
    packed_dense = PackedBiasTransformerEncoderBlockDense(
        16, 4, PackedBiasTransformerEncoderBlockConfig()
    )
    with pytest.raises(TypeError):
        PackedBiasTransformerEncoderBlockDense.from_equivalent_module(  # type: ignore[arg-type]
            packed_dense
        )
