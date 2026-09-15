import pytest
import torch as th

from ml_utils.components.attention import AttentionBiasModeEnum, BiasAttentionConfig
from ml_utils.components.transformer import (
    BiasTransformerEncoder,
    BiasTransformerEncoderBlock,
    BiasTransformerEncoderBlockConfig,
    BiasTransformerEncoderConfig,
)

th.manual_seed(0)


def _math_block_config() -> BiasTransformerEncoderBlockConfig:
    # math backend runs on CPU; triton (the default) requires CUDA.
    return BiasTransformerEncoderBlockConfig(
        attention_config=BiasAttentionConfig(
            nheads=2, head_dim=8, bias_attention_mode=AttentionBiasModeEnum.math
        )
    )


def _dummy_sample(batch_size: int = 3, seq_len: int = 5, in_features: int = 16):
    x = th.randn(batch_size, seq_len, in_features)
    bias = th.randn(batch_size, seq_len, seq_len, 4)
    mask = th.ones(batch_size, seq_len, dtype=th.bool)
    return x, bias, mask


def test_bias_transformer_encoder_block_context_round_trip():
    in_features = 16
    x, bias, mask = _dummy_sample(in_features=in_features)
    context_dim = 8

    block_with_context = BiasTransformerEncoderBlock(
        in_features, 4, _math_block_config(), context_dim=context_dim
    )
    block_without_context = BiasTransformerEncoderBlock(
        in_features, 4, _math_block_config()
    )
    context = th.randn(x.shape[0], context_dim)

    out_with_context = block_with_context(x, bias, mask=mask, context=context)
    out_without_context = block_without_context(x, bias, mask=mask)
    assert out_with_context.shape == out_without_context.shape


def test_bias_transformer_encoder_block_context_mismatch_raises():
    in_features = 16
    x, bias, mask = _dummy_sample(in_features=in_features)
    block = BiasTransformerEncoderBlock(in_features, 4, _math_block_config())
    context = th.randn(x.shape[0], 8)

    with pytest.raises(ValueError, match="Context dimension mismatch"):
        block(x, bias, mask=mask, context=context)


def test_bias_transformer_encoder_context_round_trip():
    in_features = 16
    x, bias, mask = _dummy_sample(in_features=in_features)
    context_dim = 8
    config = BiasTransformerEncoderConfig(
        num_layers=2, transformer_config=_math_block_config()
    )

    encoder_with_context = BiasTransformerEncoder(
        in_features, 4, config, context_dim=context_dim
    )
    encoder_without_context = BiasTransformerEncoder(in_features, 4, config)
    context = th.randn(x.shape[0], context_dim)

    out_with_context = encoder_with_context(x, bias, mask=mask, context=context)
    out_without_context = encoder_without_context(x, bias, mask=mask)
    assert out_with_context.shape == out_without_context.shape
