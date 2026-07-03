import hypothesis.strategies as st
import pytest
import torch as th
from hypothesis import given, settings
from torch import Tensor

from ml_utils.components import ClassAttentionPooling, TransformerEncoderBlockConfig
from ml_utils.components.attention import SelfAttentionConfig


# Strategies for generating valid inputs
@st.composite
def model_configs(draw):
    dimension_multiple_base = 16
    nheads = draw(st.integers(min_value=1, max_value=8))
    in_features = draw(st.integers(min_value=1, max_value=4))
    out_features = draw(st.integers(min_value=1, max_value=4))
    latent_dim = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=4)))
    context_dim = draw(st.integers(min_value=0, max_value=4))
    num_layers = draw(st.integers(min_value=1, max_value=2))
    return (
        dimension_multiple_base * in_features * nheads,
        dimension_multiple_base * out_features * nheads,
        dimension_multiple_base * latent_dim * nheads if latent_dim is not None else None,
        context_dim * dimension_multiple_base,
        num_layers,
        nheads,
    )


@st.composite
def packed_sequences_strategy(draw, batch_size: int, max_seqlen: int, in_features: int):
    # All randomness goes through Hypothesis draw — fully reproducible
    seq_lens = draw(
        st.lists(
            st.integers(min_value=1, max_value=max_seqlen),
            min_size=batch_size,
            max_size=batch_size,
        )
    )
    cu_seqlens = [0]
    for l in seq_lens:
        cu_seqlens.append(cu_seqlens[-1] + l)
    total_seq_len = cu_seqlens[-1]
    x = th.randn(total_seq_len, in_features)
    return x, th.tensor(cu_seqlens, dtype=th.int32)


@st.composite
def get_test_inputs(draw):
    model_config = draw(model_configs())
    in_features = model_config[0]
    batch_size = draw(st.integers(min_value=1, max_value=8))
    max_seqlen = draw(st.integers(min_value=4, max_value=32))
    # All randomness controlled by Hypothesis
    seq_lens = draw(
        st.lists(
            st.integers(min_value=1, max_value=max_seqlen),
            min_size=batch_size,
            max_size=batch_size,
        )
    )
    cu_seqlens = [0]
    for l in seq_lens:
        cu_seqlens.append(cu_seqlens[-1] + l)

    x = th.randn(cu_seqlens[-1], in_features)
    cu_seqlens_t = th.tensor(cu_seqlens, dtype=th.int32)
    return model_config, batch_size, x, cu_seqlens_t


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires cuda")
@given(
    inputs=get_test_inputs(),
    pooling_type=st.one_of(st.none(), st.sampled_from(["mean", "sum", "both"])),
)
@settings(max_examples=10, deadline=None)
def test_class_attention_pooling_shapes(inputs, pooling_type):
    device = th.device("cuda")
    model_config, batch_size, x, cu_seqlens = inputs
    in_features, out_features, latent_dim, context_dim, num_layers, nheads = model_config

    if latent_dim is not None and latent_dim < out_features:
        return

    model = ClassAttentionPooling(
        in_features=in_features,
        out_features=out_features,
        latent_dim=latent_dim,
        context_dim=context_dim,
        num_layers=num_layers,
        block_config=TransformerEncoderBlockConfig(
            attention_config=SelfAttentionConfig(nheads=nheads)
        ),
        pooling_type=pooling_type,
    ).to(device)
    x = x.to(device)
    cu_seqlens = cu_seqlens.to(device)

    context = None
    if context_dim > 0:
        context = th.randn(batch_size, context_dim, device=device)

    output = model(x, cu_seqlens, context=context)

    assert output.shape == (batch_size, out_features)
    assert isinstance(output, Tensor)
