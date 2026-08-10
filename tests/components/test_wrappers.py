from typing import Literal

import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components import (
    BiasTransformerEncoderBlock,
    BiasTransformerEncoderBlockConfig,
    CrossAttentionPoolingBlock,
    CrossAttentionPoolingBlockConfig,
    PackedResidual,
    PackedResidualWithContext,
    Residual,
    ResidualConfig,
    ResidualWithContext,
    SwiGLUMLP,
    TransformerDecoderBlock,
    TransformerDecoderBlockConfig,
    TransformerEncoderBlock,
    TransformerEncoderBlockConfig,
)
from ml_utils.components.attention import (
    BiasAttentionConfig,
    CrossAttentionConfig,
    SelfAttentionConfig,
)
from ml_utils.components.base import PackedBaseComponent
from ml_utils.components.pairformer import PairFormerBlock, PairFormerBlockConfig
from ml_utils.components.wrapper.base import PackedAdapter
from ml_utils.torch_utils.types import CulensTensor, PackedTensor
from tests.helpers import float_tensors

batch_ndims_strategy = st.integers(min_value=1, max_value=3)
batch_size_strategy = st.integers(min_value=1, max_value=8)
feature_dim_strategy = st.integers(min_value=1, max_value=32)
context_dim_strategy = st.integers(min_value=1, max_value=16)


def random_shape_strategy():
    return (
        st.tuples(
            batch_ndims_strategy,
            feature_dim_strategy,
        )
        .flatmap(
            lambda args: st.tuples(
                st.lists(batch_size_strategy, min_size=args[0], max_size=args[0]),
                st.just(args[1]),
            )
        )
        .map(lambda tup: (*tuple(tup[0]), tup[1]))
    )


class _PackedEcho(PackedBaseComponent):
    """Minimal PackedBaseComponent stand-in recording calls, for wrapper tests."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._dim = dim
        self.calls: list[tuple[CulensTensor, tuple, dict]] = []

    @property
    def in_features(self) -> int:
        return self._dim

    @property
    def out_features(self) -> int:
        return self._dim

    def forward(
        self, x: PackedTensor, cu_seqlens: CulensTensor, *args, **kwargs
    ) -> PackedTensor:
        self.calls.append((cu_seqlens, args, kwargs))
        return x


@given(shape=random_shape_strategy(), data=st.data())
@settings(deadline=10000)
def test_residual_forward_shape(shape, data):
    tensor = data.draw(float_tensors(shape=shape))
    dim = shape[-1]
    mlp = SwiGLUMLP(dim)
    wrapper = Residual(mlp)
    out = wrapper(tensor)
    assert out.shape == tensor.shape


@given(
    shape=random_shape_strategy(),
    norm_name=st.sampled_from(["layer", "rms"]),
    data=st.data(),
)
@settings(deadline=10000)
def test_prenorm_residual_forward_shape(
    shape, norm_name: Literal["layer", "rms"], data
):
    tensor = data.draw(float_tensors(shape=shape))
    dim = shape[-1]
    mlp = SwiGLUMLP(dim)
    wrapper = Residual(mlp, ResidualConfig(norm_name=norm_name))
    out = wrapper(tensor)
    assert out.shape == tensor.shape


def test_residual_use_layer_scale_false_has_no_layer_scale_param():
    mlp = SwiGLUMLP(16)
    wrapper = Residual(mlp, ResidualConfig(use_layer_scale=False))
    assert wrapper.layer_scale is None
    assert not wrapper.has_layer_scale


def test_residual_use_layer_scale_true_has_layer_scale_param():
    mlp = SwiGLUMLP(16)
    wrapper = Residual(mlp, ResidualConfig(use_layer_scale=True))
    assert wrapper.layer_scale is not None
    assert wrapper.has_layer_scale


@given(
    shape=random_shape_strategy(),
    context_dim=context_dim_strategy,
    data=st.data(),
)
@settings(deadline=10000)
def test_residual_with_context_forward_shape(shape, context_dim, data):
    tensor = data.draw(float_tensors(shape=shape))
    context = data.draw(float_tensors(shape=(shape[0], context_dim)))
    dim = shape[-1]
    mlp = SwiGLUMLP(dim)
    wrapper = ResidualWithContext(mlp, context_dim=context_dim)
    out = wrapper(tensor, context=context)
    assert out.shape == tensor.shape


def test_residual_layer_scale_does_not_skip_dropout(monkeypatch):
    """Regression test for the early-return bug: with `use_layer_scale=True`,
    dropout must still run instead of being skipped entirely.
    """
    calls = []

    def fake_dropout(x, dropout_rate, training):
        calls.append((dropout_rate, training))
        return x

    monkeypatch.setattr(
        "ml_utils.components.wrapper.residual.maybe_apply_dropout", fake_dropout
    )

    dim = 8
    mlp = SwiGLUMLP(dim)
    config = ResidualConfig(use_layer_scale=True, dropout_rate=0.3)
    wrapper = Residual(mlp, config)
    x = th.randn(4, dim)

    wrapper(x)

    assert calls == [(0.3, wrapper.training)]


def test_packed_residual_layer_scale_does_not_skip_dropout(monkeypatch):
    """Same regression test as above, for `PackedResidual`."""
    calls = []

    def fake_dropout(x, dropout_rate, training):
        calls.append((dropout_rate, training))
        return x

    monkeypatch.setattr(
        "ml_utils.components.wrapper.residual.maybe_apply_dropout", fake_dropout
    )

    dim = 8
    component = _PackedEcho(dim)
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)
    config = ResidualConfig(use_layer_scale=True, dropout_rate=0.3)
    wrapper = PackedResidual(component, config)
    x = th.randn(5, dim)

    wrapper(x, cu_seqlens)

    assert calls == [(0.3, wrapper.training)]


def test_residual_rejects_packed_component():
    """`Residual` must reject a `PackedBaseComponent` at construction - use
    `PackedResidual` instead.
    """
    component = _PackedEcho(8)
    with pytest.raises(TypeError):
        Residual(component)


def test_packed_residual_rejects_non_packed_component():
    """`PackedResidual` must reject a plain (non-`PackedBaseComponent`) component
    at construction - use `Residual` instead.
    """
    mlp = SwiGLUMLP(8)
    with pytest.raises(TypeError):
        PackedResidual(mlp)  # type: ignore[arg-type]


def test_residual_with_context_rejects_packed_component():
    component = _PackedEcho(8)
    with pytest.raises(TypeError):
        ResidualWithContext(component, context_dim=4)


def test_packed_residual_with_context_rejects_non_packed_component():
    mlp = SwiGLUMLP(8)
    with pytest.raises(TypeError):
        PackedResidualWithContext(mlp, context_dim=4)  # type: ignore[arg-type]


def test_residual_is_not_a_packed_base_component():
    mlp = SwiGLUMLP(8)
    wrapper = Residual(mlp)
    assert not isinstance(wrapper, PackedBaseComponent)


def test_residual_with_context_is_not_a_packed_base_component():
    mlp = SwiGLUMLP(8)
    wrapper = ResidualWithContext(mlp, context_dim=4)
    assert not isinstance(wrapper, PackedBaseComponent)


def test_packed_residual_is_a_packed_base_component():
    component = _PackedEcho(8)
    wrapper = PackedResidual(component)
    assert isinstance(wrapper, PackedBaseComponent)


def test_packed_residual_with_context_is_a_packed_base_component():
    component = _PackedEcho(8)
    wrapper = PackedResidualWithContext(component, context_dim=4)
    assert isinstance(wrapper, PackedBaseComponent)


def test_packed_residual_positional_and_keyword_cu_seqlens_call_match():
    """The actual LSP fix, verified directly: `PackedResidual.forward` genuinely
    accepts `cu_seqlens` as a required, second positional parameter, exactly like
    `PackedBaseComponent` promises - calling positionally (per the contract) and by
    keyword must both work and produce the same result, both reaching the wrapped
    component's `cu_seqlens`.
    """
    dim = 8
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)
    x = th.randn(5, dim)

    component = _PackedEcho(dim)
    wrapper = PackedResidual(component)

    out_positional = wrapper(x, cu_seqlens)
    out_keyword = wrapper(x, cu_seqlens=cu_seqlens)

    assert th.equal(out_positional, out_keyword)
    assert th.equal(component.calls[0][0], cu_seqlens)
    assert th.equal(component.calls[1][0], cu_seqlens)


def test_packed_residual_drop_path_fires(monkeypatch):
    """With `use_layer_scale=True` and stochastic depth forced to drop every
    sample, the branch is fully suppressed and output equals the residual input
    exactly - only reachable once the early-return bug is fixed.
    """

    def fake_get_drop_sample(_keep_prob, batch_size, device, dtype):
        return th.zeros(batch_size, device=device, dtype=dtype)

    monkeypatch.setattr(
        "ml_utils.components.wrapper.drop.get_drop_sample", fake_get_drop_sample
    )

    dim = 8
    component = _PackedEcho(dim)
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)
    config = ResidualConfig(use_layer_scale=True, drop_path_rate=0.5, dropout_rate=0.0)
    wrapper = PackedResidual(component, config)
    wrapper.train()
    x = th.randn(5, dim)

    out = wrapper(x, cu_seqlens)

    assert th.equal(out, x)


def test_residual_with_context_forwards_context():
    dim = 8
    context_dim = 4
    mlp = SwiGLUMLP(dim)
    wrapper = ResidualWithContext(mlp, context_dim=context_dim)
    x = th.randn(5, dim)
    context = th.randn(5, context_dim)

    out = wrapper(x, context=context)

    assert out.shape == x.shape


def test_packed_residual_with_context_forwards_cu_seqlens_and_context():
    dim = 8
    context_dim = 4
    component = _PackedEcho(dim)
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)
    wrapper = PackedResidualWithContext(component, context_dim=context_dim)
    x = th.randn(5, dim)
    context = th.randn(5, context_dim)

    wrapper(x, cu_seqlens, context=context)

    assert len(component.calls) == 1
    passed_cu_seqlens = component.calls[0][0]
    assert th.equal(passed_cu_seqlens, cu_seqlens)


def test_packed_adapter_is_a_packed_base_component():
    mlp = SwiGLUMLP(8)
    adapter = PackedAdapter(mlp)
    assert isinstance(adapter, PackedBaseComponent)


def test_packed_adapter_ignores_cu_seqlens_and_forwards_rest():
    mlp = SwiGLUMLP(8)
    adapter = PackedAdapter(mlp)
    x = th.randn(4, 8)
    cu_seqlens = th.tensor([0, 2, 4], dtype=th.int32)

    out_with_cu_seqlens = adapter(x, cu_seqlens)
    out_direct = mlp(x)

    assert th.equal(out_with_cu_seqlens, out_direct)


def test_packed_adapter_undeclared_attribute_raises_normally():
    """No attribute-delegation magic - an attribute not explicitly declared on
    the adapter raises normally rather than silently reaching the wrapped
    component.
    """
    mlp = SwiGLUMLP(8)
    mlp.some_attribute = "on wrapped"  # type: ignore[assignment]
    adapter = PackedAdapter(mlp)

    with pytest.raises(AttributeError):
        _ = adapter.some_attribute


def test_bias_transformer_encoder_block_only_constructs_plain_residual():
    """`BiasTransformerEncoderBlock` operates on batched/masked tensors, so its
    residual wrappers must be plain (unpacked) `Residual`, never `PackedResidual` -
    this is now structurally guaranteed by which class is constructed, rather than
    an `input_format` config value that could default incorrectly.
    """
    config = BiasTransformerEncoderBlockConfig(
        attention_config=BiasAttentionConfig(
            nheads=2, head_dim=4, bias_attention_mode="math"
        ),
    )
    block = BiasTransformerEncoderBlock(in_features=8, bias_features=8, config=config)
    assert isinstance(block._attention, Residual)
    assert not isinstance(block._attention, PackedBaseComponent)
    assert isinstance(block._feed_forward, Residual)
    assert not isinstance(block._feed_forward, PackedBaseComponent)

    batch_size, seq_len = 2, 3
    x = th.randn(batch_size, seq_len, 8)
    bias = th.randn(batch_size, seq_len, seq_len, 8)
    out = block(x, bias)
    assert out.shape == x.shape

    # attention_bias_mode/swiglu_backend properties still reach the real
    # wrapped components post-Wrapper-magic-removal.
    assert block.attention_bias_mode == "math"
    block.swiglu_backend = "math"
    assert block.swiglu_backend == "math"


def test_pairformer_block_properties_reach_wrapped_components():
    config = PairFormerBlockConfig()
    block = PairFormerBlock(single_features=32, pair_features=16, config=config)

    original_backend = block.swiglu_backend
    new_backend = "math" if original_backend != "math" else "triton"
    block.swiglu_backend = new_backend
    assert block.swiglu_backend == new_backend

    original_bias_mode = block.attention_bias_mode
    block.attention_bias_mode = original_bias_mode
    assert block.attention_bias_mode == original_bias_mode


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires cuda")
def test_transformer_encoder_block_drop_path_and_layer_scale_smoke():
    """Integration smoke test: with both `use_layer_scale=True` and
    `drop_path_rate>0`, the block must run without error, exercising drop-path
    on both the attention and feed-forward residuals, and the
    use_flash_attention/swiglu_backend getters/setters must still work.
    """
    device = th.device("cuda")
    dim = 64  # nheads=4 -> head_dim=16, the library's minimum
    config = TransformerEncoderBlockConfig(
        attention_config=SelfAttentionConfig(nheads=4),
        residual_config=ResidualConfig(
            use_layer_scale=True, drop_path_rate=0.5, dropout_rate=0.1
        ),
    )
    block = TransformerEncoderBlock(in_features=dim, config=config).to(device)
    block.train()
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32, device=device)
    x = th.randn(5, dim, device=device)

    out = block(x, cu_seqlens)

    assert out.shape == x.shape
    assert th.isfinite(out).all()

    block.use_flash_attention = block.use_flash_attention
    block.swiglu_backend = block.swiglu_backend


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires cuda")
def test_transformer_decoder_block_drop_path_and_layer_scale_smoke():
    device = th.device("cuda")
    dim = 64  # nheads=4 -> head_dim=16, the library's minimum
    config = TransformerDecoderBlockConfig(
        self_attention_config=SelfAttentionConfig(nheads=4),
        cross_attention_config=CrossAttentionConfig(nheads=4),
        residual_config=ResidualConfig(
            use_layer_scale=True, drop_path_rate=0.5, dropout_rate=0.1
        ),
    )
    block = TransformerDecoderBlock(in_features=dim, config=config).to(device)
    block.train()
    cu_seqlens_q = th.tensor([0, 2, 5], dtype=th.int32, device=device)
    cu_seqlens_kv = th.tensor([0, 3, 7], dtype=th.int32, device=device)
    q_sequence = th.randn(5, dim, device=device)
    kv_sequence = th.randn(7, dim, device=device)

    out = block(q_sequence, kv_sequence, cu_seqlens_q, cu_seqlens_kv)

    assert out.shape == q_sequence.shape
    assert th.isfinite(out).all()

    block.use_flash_attention = False
    block.swiglu_backend = block.swiglu_backend


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires cuda")
def test_cross_attention_pooling_block_drop_path_and_layer_scale_smoke():
    device = th.device("cuda")
    dim = 64  # nheads=4 -> head_dim=16, the library's minimum
    config = CrossAttentionPoolingBlockConfig(
        cross_attention_config=CrossAttentionConfig(nheads=4),
        residual_config=ResidualConfig(
            use_layer_scale=True, drop_path_rate=0.5, dropout_rate=0.1
        ),
    )
    block = CrossAttentionPoolingBlock(in_features=dim, config=config).to(device)
    block.train()
    cu_seqlens_q = th.tensor([0, 1, 2], dtype=th.int32, device=device)
    cu_seqlens_kv = th.tensor([0, 3, 7], dtype=th.int32, device=device)
    q_sequence = th.randn(2, dim, device=device)
    kv_sequence = th.randn(7, dim, device=device)

    out = block(q_sequence, kv_sequence, cu_seqlens_q, cu_seqlens_kv)

    assert out.shape == q_sequence.shape
    assert th.isfinite(out).all()

    block.use_flash_attention = block.use_flash_attention
    block.swiglu_backend = block.swiglu_backend
