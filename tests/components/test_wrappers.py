from typing import Literal

from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components import (
    Residual,
    ResidualConfig,
    ResidualWithContext,
    SwiGLUMLP,
)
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


@given(shape=random_shape_strategy(), data=st.data())
@settings(deadline=10000)
def test_residual_use_layer_scale_false_forward_without_cu_seqlens_kwarg(shape, data):
    """Mirrors TransformerEncoderBlock's MLP branch, which calls the residual
    wrapper as `self._feed_forward(x)` with no `cu_seqlens` kwarg. With
    `use_layer_scale=False` and the default `drop_path_rate=0.0`, this must
    not raise the packed-input `cu_seqlens` assertion.
    """
    tensor = data.draw(float_tensors(shape=shape))
    dim = shape[-1]
    mlp = SwiGLUMLP(dim)
    config = ResidualConfig(
        use_layer_scale=False, drop_path_rate=0.0, input_format="packed"
    )
    wrapper = Residual(mlp, config)
    out = wrapper(tensor)
    assert out.shape == tensor.shape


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
