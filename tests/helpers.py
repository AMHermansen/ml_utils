import numpy as np
import torch as th
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from ml_utils.torch_utils.types import CulensTensor

MILD_TOLERANCE = {
    "atol": 5e-3,
    "rtol": 5e-3,
}

DEFAULT_FLOAT_ELEMENTS: st.SearchStrategy[float] = st.floats(
    min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
)
_DEFAULT_BATCH_SIZE_1_TO_5: st.SearchStrategy[int] = st.integers(
    min_value=1, max_value=5
)
_DEFAULT_BATCH_SIZE_1_TO_4: st.SearchStrategy[int] = st.integers(
    min_value=1, max_value=4
)


def _resolve_shape(
    draw: st.DrawFn, shape: tuple[int, ...] | st.SearchStrategy[tuple[int, ...]]
) -> tuple[int, ...]:
    """Resolve a shape argument that may be a fixed tuple or a strategy."""
    return draw(shape) if isinstance(shape, st.SearchStrategy) else shape


@st.composite
def float_tensors(
    draw: st.DrawFn,
    shape: tuple[int, ...] | st.SearchStrategy[tuple[int, ...]],
    *,
    dtype: th.dtype = th.float32,
    elements: st.SearchStrategy[float] = DEFAULT_FLOAT_ELEMENTS,
) -> th.Tensor:
    """Draw a float tensor of a fixed or Hypothesis-drawn shape.

    Args:
        draw: Hypothesis draw function, injected by ``st.composite``.
        shape: Fixed shape tuple, or a strategy that draws one.
        dtype: Target torch dtype. numpy has no float16/bfloat16, so values are
            always drawn as float32 and cast via ``.to(dtype)`` afterwards.
        elements: Strategy controlling individual element values/bounds.

    Returns:
        A CPU tensor of the requested shape and dtype. Callers must chain
        ``.to(device)`` / ``.requires_grad_(True)`` themselves.
    """
    resolved_shape = _resolve_shape(draw, shape)
    array = draw(hnp.arrays(dtype=np.float32, shape=resolved_shape, elements=elements))
    return th.from_numpy(array).to(dtype)


@st.composite
def bool_tensors(
    draw: st.DrawFn,
    shape: tuple[int, ...] | st.SearchStrategy[tuple[int, ...]],
) -> th.Tensor:
    """Draw a boolean tensor of a fixed or Hypothesis-drawn shape.

    Args:
        draw: Hypothesis draw function, injected by ``st.composite``.
        shape: Fixed shape tuple, or a strategy that draws one.

    Returns:
        A CPU boolean tensor of the requested shape.
    """
    resolved_shape = _resolve_shape(draw, shape)
    array = draw(
        hnp.arrays(dtype=np.bool_, shape=resolved_shape, elements=st.booleans())
    )
    return th.from_numpy(array)


@st.composite
def int_tensors(
    draw: st.DrawFn,
    shape: tuple[int, ...] | st.SearchStrategy[tuple[int, ...]],
    *,
    min_value: int,
    max_value: int,
    dtype: th.dtype = th.int64,
) -> th.Tensor:
    """Draw an integer tensor of a fixed or Hypothesis-drawn shape.

    Args:
        draw: Hypothesis draw function, injected by ``st.composite``.
        shape: Fixed shape tuple, or a strategy that draws one.
        min_value: Inclusive lower bound for element values.
        max_value: Inclusive upper bound for element values.
        dtype: Target torch dtype for the returned tensor.

    Returns:
        A CPU integer tensor of the requested shape and dtype.
    """
    resolved_shape = _resolve_shape(draw, shape)
    array = draw(
        hnp.arrays(
            dtype=np.int64,
            shape=resolved_shape,
            elements=st.integers(min_value=min_value, max_value=max_value),
        )
    )
    return th.from_numpy(array).to(dtype)


@st.composite
def seq_lens_and_cu_seqlens(
    draw: st.DrawFn,
    *,
    batch_size: int | st.SearchStrategy[int] = _DEFAULT_BATCH_SIZE_1_TO_5,
    min_len: int = 1,
    max_len: int = 8,
) -> tuple[list[int], CulensTensor]:
    """Draw per-example sequence lengths and the corresponding cu_seqlens tensor.

    Args:
        draw: Hypothesis draw function, injected by ``st.composite``.
        batch_size: Fixed batch size, or a strategy that draws one.
        min_len: Inclusive minimum per-example sequence length.
        max_len: Inclusive maximum per-example sequence length.

    Returns:
        A tuple of the per-example sequence lengths and the cumulative
        sequence lengths tensor of shape ``(batch_size + 1,)``.
    """
    resolved_batch_size = (
        draw(batch_size) if isinstance(batch_size, st.SearchStrategy) else batch_size
    )
    seq_lens = draw(
        st.lists(
            st.integers(min_value=min_len, max_value=max_len),
            min_size=resolved_batch_size,
            max_size=resolved_batch_size,
        )
    )
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    return seq_lens, th.tensor(cu, dtype=th.int32)


@st.composite
def packed_float_tensor(
    draw: st.DrawFn,
    *,
    batch_size: int | st.SearchStrategy[int] = _DEFAULT_BATCH_SIZE_1_TO_4,
    min_len: int = 1,
    max_len: int = 6,
    trailing_shape: tuple[int, ...] | st.SearchStrategy[tuple[int, ...]] = (),
    dtype: th.dtype = th.float32,
    elements: st.SearchStrategy[float] = DEFAULT_FLOAT_ELEMENTS,
) -> tuple[CulensTensor, th.Tensor]:
    """Draw a cu_seqlens tensor together with a matching packed float tensor.

    Args:
        draw: Hypothesis draw function, injected by ``st.composite``.
        batch_size: Fixed batch size, or a strategy that draws one.
        min_len: Inclusive minimum per-example sequence length.
        max_len: Inclusive maximum per-example sequence length.
        trailing_shape: Fixed trailing feature shape, or a strategy that draws
            one, appended after the packed-length axis.
        dtype: Target torch dtype for the packed tensor.
        elements: Strategy controlling individual element values/bounds.

    Returns:
        A tuple of the cumulative sequence lengths tensor and a packed tensor
        of shape ``(total_length, *trailing_shape)``.
    """
    _, cu_seqlens = draw(
        seq_lens_and_cu_seqlens(batch_size=batch_size, min_len=min_len, max_len=max_len)
    )
    total = int(cu_seqlens[-1].item())
    resolved_trailing = _resolve_shape(draw, trailing_shape)
    packed = draw(
        float_tensors(shape=(total, *resolved_trailing), dtype=dtype, elements=elements)
    )
    return cu_seqlens, packed
