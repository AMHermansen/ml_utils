import hypothesis.strategies as st
import torch as th
from hypothesis import given

from ml_utils.torch_utils.packing import get_masked_cu_seqlens
from ml_utils.torch_utils.types import CulensTensor
from tests.helpers import bool_tensors, seq_lens_and_cu_seqlens


def get_masked_cu_seqlens_naive_correct(
    cu_seqlens: CulensTensor,
    mask: th.Tensor,
) -> CulensTensor:
    """Definitely correct naive implementation using loops."""
    result = []
    for i in range(len(cu_seqlens)):
        end_idx = cu_seqlens[i]
        # Count number of True values in mask[0:end_idx]
        count = th.sum(mask[:end_idx].to(th.int32)).item()
        result.append(count)
    return th.tensor(result, dtype=th.int32, device=cu_seqlens.device)


@st.composite
def cu_seqlens_and_mask(draw, *, batch_min=1, batch_max=20, max_len=50):
    """Draw a cu_seqlens tensor together with a matching boolean mask."""
    _, cu_seqlens = draw(
        seq_lens_and_cu_seqlens(
            batch_size=st.integers(min_value=batch_min, max_value=batch_max),
            min_len=1,
            max_len=max_len,
        )
    )
    total = int(cu_seqlens[-1].item())
    mask = draw(bool_tensors(shape=(total,)))
    return cu_seqlens, mask


@given(cu_and_mask=cu_seqlens_and_mask())
def test_against_naive_implementation(cu_and_mask: tuple[CulensTensor, th.Tensor]):
    """Compare the optimized implementation with the definitely correct naive one."""
    cu_seqlens, mask = cu_and_mask

    # Get results from both implementations
    result_optimized = get_masked_cu_seqlens(cu_seqlens, mask)
    result_naive = get_masked_cu_seqlens_naive_correct(cu_seqlens, mask)

    # They should be exactly equal
    assert th.allclose(result_optimized, result_naive), \
        f"Optimized: {result_optimized}, Naive: {result_naive}"
