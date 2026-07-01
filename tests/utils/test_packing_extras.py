import torch as th
from hypothesis import given
from hypothesis import strategies as st

from ml_utils.torch_utils.packing import (
    get_packed_permutation,
    get_packed_position_ids,
    remove_last_tokens_from_packed_tensor,
)


@st.composite
def cu_seqlens(draw, batch_min=1, batch_max=5, len_min=1, len_max=8):
    """Draw a valid cu_seqlens tensor."""
    batch_size = draw(st.integers(min_value=batch_min, max_value=batch_max))
    lengths = [
        draw(st.integers(min_value=len_min, max_value=len_max))
        for _ in range(batch_size)
    ]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return th.tensor(cu, dtype=th.int32)


# get_packed_position_ids ----------------------------------------------------


def test_get_packed_position_ids_deterministic():
    cu = th.tensor([0, 3, 5], dtype=th.int32)
    position_ids = get_packed_position_ids(cu)
    assert th.equal(position_ids, th.tensor([0, 1, 2, 0, 1]))


@given(cu=cu_seqlens())
def test_get_packed_position_ids_resets_per_segment(cu):
    position_ids = get_packed_position_ids(cu)
    assert position_ids.shape == (int(cu[-1].item()),)
    for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
        segment = position_ids[start:end]
        assert th.equal(segment, th.arange(end - start))


# get_packed_permutation -----------------------------------------------------


@given(cu=cu_seqlens())
def test_get_packed_permutation_is_per_segment_bijection(cu):
    generator = th.Generator().manual_seed(0)
    perm = get_packed_permutation(cu, generator=generator)
    assert perm.shape == (int(cu[-1].item()),)
    for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
        # Each segment's gather indices are a permutation of that segment's range.
        assert th.equal(th.sort(perm[start:end]).values, th.arange(start, end))


@given(cu=cu_seqlens())
def test_get_packed_permutation_preserves_multiset_within_segment(cu):
    generator = th.Generator().manual_seed(1)
    perm = get_packed_permutation(cu, generator=generator)
    values = th.arange(int(cu[-1].item())).float().unsqueeze(-1)
    permuted = values[perm]
    for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
        assert th.equal(
            th.sort(permuted[start:end].squeeze(-1)).values,
            th.arange(start, end).float(),
        )


# remove_last_tokens_from_packed_tensor --------------------------------------


def test_remove_last_tokens_deterministic():
    cu = th.tensor([0, 3, 5], dtype=th.int32)
    packed = th.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
    new_packed, new_cu = remove_last_tokens_from_packed_tensor(packed, cu, n_tokens=1)
    # Drops the last token of each segment: [1, 2] and [4].
    assert th.equal(new_cu, th.tensor([0, 2, 3], dtype=th.int32))
    assert th.equal(new_packed, th.tensor([[1.0], [2.0], [4.0]]))


@given(cu=cu_seqlens(len_min=2))
def test_remove_last_tokens_matches_manual(cu):
    total = int(cu[-1].item())
    packed = th.arange(total).float().unsqueeze(-1)
    new_packed, new_cu = remove_last_tokens_from_packed_tensor(packed, cu, n_tokens=1)
    expected = th.cat([
        packed[start : end - 1]
        for start, end in zip(cu[:-1].tolist(), cu[1:].tolist())
    ])
    assert th.equal(new_cu, (cu - th.arange(len(cu), dtype=th.int32)))
    assert th.equal(new_packed, expected)


def test_remove_last_tokens_raises_when_too_many():
    cu = th.tensor([0, 1, 3], dtype=th.int32)  # first segment has length 1
    packed = th.zeros((3, 1))
    try:
        remove_last_tokens_from_packed_tensor(packed, cu, n_tokens=1)
        raise AssertionError("expected ValueError for emptied segment")
    except ValueError:
        pass
