import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.np_utils.packing import pack_arrays, unpack_arrays
from ml_utils.torch_utils.packing import (
    get_packed_mean_aggregation,
    get_packed_sum_aggregation,
    pack_tensor,
    pack_tensors,
    unpack_tensor,
    unpack_tensors,
)
from tests.helpers import (
    DEFAULT_FLOAT_ELEMENTS,
    bool_tensors,
    float_tensors,
    seq_lens_and_cu_seqlens,
)

# Helpers & strategies -------------------------------------------------------

# Strategy for sizes: limit sizes so tests run quickly but explore variety
batch_sizes = st.integers(min_value=1, max_value=5)
lengths = st.integers(min_value=1, max_value=8)
feat_dims = st.integers(min_value=1, max_value=6)

# Packed-value tests use a wider range than the shared default (±10.0)
packed_elements = st.floats(
    min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False
)


# Strategy for the trailing feature shape of a packed tensor: 0-2 extra
# dimensions, plus a final feature dim.
@st.composite
def _trailing_shape(draw):
    extra_ndims = draw(st.integers(min_value=0, max_value=2))
    extra_dims = tuple(
        draw(st.integers(min_value=1, max_value=4)) for _ in range(extra_ndims)
    )
    feature_dim = draw(st.integers(min_value=1, max_value=5))
    return (*extra_dims, feature_dim)


# Strategy to generate cu_seqlens and a corresponding packed tensor (T, *feat_shape)
@st.composite
def cu_seqlens_and_packed(draw, batch_min=1, batch_max=4, len_min=1, len_max=6):
    _, cu_tensor = draw(
        seq_lens_and_cu_seqlens(
            batch_size=st.integers(min_value=batch_min, max_value=batch_max),
            min_len=len_min,
            max_len=len_max,
        )
    )
    total = int(cu_tensor[-1].item())
    trailing = draw(_trailing_shape())
    packed_tensor = draw(
        float_tensors(shape=(total, *trailing), elements=packed_elements)
    )
    return cu_tensor, packed_tensor


@st.composite
def cu_seqlens_and_two_packed(draw, **kwargs):
    cu, p1 = draw(cu_seqlens_and_packed(**kwargs))
    # generate a second packed with same shape as p1
    p2 = draw(float_tensors(shape=tuple(p1.shape), elements=packed_elements))
    return cu, p1, p2


# Strategy: generate cu_seqlens and a list of packed tensors with possibly different trailing shapes
@st.composite
def cu_seqlens_and_packed_list(
    draw,
    batch_min=1,
    batch_max=4,
    len_min=1,
    len_max=6,
    n_tensors_min=1,
    n_tensors_max=4,
):
    _, cu_tensor = draw(
        seq_lens_and_cu_seqlens(
            batch_size=st.integers(min_value=batch_min, max_value=batch_max),
            min_len=len_min,
            max_len=len_max,
        )
    )
    total = int(cu_tensor[-1].item())
    n_tensors = draw(st.integers(min_value=n_tensors_min, max_value=n_tensors_max))

    packed_tensors = []
    for _ in range(n_tensors):
        trailing = draw(_trailing_shape())
        packed_tensors.append(
            draw(float_tensors(shape=(total, *trailing), elements=packed_elements))
        )
    return cu_tensor, packed_tensors


# Tests ----------------------------------------------------------------------


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    feature_like_dimensions=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
@settings(deadline=10_000)
def test_pack_unpack_roundtrip_single_tensor(B, N, F, feature_like_dimensions, data):
    """Generate a random mask and a random (B,N,F) tensor, pack it and then unpack.
    After round-trip, the unpacked batched tensor should match the original at mask positions,
    and be zero where mask is False.
    """
    # draw mask and data tensors with Hypothesis
    mask = data.draw(bool_tensors(shape=(B, N)), label="mask")
    # make sure there is at least one True somewhere (so pack has non-zero length)
    if not mask.any():
        # flip one random position to True
        i = data.draw(st.integers(0, B - 1))
        j = data.draw(st.integers(0, N - 1))
        mask[i, j] = True

    feature_like = tuple(F for _ in range(feature_like_dimensions))

    batched = data.draw(
        float_tensors(shape=(B, N, *feature_like), elements=DEFAULT_FLOAT_ELEMENTS),
        label="data_array",
    )

    cu_seqlens, (packed,) = pack_tensors(mask, batched)

    # Check cu_seqlens is strictly increasing, length B+1, starts with 0
    assert cu_seqlens.shape[0] == B + 1
    assert int(cu_seqlens[0].item()) == 0
    diffs = th.diff(cu_seqlens)
    assert diffs.shape[0] == B
    # diffs sum should equal total number of True mask entries
    assert int(diffs.sum().item()) == int(mask.sum().item())

    # Now unpack using the cu_seqlens produced by pack_tensors
    # NOTE: this asserts the correct behavior of unpack_tensors; if unpack_tensors contains a bug,
    # this test will fail — which is desirable to catch regressions.
    unmask, (unbatched,) = unpack_tensors(cu_seqlens, packed, max_length=None)

    # Masks should match
    assert th.equal(
        unmask[unmask], mask[mask]
    )  # We will allow different padding lengths

    # Where mask is True, data should be equal
    # Because unbatched may be float we compare with allclose
    assert th.allclose(unbatched[unmask], batched[mask], atol=1e-6, rtol=1e-6)

    # Where mask is False, unbatched should be zero (that's how unpack pads)
    assert th.all(unbatched[~unmask] == 0)


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    data=st.data(),
)
@settings(deadline=10_000)
def test_pack_unpack_roundtrip_multiple_tensors(B, N, F, data):
    """Test pack/unpack roundtrip with multiple tensors (two tensors with same shapes)."""
    mask = data.draw(bool_tensors(shape=(B, N)), label="mask_multi")
    if not mask.any():
        i = data.draw(st.integers(0, B - 1))
        j = data.draw(st.integers(0, N - 1))
        mask[i, j] = True

    batched1 = data.draw(
        float_tensors(shape=(B, N, F), elements=DEFAULT_FLOAT_ELEMENTS)
    )
    batched2 = data.draw(
        float_tensors(shape=(B, N, F), elements=DEFAULT_FLOAT_ELEMENTS)
    )

    cu_seqlens, (packed1, packed2) = pack_tensors(mask, batched1, batched2)

    unmask, (unbatched1, unbatched2) = unpack_tensors(cu_seqlens, packed1, packed2)

    assert th.equal(unmask[unmask], mask[mask])
    assert th.allclose(unbatched1[unmask], batched1[mask])
    assert th.allclose(unbatched2[unmask], batched2[mask])
    assert th.all(unbatched1[~unmask] == 0)
    assert th.all(unbatched2[~unmask] == 0)


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    data=st.data(),
)
def test_pack_raises_on_1d_tensor(B, N, F, data):
    """pack_tensors should raise ValueError if a tensor with fewer than 2 dims is passed."""
    mask = data.draw(bool_tensors(shape=(B, N)))
    if not mask.any():
        mask[0, 0] = True

    # create a 1D tensor of length B (invalid)
    bad = data.draw(float_tensors(shape=(B,), elements=DEFAULT_FLOAT_ELEMENTS))

    with pytest.raises(ValueError):
        pack_tensors(mask, bad)


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    data=st.data(),
)
def test_pack_raises_on_shape_mismatch(B, N, F, data):
    """pack_tensors should raise ValueError if mask's first two dims don't match tensor's first two dims."""
    mask = data.draw(bool_tensors(shape=(B, N)))
    if not mask.any():
        mask[0, 0] = True

    # Create a tensor with mismatching batch or length
    wrong_B = B + 1
    wrong = data.draw(
        float_tensors(shape=(wrong_B, N, F), elements=DEFAULT_FLOAT_ELEMENTS)
    )

    with pytest.raises(ValueError):
        pack_tensors(mask, wrong)


def test_unpack_max_length_padding_behavior():
    """Explicit test: ensure that specifying max_length pads to that length, and mask is generated accordingly."""
    # small deterministic example
    mask = th.tensor([[True, True, False], [True, False, False]])
    batched = th.tensor([[[1.0], [2.0], [0.0]], [[3.0], [0.0], [0.0]]])  # shape (2,3,1)

    cu_seqlens, (packed,) = pack_tensors(mask, batched)
    # Force a larger max_length than max actual length (which is 2 here)
    max_len = 4

    unmask, (unbatched,) = unpack_tensors(cu_seqlens, packed, max_length=max_len)

    assert unmask.shape == (2, max_len)
    # True counts per batch remain correct
    assert unmask.sum(dim=1).tolist() == [2, 1]
    # Values at true positions match original
    assert th.allclose(unbatched[unmask], packed)
    # Padded positions (beyond real length) should be zero
    assert th.all(unbatched[~unmask] == 0)


@given(cu_and_packed=cu_seqlens_and_packed())
def test_unpack_then_pack_roundtrip_single_tensor(cu_and_packed):
    """Generate (cu_seqlens, packed) -> unpack -> pack -> assert returned cu_seqlens and packed match original."""
    cu_seqlens, packed = cu_and_packed
    # unpack -> returns mask (B, L) and batched (B, L, *feat)
    mask, (batched,) = unpack_tensors(cu_seqlens, packed, max_length=None)

    # pack the unpacked batched using the returned mask
    cu2, (packed2,) = pack_tensors(mask, batched)

    # cu_seqlens should match exactly
    assert th.equal(cu_seqlens, cu2)

    # packed shapes must match and values must match (allow tiny fp tolerance)
    assert packed.shape == packed2.shape
    assert th.allclose(packed, packed2, rtol=1e-6, atol=1e-6)


@given(cu_and_packed=cu_seqlens_and_packed())
def test_unpack_then_pack_roundtrip_with_explicit_max_length(cu_and_packed):
    """When unpack is called with a larger explicit max_length, packing the unpacked result
    should still reproduce the canonical cu_seqlens and packed tensors.
    """
    cu_seqlens, packed = cu_and_packed
    # compute original per-example lengths and maximum
    lengths = th.diff(cu_seqlens).tolist()
    orig_max = int(max(lengths)) if len(lengths) > 0 else 0
    # choose a larger max_length (orig_max + 1..orig_max+3) if orig_max > 0, else 1
    add = 1
    max_length = orig_max + add if orig_max > 0 else 1

    mask, (batched_un,) = unpack_tensors(cu_seqlens, packed, max_length=max_length)
    cu2, (packed2,) = pack_tensors(mask, batched_un)

    assert th.equal(cu_seqlens, cu2)
    assert packed.shape == packed2.shape
    assert th.allclose(packed, packed2, rtol=1e-6, atol=1e-6)


@given(cu_and_packed=cu_seqlens_and_two_packed())
def test_unpack_then_pack_roundtrip_multiple_tensors(cu_and_packed):
    """For two packed tensors sharing the same cu_seqlens, unpack then pack should reproduce both packed tensors."""
    cu_seqlens, packed1, packed2 = cu_and_packed
    mask, (batched1, batched2) = unpack_tensors(
        cu_seqlens, packed1, packed2, max_length=None
    )
    assert len(mask.shape) == 2
    cu2, (packed1_2, packed2_2) = pack_tensors(mask, batched1, batched2)

    assert th.equal(cu_seqlens, cu2)

    assert packed1.shape == packed1_2.shape
    assert packed2.shape == packed2_2.shape

    assert th.allclose(packed1, packed1_2, rtol=1e-6, atol=1e-6)
    assert th.allclose(packed2, packed2_2, rtol=1e-6, atol=1e-6)


def test_small_deterministic_unpack_pack():
    """Deterministic small example sanity check."""
    # two examples: lengths 3 and 2 -> cu_seqlens [0,3,5]
    cu = th.tensor([0, 3, 5], dtype=th.int32)
    packed = th.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])  # shape (5,1)

    mask, (batched,) = unpack_tensors(cu, packed, max_length=None)
    cu2, (packed2,) = pack_tensors(mask, batched)

    assert th.equal(cu, cu2)
    assert packed.shape == packed2.shape
    assert th.allclose(packed, packed2)


@given(cu_and_packed_list=cu_seqlens_and_packed_list())
def test_unpack_then_pack_roundtrip_varied_tensors(cu_and_packed_list):
    """For multiple packed tensors that share the same cu_seqlens but have different trailing shapes,
    unpack -> pack should reproduce the original cu_seqlens and all packed tensors.
    """
    cu_seqlens, packed_list = cu_and_packed_list
    # Unpack all packed tensors together
    mask, batched_list = unpack_tensors(cu_seqlens, *packed_list, max_length=None)

    # Pack back using the mask returned by unpack_tensors
    cu2, packed_list_2 = pack_tensors(mask, *batched_list)

    # cu_seqlens must match canonical
    assert th.equal(cu_seqlens, cu2)

    # Ensure same number of tensors and same shapes/values
    assert len(packed_list) == len(packed_list_2)
    for p_orig, p_new in zip(packed_list, packed_list_2):
        assert p_orig.shape == p_new.shape
        assert th.allclose(p_orig, p_new, rtol=1e-6, atol=1e-6)


# Additional tests to cover mismatched first-two-dimension errors ----------------


@given(
    B=st.integers(1, 4),
    N=st.integers(1, 6),
    F=st.integers(1, 5),
    data=st.data(),
)
def test_pack_raises_on_mask_tensor_first_two_dim_mismatch(B, N, F, data):
    """pack_tensors should raise ValueError if mask's first two dims don't match a tensor's first two dims."""
    mask = th.zeros((B, N), dtype=th.bool)
    # Create a tensor with mismatching batch (B+1) dimension
    wrong = data.draw(
        float_tensors(shape=(B + 1, N, F), elements=DEFAULT_FLOAT_ELEMENTS)
    )
    try:
        pack_tensors(mask, wrong)
        raise AssertionError(
            "pack_tensors did not raise ValueError on mismatched first two dims"
        )
    except ValueError:
        pass  # expected


@given(
    B=st.integers(1, 4),
    N=st.integers(1, 6),
    F=st.integers(1, 5),
    data=st.data(),
)
def test_pack_accepts_tensors_with_different_trailing_shapes(B, N, F, data):
    """Verify pack_tensors accepts multiple tensors that only need to match in the first two dims
    and can have different trailing feature shapes.
    """
    mask = th.ones((B, N), dtype=th.bool)
    # two tensors with same (B,N) but different trailing shapes
    t1 = data.draw(float_tensors(shape=(B, N, F), elements=DEFAULT_FLOAT_ELEMENTS))
    t2 = data.draw(float_tensors(shape=(B, N, 2, F), elements=DEFAULT_FLOAT_ELEMENTS))
    cu, (p1, p2) = pack_tensors(mask, t1, t2)

    # Verify shapes: p1 -> (T, F), p2 -> (T, 2, F)
    T = int(mask.sum().item())
    assert p1.shape == (T, F)
    assert p2.shape == (T, 2, F)

    # Now unpack and pack back to ensure roundtrip works with different trailing shapes
    mask2, (u1, u2) = unpack_tensors(cu, p1, p2, max_length=None)
    cu2, (p1b, p2b) = pack_tensors(mask2, u1, u2)

    assert th.equal(cu, cu2)
    assert th.allclose(p1, p1b, rtol=1e-6, atol=1e-6)
    assert th.allclose(p2, p2b, rtol=1e-6, atol=1e-6)


# Test pack_tensor and unpack_tensor
# Just testing that they behave the same as pack_tensors and unpack_tensors for single
# tensors, and then extensive testing is already done above.


@given(cu_and_packed=cu_seqlens_and_packed())
def test_unpack_tensor_equals_unpack_tensors(cu_and_packed):
    """Test that unpack_tensor produces the same result as unpack_tensors for a single tensor."""
    cu_seqlens, packed = cu_and_packed
    print(cu_seqlens.shape)
    print(packed.shape)
    mask1, (batched1,) = unpack_tensors(cu_seqlens, packed, max_length=None)
    mask2, batched2 = unpack_tensor(cu_seqlens, packed, max_length=None)

    assert th.equal(mask1, mask2)
    assert th.allclose(batched1, batched2, rtol=1e-6, atol=1e-6)


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    data=st.data(),
)
def test_pack_tensor_equals_pack_tensors(B, N, F, data):
    """Test that pack_tensor produces the same result as pack_tensors for a single tensor."""
    mask = data.draw(bool_tensors(shape=(B, N)))
    if not mask.any():
        i = data.draw(st.integers(0, B - 1))
        j = data.draw(st.integers(0, N - 1))
        mask[i, j] = True

    batched = data.draw(float_tensors(shape=(B, N, F), elements=DEFAULT_FLOAT_ELEMENTS))

    print(mask.shape)
    print(batched.shape)

    cu1, (packed1,) = pack_tensors(mask, batched)
    cu2, packed2 = pack_tensor(mask, batched)

    assert th.equal(cu1, cu2)
    assert th.allclose(packed1, packed2, rtol=1e-6, atol=1e-6)


# Test pack_arrays and unpack_arrays
# Testing identical behavior to pack_tensors and unpack_tensors

@given(cu_and_packed=cu_seqlens_and_packed())
def test_unpack_arrays_equals_unpack_tensors(cu_and_packed):
    """Test that unpack_arrays produces the same result as unpack_tensors for a single tensor."""
    cu_seqlens, packed = cu_and_packed
    mask1, (batched1,) = unpack_tensors(cu_seqlens, packed, max_length=None)
    # Convert to numpy
    cu_np = cu_seqlens.numpy()
    packed_np = packed.numpy()
    mask2_np, (batched2_np,) = unpack_arrays(cu_np, packed_np, max_length=None)
    mask2 = th.from_numpy(mask2_np)
    batched2 = th.from_numpy(batched2_np)

    assert th.equal(mask1, mask2)
    assert th.allclose(batched1, batched2, rtol=1e-6, atol=1e-6)


@given(
    B=batch_sizes,
    N=lengths,
    F=feat_dims,
    data=st.data(),
)
def test_pack_arrays_equals_pack_tensors(B, N, F, data):
    """Test that pack_arrays produces the same result as pack_tensors for a single tensor."""
    mask = data.draw(bool_tensors(shape=(B, N)))
    if not mask.any():
        i = data.draw(st.integers(0, B - 1))
        j = data.draw(st.integers(0, N - 1))
        mask[i, j] = True

    batched = data.draw(float_tensors(shape=(B, N, F), elements=DEFAULT_FLOAT_ELEMENTS))

    cu1, (packed1,) = pack_tensors(mask, batched)
    # Convert to numpy
    mask_np = mask.numpy()
    batched_np = batched.numpy()
    cu2_np, (packed2_np,) = pack_arrays(mask_np, batched_np)
    cu2 = th.from_numpy(cu2_np)
    packed2 = th.from_numpy(packed2_np)

    assert th.equal(cu1, cu2)
    assert th.allclose(packed1, packed2, rtol=1e-6, atol=1e-6)


def test_get_packed_mean_aggregation_scalar():
    packed = th.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cu_seqlens = th.tensor([0, 2, 5, 6], dtype=th.int32)

    means = get_packed_mean_aggregation(packed, cu_seqlens)

    expected = th.tensor([
        1.5,  # mean([1, 2])
        4.0,  # mean([3, 4, 5])
        6.0,  # mean([6])
    ])

    assert th.allclose(means, expected)


def test_get_packed_mean_aggregation_feature_tensor():
    packed = th.tensor([
        [1.0, 10.0],
        [3.0, 30.0],
        [5.0, 50.0],
        [7.0, 70.0],
        [9.0, 90.0],
    ])

    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)

    means = get_packed_mean_aggregation(packed, cu_seqlens)

    expected = th.tensor([
        [2.0, 20.0],
        [7.0, 70.0],
    ])

    assert th.allclose(means, expected)


@given(cu_and_packed=cu_seqlens_and_packed())
def test_get_packed_mean_aggregation_matches_reference(cu_and_packed):
    cu_seqlens, packed = cu_and_packed

    expected = th.stack(
        [
            packed[start:end].mean(dim=0)
            for start, end in zip(
            cu_seqlens[:-1].tolist(),
            cu_seqlens[1:].tolist(),
            strict=False,
        )
        ],
        dim=0,
    )

    actual = get_packed_mean_aggregation(packed, cu_seqlens)

    assert actual.shape == expected.shape
    assert th.allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_get_packed_sum_aggregation_scalar():
    packed = th.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cu_seqlens = th.tensor([0, 2, 5, 6], dtype=th.int32)

    sums = get_packed_sum_aggregation(packed, cu_seqlens)

    expected = th.tensor([
        3.0,  # sum([1, 2])
        12.0,  # sum([3, 4, 5])
        6.0,  # sum([6])
    ])

    assert th.allclose(sums, expected)


def test_get_packed_sum_aggregation_feature_tensor():
    packed = th.tensor([
        [1.0, 10.0],
        [3.0, 30.0],
        [5.0, 50.0],
        [7.0, 70.0],
        [9.0, 90.0],
    ])

    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32)

    sums = get_packed_sum_aggregation(packed, cu_seqlens)

    expected = th.tensor([
        [4.0, 40.0],
        [21.0, 210.0],
    ])

    assert th.allclose(sums, expected)


@given(cu_and_packed=cu_seqlens_and_packed())
def test_get_packed_sum_aggregation_matches_reference(cu_and_packed):
    cu_seqlens, packed = cu_and_packed

    expected = th.stack(
        [
            packed[start:end].sum(dim=0)
            for start, end in zip(
            cu_seqlens[:-1].tolist(),
            cu_seqlens[1:].tolist(),
            strict=False,
        )
        ],
        dim=0,
    )

    actual = get_packed_sum_aggregation(packed, cu_seqlens)

    assert actual.shape == expected.shape
    assert th.allclose(actual, expected, rtol=1e-5, atol=1e-5)
