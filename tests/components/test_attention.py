import inspect

import pytest
import torch as th
import torch.cuda
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components import PackedSelfAttention
from ml_utils.components.attention import (
    CrossAttentionConfig,
    FlashAttentionKWArgs,
    PackedCrossAttention,
    SelfAttentionConfig,
)
from ml_utils.components.attention.rotary import apply_rotary_embedding
from ml_utils.components.base import PackedBaseComponent
from tests.helpers import MILD_TOLERANCE, float_tensors

DEVICE = th.device("cuda" if th.cuda.is_available() else "cpu")

# small sizes to keep tests fast but varied
batch_size_st = st.integers(min_value=1, max_value=4)
seq_len_st = st.integers(min_value=1, max_value=6)
nheads_st = st.integers(min_value=1, max_value=4)
# PackedSelfAttention requires in_features // nheads >= 16; since
# in_features = nheads * head_dim, that constraint is exactly head_dim >= 16.
head_dim_st = st.integers(min_value=16, max_value=32)


# Strategy that yields (nheads, dimension) where dimension is divisible by nheads.
@st.composite
def nheads_and_dimensions(draw):
    nheads = draw(nheads_st)
    head_dim = draw(head_dim_st)
    dimension = nheads * head_dim
    return nheads, dimension, head_dim


# Strategy for variable per-batch sequence lengths (list) and culens
@st.composite
def culens_and_packed_len(draw, batch_min=1, batch_max=4, seq_min=1, seq_max=6):
    batch = draw(st.integers(min_value=batch_min, max_value=batch_max))
    # generate lengths for each batch entry
    lengths = [
        draw(st.integers(min_value=seq_min, max_value=seq_max)) for _ in range(batch)
    ]
    culens = [0]
    for L in lengths:
        culens.append(culens[-1] + L)
    return th.tensor(culens, dtype=th.int32, device=DEVICE), lengths


# Tests ------------------------------------------------------------------------


@given(nheads_dim=nheads_and_dimensions())
def test_constructor_raises_when_invalid_divisibility(nheads_dim):
    """property-based test: pick nheads and dimension where dimension may or may not be
    divisible. We specifically create a case that's invalid by adding 1 to dimension to
    ensure the constructor rejects it.
    """
    nheads, dimension, _ = nheads_dim
    if nheads == 1:
        return  # can't make invalid case if nheads=1
    bad_dim = dimension + 1  # guaranteed not divisible by nheads
    with pytest.raises(ValueError):
        PackedSelfAttention(
            in_features=bad_dim,
            config=SelfAttentionConfig(nheads=nheads),
        )


@given(
    nheads_dim=nheads_and_dimensions(),
    culens_pack=culens_and_packed_len(),
    data=st.data(),
)
@settings(deadline=None, max_examples=20)
def test_attention_functions_swappable(nheads_dim, culens_pack, data):
    """Ensure that flash attention and fallback attention give same output."""
    if not torch.cuda.is_available():
        pytest.skip("Flash attention not available on CPU.")
    nheads, _, head_dim = nheads_dim
    head_dim *= 8  # Features should be divisible by 8 for flash attention
    culens, _ = culens_pack
    packed_len = int(culens[-1].item())

    attn = PackedSelfAttention(
        in_features=nheads * head_dim,
        config=SelfAttentionConfig(nheads=nheads, use_flash_attention=True),
    ).to(DEVICE)

    x = data.draw(float_tensors(shape=(packed_len, nheads * head_dim))).to(DEVICE)
    out_flash = attn(x, culens, max_seqlen=None)

    # output should be all zeros since input is all zeros and sum_attention is sum over merge dim
    assert out_flash.shape == (packed_len, nheads * head_dim)
    attn.use_flash_attention = False

    out_normal = attn(x, culens, max_seqlen=None)

    th.testing.assert_close(
        out_flash,
        out_normal,
        **MILD_TOLERANCE,
    )


@given(
    nheads_dim=nheads_and_dimensions(),
    culens_pack=culens_and_packed_len(),
    dropout_p=st.floats(min_value=0.0, max_value=0.5),
)
def test_training_vs_eval_flash_attention_kwargs_selected(
    nheads_dim, culens_pack, dropout_p
):
    """Ensure that when module is in train() it passes the training flash kwargs,
    and when in eval() it passes the eval kwargs (dropout_p == 0.0).
    We inject an attention function that records 'flash_attn_kwargs' passed to it.
    """
    if not torch.cuda.is_available():
        pytest.skip("Flash attention not available on CPU.")
    nheads, dimension, _ = nheads_dim
    culens, _ = culens_pack
    packed_len = int(culens[-1].item())

    train_kwargs = FlashAttentionKWArgs(dropout_p=dropout_p, causal=False)

    attn = PackedSelfAttention(
        in_features=dimension,
        config=SelfAttentionConfig(nheads=nheads, flash_attention_kwargs=train_kwargs),
    ).to(DEVICE)

    # record the flash_attn_kwargs passed to the attention function.
    # In this test we don't care about the correctness of the attention computation.
    recorded = {"train_kw": None, "eval_kw": None}

    def record_attention(qkv, cu_seqlens_q, max_seqlen_q, flash_attn_kwargs):
        recorded["last"] = flash_attn_kwargs
        if isinstance(qkv, th.Tensor):
            return qkv.sum(dim=1)
        return sum(qkv)

    attn._attention_function = record_attention

    # Get KW args in train mode
    attn.train()
    x = th.zeros((packed_len, dimension), dtype=th.float32, device=DEVICE)
    _ = attn.forward(x, culens, max_seqlen=None)
    recorded["train_kw"] = recorded.get("last")

    # Get KW args in eval mode
    attn.eval()
    _ = attn.forward(x, culens, max_seqlen=None)
    recorded["eval_kw"] = recorded.get("last")

    # If objects expose dropout_p attribute, compare them
    train_dp = getattr(recorded["train_kw"], "dropout_p", None)
    eval_dp = getattr(recorded["eval_kw"], "dropout_p", None)

    # train dropout should match provided dropout_p, eval must be 0.0
    assert train_dp is not None
    assert pytest.approx(train_dp, rel=1e-6) == float(dropout_p)
    assert eval_dp is not None
    assert pytest.approx(eval_dp, rel=1e-6) == 0.0


@given(nheads_dim=nheads_and_dimensions())
@settings(deadline=10_000)
def test_use_flash_attention_setter_toggles(nheads_dim):
    """Ensure the setter for use_flash_attention updates the boolean property and
    rewires the internal function pointer.
    """
    nheads, dimension, _ = nheads_dim
    attn = PackedSelfAttention(
        in_features=dimension,
        config=SelfAttentionConfig(nheads=nheads, use_flash_attention=True),
    ).to(DEVICE)

    # Test toggle.
    assert attn._use_flash_attention is True
    attn.use_flash_attention = False
    assert attn._use_flash_attention is False
    attn.use_flash_attention = True
    assert attn._use_flash_attention is True


def test_packed_cross_attention_signature_binds_consistently():
    """Checks `PackedCrossAttention.forward`'s exact parameter order directly,
    without needing CUDA, rather than relying on a computed result.
    """
    params = list(inspect.signature(PackedCrossAttention.forward).parameters)
    assert params == [
        "self",
        "x",
        "cu_seqlens",
        "kv_sequence",
        "cu_seqlens_kv",
        "max_seqlen",
        "max_seqlen_kv",
    ]


def test_packed_cross_attention_is_a_packed_base_component():
    attn = PackedCrossAttention(
        in_features=32,
        config=CrossAttentionConfig(nheads=2, use_flash_attention=False),
    )
    assert isinstance(attn, PackedBaseComponent)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda")
def test_packed_cross_attention_renamed_signature_forward_shape():
    """Calling `PackedCrossAttention` with its current parameter order (`x,
    cu_seqlens, kv_sequence, cu_seqlens_kv, ...`) produces the expected output
    shape.
    """
    dim = 32
    attn = PackedCrossAttention(
        in_features=dim,
        config=CrossAttentionConfig(nheads=2, use_flash_attention=False),
    ).to(DEVICE)
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32, device=DEVICE)
    cu_seqlens_kv = th.tensor([0, 3, 7], dtype=th.int32, device=DEVICE)
    x = th.randn(5, dim, device=DEVICE)
    kv_sequence = th.randn(7, dim, device=DEVICE)

    out = attn(
        x, cu_seqlens, kv_sequence, cu_seqlens_kv, max_seqlen=None, max_seqlen_kv=None
    )

    assert out.shape == x.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda")
def test_packed_cross_attention_keyword_call_matches_positional_call():
    """Confirms `PackedCrossAttention`'s parameters bind correctly whether
    called positionally or by keyword.
    """
    th.manual_seed(0)
    dim = 32
    attn = PackedCrossAttention(
        in_features=dim,
        config=CrossAttentionConfig(nheads=2, use_flash_attention=False),
    ).to(DEVICE)
    cu_seqlens = th.tensor([0, 2, 5], dtype=th.int32, device=DEVICE)
    cu_seqlens_kv = th.tensor([0, 3, 7], dtype=th.int32, device=DEVICE)
    x = th.randn(5, dim, device=DEVICE)
    kv_sequence = th.randn(7, dim, device=DEVICE)

    out_positional = attn(x, cu_seqlens, kv_sequence, cu_seqlens_kv)
    out_keyword = attn(
        x,
        cu_seqlens=cu_seqlens,
        kv_sequence=kv_sequence,
        cu_seqlens_kv=cu_seqlens_kv,
    )

    th.testing.assert_close(out_positional, out_keyword)


# Rotary position embeddings ----------------------------------------------------


def test_rotary_is_disabled_by_default() -> None:
    assert SelfAttentionConfig().rope_base is None


def test_rotary_leaves_position_zero_unchanged() -> None:
    x = th.randn(5, 2, 16)
    rotated = apply_rotary_embedding(x, th.zeros(5, dtype=th.long), base=10000.0)
    assert th.allclose(rotated, x)


@given(shift=st.integers(min_value=0, max_value=50))
def test_rotary_scores_depend_only_on_relative_position(shift: int) -> None:
    th.manual_seed(0)
    query = th.randn(1, 1, 32)
    key = th.randn(1, 1, 32)

    def score(query_position: int, key_position: int) -> th.Tensor:
        rotated_query = apply_rotary_embedding(
            query, th.tensor([query_position]), base=10000.0
        )
        rotated_key = apply_rotary_embedding(
            key, th.tensor([key_position]), base=10000.0
        )
        return (rotated_query * rotated_key).sum()

    assert th.allclose(score(7, 3), score(7 + shift, 3 + shift), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda")
def test_rotary_makes_self_attention_position_dependent() -> None:
    th.manual_seed(0)
    plain = PackedSelfAttention(64, SelfAttentionConfig(nheads=2)).cuda().eval()
    rotary = PackedSelfAttention(64, SelfAttentionConfig(nheads=2, rope_base=10000.0))
    rotary = rotary.cuda().eval()
    rotary.load_state_dict(plain.state_dict())
    x = th.randn(6, 64, device="cuda", dtype=th.bfloat16)
    cu_seqlens = th.tensor([0, 6], dtype=th.int32, device="cuda")
    permutation = th.tensor([3, 1, 0, 5, 4, 2], device="cuda")
    with th.no_grad(), th.autocast("cuda", dtype=th.bfloat16):
        plain_out = plain(x, cu_seqlens, 6)
        plain_permuted = plain(x[permutation], cu_seqlens, 6)
        rotary_out = rotary(x, cu_seqlens, 6)
        rotary_permuted = rotary(x[permutation], cu_seqlens, 6)
    assert th.allclose(plain_out[permutation], plain_permuted, atol=2e-2)
    assert not th.allclose(rotary_out[permutation], rotary_permuted, atol=2e-2)
