"""Causality of the packed flash attention backends."""

from collections.abc import Callable

import pytest
import torch as th
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ml_utils.components.attention import (
    FlashAttentionKWArgs,
    common_flash_attention_interface,
    torch_flash_attention_interface,
)

pytestmark = pytest.mark.skipif(
    not th.cuda.is_available(), reason="Packed flash attention backends need CUDA."
)

NUM_HEADS = 2
HEAD_DIM = 16
BF16_ATOL = 2e-2

PackedBackend = Callable[..., th.Tensor]

lengths_st = st.lists(st.integers(min_value=2, max_value=12), min_size=1, max_size=4)


def _flash_attn_backend() -> PackedBackend:
    """Return the flash-attn interface or skip when flash-attn is unavailable.

    The public name resolves to the torch fallback when flash-attn cannot be
    imported, so availability is checked explicitly.
    """
    pytest.importorskip("flash_attn.cute")
    return common_flash_attention_interface


@pytest.fixture(params=["torch_fallback", "flash_attn"])
def backend(request: pytest.FixtureRequest) -> PackedBackend:
    """Packed attention backend under test."""
    if request.param == "torch_fallback":
        return torch_flash_attention_interface
    return _flash_attn_backend()


def _make_packed_inputs(
    lengths: list[int], seed: int
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Random packed q, k, v and cu_seqlens for the given sequence lengths."""
    generator = th.Generator(device="cuda").manual_seed(seed)
    total_length = sum(lengths)
    query, key, value = (
        th.randn(
            total_length,
            NUM_HEADS,
            HEAD_DIM,
            device="cuda",
            dtype=th.bfloat16,
            generator=generator,
        )
        for _ in range(3)
    )
    cu_seqlens = th.tensor(
        [0, *th.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=th.int32
    )
    return query, key, value, cu_seqlens


def _reference_causal_attention(
    query: th.Tensor, key: th.Tensor, value: th.Tensor, cu_seqlens: th.Tensor
) -> th.Tensor:
    """Per-sequence scaled_dot_product_attention with a causal mask."""
    outputs = []
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        query_seq, key_seq, value_seq = (
            tensor[start:end].transpose(0, 1) for tensor in (query, key, value)
        )
        output = th.nn.functional.scaled_dot_product_attention(
            query_seq, key_seq, value_seq, is_causal=True
        )
        outputs.append(output.transpose(0, 1))
    return th.cat(outputs)


def _run(
    backend: PackedBackend,
    query: th.Tensor,
    key: th.Tensor,
    value: th.Tensor,
    cu_seqlens: th.Tensor,
) -> th.Tensor:
    return backend(
        (query, key, value),
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=int(th.diff(cu_seqlens).max().item()),
        flash_attn_kwargs=FlashAttentionKWArgs(causal=True),
    )


@settings(
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(lengths=lengths_st, seed=st.integers(min_value=0, max_value=1000))
def test_causal_output_matches_reference(
    backend: PackedBackend, lengths: list[int], seed: int
) -> None:
    """Causal packed attention equals per-sequence causal SDPA."""
    query, key, value, cu_seqlens = _make_packed_inputs(lengths, seed)
    output = _run(backend, query, key, value, cu_seqlens)
    expected = _reference_causal_attention(query, key, value, cu_seqlens)
    th.testing.assert_close(output.float(), expected.float(), atol=BF16_ATOL, rtol=0)


@settings(
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(lengths=lengths_st, seed=st.integers(min_value=0, max_value=1000))
def test_causal_output_ignores_later_tokens(
    backend: PackedBackend, lengths: list[int], seed: int
) -> None:
    """Changing the last token of each sequence leaves earlier outputs unchanged."""
    query, key, value, cu_seqlens = _make_packed_inputs(lengths, seed)
    output = _run(backend, query, key, value, cu_seqlens)

    last_indices = cu_seqlens[1:] - 1
    perturbed_query, perturbed_key, perturbed_value = (
        tensor.clone() for tensor in (query, key, value)
    )
    for tensor in (perturbed_query, perturbed_key, perturbed_value):
        tensor[last_indices] += 1.0
    perturbed_output = _run(
        backend, perturbed_query, perturbed_key, perturbed_value, cu_seqlens
    )

    earlier_positions = th.ones(query.shape[0], dtype=th.bool, device="cuda")
    earlier_positions[last_indices] = False
    th.testing.assert_close(
        perturbed_output[earlier_positions].float(),
        output[earlier_positions].float(),
        atol=0,
        rtol=0,
    )
