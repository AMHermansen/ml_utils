"""Module for converting between packed and batched representations of data."""

from typing import cast

import jaxtyping as jt
import torch as th

from ml_utils.torch_utils.misc import is_increasing_sequence
from ml_utils.torch_utils.types import (
    CulensTensor,
    GeneralBatchedTensor,
    GeneralPackedTensor,
    MaskTensor,
)


def pack_tensors(
    mask: MaskTensor,
    *tensors: GeneralBatchedTensor,
) -> tuple[CulensTensor, tuple[GeneralPackedTensor, ...]]:
    """Pack tensors based on the provided mask.

    Args:
        mask: Boolean mask indicating valid entries. Shape (B, N).
        *tensors: Tensors to be packed. Each tensor should have shape (B, N, ..., F).

    Returns:
        cu_seqlens:
            Cumulative sequence lengths. Shape (B+1,).
        packed_tensors:
            Packed tensors with shape (total_valid_entries, ..., F).

    Raises:
        ValueError: If the mask is not of boolean type.
        ValueError: If any tensor is not at least 2-dimensional.
    """
    if mask.dtype != th.bool:
        raise ValueError(f"Mask must be of boolean type, but got {mask.dtype}.")
    packed_tensors = []
    for tensor in tensors:
        if len(tensor.shape) < 2:
            raise ValueError(
                f"Each tensor must be 2-dimensional, but got one-dimensional shape "
                f"{tensor.shape}."
            )
        batch_size, length, *_ = tensor.shape
        if mask.shape[0] != batch_size or mask.shape[1] != length:
            raise ValueError(
                f"Mask shape {mask.shape} must match tensor shape {tensor.shape} "
                "in the first two dimensions."
            )

        packed_tensor = tensor[mask]
        packed_tensors.append(packed_tensor)
    cu_seqlens = th.cumsum(
        th.cat(
            [
                th.zeros(1, device=mask.device, dtype=th.int32),
                mask.sum(dim=1),
            ],
            dim=0,
        ),
        dim=0,
    )
    # We really, really do not want cu_seqlens to not be increasing.
    # Leads to very hard to debug errors in flash attention.
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    return cu_seqlens, tuple(packed_tensors)


def pack_tensor(
    mask: MaskTensor,
    tensor: GeneralBatchedTensor,
) -> tuple[CulensTensor, GeneralPackedTensor]:
    """Pack a single tensor based on the provided mask.

    Provides a convenient wrapper around `pack_tensors` for a single tensor. To avoid
    unnecessary tuple packing/unpacking.

    Args:
        mask: Boolean mask indicating valid entries. Shape (B, N).
        tensor: Tensor to be packed. Should have shape (B, N, ..., F).

    Returns:
        cu_seqlens:
            Cumulative sequence lengths. Shape (B+1,).
        packed_tensor:
            Packed tensor with shape (total_valid_entries, ..., F).
    """
    cu_seqlens, (packed_tensor,) = pack_tensors(mask, tensor)
    return cu_seqlens, packed_tensor


def unpack_tensors(
    cu_seqlens: CulensTensor,
    *tensors: GeneralPackedTensor,
    max_length: int | None = None,
) -> tuple[MaskTensor, tuple[GeneralBatchedTensor, ...]]:
    """Unpack tensors based on the provided cumulative sequence lengths.

    Args:
        cu_seqlens: Cumulative sequence lengths. Shape (B+1,).
        *tensors: Tensors to be unpacked. Each tensor should have
            shape (total_valid_entries, F).
        max_length: Maximum length to pad the sequences to. If None, uses the
            maximum sequence length in the batch.

    Returns:
        mask:
            Boolean mask indicating valid entries. Shape (B, N).
        batched_tensors:
            Unpacked tensors with shape (B, N, ..., F).

    """
    # We really, really do not want cu_seqlens to not be increasing.
    # Leads to very hard to debug errors in flash attention.
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    if max_length is None:
        # Pyright gets confused about Number and int here.
        max_length = cast("int", th.diff(cu_seqlens).max().item())
        assert isinstance(max_length, int)
    batch_size = len(cu_seqlens) - 1
    mask = th.arange(max_length, device=cu_seqlens.device).unsqueeze(0) < th.diff(
        cu_seqlens
    ).unsqueeze(1)
    batched_tensors = []
    for tensor in tensors:
        feature_like_dims = tensor.shape[1:]
        batched_tensor = th.zeros(
            (batch_size, max_length, *feature_like_dims),
            device=tensor.device,
            dtype=tensor.dtype,
        )
        batched_tensor[mask] = tensor
        batched_tensors.append(batched_tensor)
    return mask, tuple(batched_tensors)


def unpack_tensor(
    cu_seqlens: CulensTensor,
    tensor: GeneralPackedTensor,
    *,
    max_length: int | None = None,
) -> tuple[MaskTensor, GeneralBatchedTensor]:
    """Unpack a single tensor based on the provided cumulative sequence lengths.

    Provides a convenient wrapper around `unpack_tensors` for a single tensor. To avoid
    unnecessary tuple packing/unpacking.

    Args:
        cu_seqlens: Cumulative sequence lengths. Shape (B+1,).
        tensor: Tensor to be unpacked. Should have shape (total_valid_entries, F).
        max_length: Maximum length to pad the sequences to. If None, uses the
            maximum sequence length in the batch. Keyword only to avoid confusion with
            unpack_tensors signature.

    Returns:
        mask:
            Boolean mask indicating valid entries. Shape (B, N).
        batched_tensor:
            Unpacked tensor with shape (B, N, ..., F).
    """
    mask, (batched_tensor,) = unpack_tensors(cu_seqlens, tensor, max_length=max_length)
    return mask, batched_tensor


def prepend_tokens_to_packed_tensor(
    packed_tensor: jt.Float[th.Tensor, " total_len *feature_dims"],
    cu_seqlens: CulensTensor,
    tokens: jt.Float[th.Tensor, " n_tokens *feature_dims"] | th.nn.Parameter,
) -> tuple[GeneralPackedTensor, CulensTensor]:
    """Prepends tokens to a packed sequence.

    Args:
        packed_tensor: The input packed sequence. Shape (total_len, *feature_dims).
        cu_seqlens: The cumulative sequence lengths. Shape (batch_size + 1,).
        tokens: The tokens to prepend. Shape (n_tokens, *feature_dims).

    Returns:
        tuple[PackedTensor, CulensTensor]: The new packed sequence and updated
            cumulative sequence lengths.
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    mask, (unpacked_tensors,) = unpack_tensors(cu_seqlens, packed_tensor)
    batch_size = len(cu_seqlens) - 1
    unpacked_shape = unpacked_tensors.shape
    tokens_expanded = tokens.unsqueeze(0).repeat(
        batch_size, 1, *[1] * (len(unpacked_shape) - 2)
    )
    new_unpacked = th.cat([tokens_expanded, unpacked_tensors], dim=1)
    mask_new = th.cat(
        [
            th.ones((batch_size, tokens.shape[0]), dtype=th.bool, device=mask.device),
            mask,
        ],
        dim=1,
    )
    new_cu_seqlens, (new_packed_tensor,) = pack_tensors(mask_new, new_unpacked)
    assert is_increasing_sequence(new_cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    return new_packed_tensor, new_cu_seqlens


def remove_tokens_from_packed_tensor(
    packed_tensor: jt.Float[th.Tensor, " total_len *feature_dims"],
    cu_seqlens: CulensTensor,
    n_tokens: int,
) -> tuple[GeneralPackedTensor, CulensTensor]:
    """Removes tokens from the start of a packed sequence.

    Args:
        packed_tensor: The input packed sequence. Shape (total_len, *feature_dims).
        cu_seqlens: The cumulative sequence lengths. Shape (batch_size + 1,).
        n_tokens: The number of tokens to remove from the start of each sequence.

    Returns:
        tuple[PackedTensor, CulensTensor]: The new packed sequence and updated
            cumulative sequence lengths.
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    mask, (unpacked_tensors,) = unpack_tensors(cu_seqlens, packed_tensor)
    unpacked_shape = unpacked_tensors.shape
    if n_tokens >= unpacked_shape[1]:
        raise ValueError(
            f"Cannot remove {n_tokens} tokens from sequences of length "
            f"{unpacked_shape[1]}."
        )
    new_unpacked = unpacked_tensors[:, n_tokens:, ...]
    mask_new = mask[:, n_tokens:]
    new_cu_seqlens, (new_packed_tensor,) = pack_tensors(mask_new, new_unpacked)
    assert is_increasing_sequence(new_cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    return new_packed_tensor, new_cu_seqlens


def remove_last_tokens_from_packed_tensor(
    packed_tensor: jt.Float[th.Tensor, " total_len *feature_dims"],
    cu_seqlens: CulensTensor,
    n_tokens: int = 1,
) -> tuple[GeneralPackedTensor, CulensTensor]:
    """Removes tokens from the end of each sequence in a packed tensor.

    Mirror of `remove_tokens_from_packed_tensor`, which strips tokens from the start.

    Args:
        packed_tensor: The input packed sequence. Shape (total_len, *feature_dims).
        cu_seqlens: The cumulative sequence lengths. Shape (batch_size + 1,).
        n_tokens: The number of tokens to remove from the end of each sequence.

    Returns:
        tuple[PackedTensor, CulensTensor]: The new packed sequence and updated
            cumulative sequence lengths.

    Raises:
        ValueError: If removing `n_tokens` would leave any sequence empty.
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    lengths = th.diff(cu_seqlens)
    if bool((lengths - n_tokens < 1).any()):
        raise ValueError(
            f"Cannot remove {n_tokens} trailing tokens; it would leave a sequence with "
            f"fewer than one token (minimum length is {int(lengths.min().item())})."
        )
    _mask, (unpacked_tensors,) = unpack_tensors(cu_seqlens, packed_tensor)
    max_len = unpacked_tensors.shape[1]
    new_lengths = lengths - n_tokens
    positions = th.arange(max_len, device=cu_seqlens.device).unsqueeze(0)
    keep = positions < new_lengths.unsqueeze(1)
    new_cu_seqlens, (new_packed_tensor,) = pack_tensors(keep, unpacked_tensors)
    assert is_increasing_sequence(new_cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    return new_packed_tensor, new_cu_seqlens


def select_packed_sequences(
    sequence_mask: jt.Bool[th.Tensor, " batch_size"],
    cu_seqlens: CulensTensor,
    *tensors: GeneralPackedTensor,
) -> tuple[CulensTensor, tuple[GeneralPackedTensor, ...]]:
    """Selects a subset of whole sequences from a packed representation.

    Unlike `pack_tensors`/`get_masked_cu_seqlens` (which mask individual *items*
    within sequences, keeping every sequence's slot even if it becomes empty), this
    drops entire sequences that `sequence_mask` marks `False` - the resulting
    `cu_seqlens` has `sequence_mask.sum() + 1` entries, not `len(cu_seqlens)`. Use
    this when a whole sequence should be skipped upstream of an encoder (e.g. so no
    compute is wasted on sequences that will be discarded downstream), rather than
    encoded as a degenerate empty entry.

    Args:
        sequence_mask: Boolean mask over sequences. Shape (batch_size,), where
            `batch_size == len(cu_seqlens) - 1`.
        cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,).
        *tensors: Packed tensors to select from. Each of shape
            (total_len, *feature_dims).

    Returns:
        tuple[CulensTensor, tuple[GeneralPackedTensor, ...]]:
            New cumulative sequence lengths for the selected sequences, shape
                (sequence_mask.sum() + 1,).
            The selected packed tensors, one per input tensor.

    Raises:
        ValueError: If `sequence_mask`'s length does not match the number of
            sequences described by `cu_seqlens`.
    """
    if len(sequence_mask) != len(cu_seqlens) - 1:
        raise ValueError(
            f"sequence_mask must have length {len(cu_seqlens) - 1} "
            f"(len(cu_seqlens) - 1), but got {len(sequence_mask)}."
        )
    item_mask, unpacked_tensors = unpack_tensors(cu_seqlens, *tensors)
    selected_item_mask = item_mask[sequence_mask]
    selected_tensors = tuple(tensor[sequence_mask] for tensor in unpacked_tensors)
    new_cu_seqlens, selected_packed_tensors = pack_tensors(
        selected_item_mask, *selected_tensors
    )
    return new_cu_seqlens, selected_packed_tensors


def get_packed_position_ids(
    cu_seqlens: CulensTensor,
) -> jt.Int[th.Tensor, " total_seqlen"]:
    """Compute per-token position indices that reset at each sequence boundary.

    For ``cu_seqlens = [0, 3, 5]`` this returns ``[0, 1, 2, 0, 1]``.

    Args:
        cu_seqlens: The cumulative sequence lengths. Shape (batch_size + 1,).

    Returns:
        Int tensor of shape (total_seqlen,) giving the 0-based index of each token
        within its own sequence.
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    lengths = th.diff(cu_seqlens)
    total = int(cu_seqlens[-1].item())
    arange = th.arange(total, device=cu_seqlens.device)
    segment_starts = th.repeat_interleave(cu_seqlens[:-1], lengths)
    return (arange - segment_starts).to(th.long)


def get_packed_permutation(
    cu_seqlens: CulensTensor,
    generator: th.Generator | None = None,
) -> jt.Int[th.Tensor, " total_seqlen"]:
    """Compute a gather index that randomly permutes tokens within each sequence.

    Indexing a packed tensor with the returned index (``packed[perm]``) applies an
    independent random permutation to each sequence while leaving `cu_seqlens`
    unchanged (segment boundaries are preserved).

    Args:
        cu_seqlens: The cumulative sequence lengths. Shape (batch_size + 1,).
        generator: Optional random generator. If provided it must live on the same
            device as `cu_seqlens`.

    Returns:
        Int gather index of shape (total_seqlen,).
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    lengths = th.diff(cu_seqlens)
    total = int(cu_seqlens[-1].item())
    batch_size = len(cu_seqlens) - 1
    segment_ids = th.repeat_interleave(
        th.arange(batch_size, device=cu_seqlens.device), lengths
    )
    # rand in [0, 1) keeps each segment's keys within [segment_id, segment_id + 1),
    # so argsort sorts randomly within a segment without mixing across segments.
    rand = th.rand(total, generator=generator, device=cu_seqlens.device)
    keys = segment_ids.to(rand.dtype) + rand
    return th.argsort(keys).to(th.long)


def get_masked_cu_seqlens(
    cu_seqlens: CulensTensor, mask: jt.Bool[th.Tensor, " total_seqlen"]
) -> CulensTensor:
    """Get cumulative sequence lengths after applying a mask.

    Args:
        cu_seqlens: The original cumulative sequence lengths. Shape (B+1,).
        mask: Boolean mask indicating valid entries. Shape (total_seqlen).

    Returns:
        CulensTensor: The new cumulative sequence lengths after applying the mask.
    """
    assert is_increasing_sequence(cu_seqlens), (
        "cu_seqlens must be an increasing sequence"
    )
    cumulative_number_of_masked_elements = th.cat([
        th.zeros(1, device=mask.device, dtype=th.int32),
        th.cumsum(
            mask.to(dtype=th.int32),
            dim=0,
        ),
    ])
    return cumulative_number_of_masked_elements[cu_seqlens].to(dtype=th.int32)


def get_packed_sum_aggregation(
    packed_values: jt.Float[th.Tensor, " total_len ..."],
    cu_seqlens: CulensTensor,
) -> th.Tensor:
    """Computes sum aggregation over packed sequences.

    Args:
        packed_values: Values to be aggregated along sequences. Shape (total_len, ...).
        cu_seqlens: Cumulative sequence lengths. Shape (B+1,).

    Returns:
        th.Tensor: The sum aggregation over packed sequences.
    """
    lengths = th.diff(cu_seqlens)
    batch_size = len(lengths)
    segment_ids = th.repeat_interleave(
        th.arange(batch_size, device=packed_values.device), lengths
    )
    sums = th.zeros(
        (batch_size, *packed_values.shape[1:]),
        dtype=packed_values.dtype,
        device=packed_values.device,
    )
    sums.index_add_(0, segment_ids, packed_values)
    return sums


def get_packed_mean_aggregation(
    packed_values: jt.Float[th.Tensor, " total_len ..."],
    cu_seqlens: CulensTensor,
) -> th.Tensor:
    """Computes mean aggregation over packed sequences.

    Args:
        packed_values: Values to be aggregated along sequences. Shape (total_len, ...).
        cu_seqlens: Cumulative sequence lengths. Shape (B+1,).

    Returns:
        th.Tensor: The mean aggregation over packed sequences.
    """
    lengths = th.diff(cu_seqlens)
    sums = get_packed_sum_aggregation(packed_values, cu_seqlens)

    safe_lengths = lengths.clamp(min=1).view((-1,) + (1,) * (packed_values.ndim - 1))
    return sums / safe_lengths


def get_packed_mean_loss(
    packed_losses: jt.Float[th.Tensor, " total_len"],
    cu_seqlens: CulensTensor,
) -> th.Tensor:
    """Compute the combined mean loss from packed losses.

    Args:
        packed_losses: The packed losses for each valid entry. Shape (total_len,).
        cu_seqlens: The cumulative sequence lengths. Shape (B+1,).

    Returns:
        th.Tensor: The combined mean loss as a scalar tensor.
    """
    weighted_losses = get_packed_mean_aggregation(packed_losses, cu_seqlens)
    return th.mean(weighted_losses)
