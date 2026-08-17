"""Utilities for handlind the different allowed qkv structures."""

from dataclasses import dataclass
from typing import cast

import jaxtyping as jt
import torch as th

from ml_utils.torch_utils.types import AllPackedQKVTypes, PackedMHATensor


@dataclass(frozen=True)
class FlashAttentionKWArgs:
    """Structure of keyword arguments to pass into varlen_attn functions.

    These are the common arguments that will generally stay fixed during training.

    Attributes:
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive
            modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local
            attention.
        softcap: float. Anything > 0 activates softcapping attention.
        deterministic: bool. Whether to use the deterministic implementation of the
            backward pass, which is slightly slower and uses more memory. The forward
            pass is always deterministic.

    """

    dropout_p: float = 0.0
    softmax_scale: float | None = None
    causal: bool = False
    window_size: tuple[int, int] = (-1, -1)  # -1 means infinite context window
    softcap: float = 0.0  # 0.0 means deactivated
    deterministic: bool = False


def combine_query_and_key_mask(
    query_mask: jt.Bool[th.Tensor, "batch query_len"],
    key_mask: jt.Bool[th.Tensor, "batch key_len"],
) -> jt.Float[th.Tensor, "batch query_len key_len"]:
    """Combines a query mask and a key mask into a single attention mask.

    Args:
        query_mask: A boolean tensor of shape (batch, query_len) indicating valid query
            positions.
        key_mask: A boolean tensor of shape (batch, key_len) indicating valid key
            positions.

    Returns:
        A boolean tensor of shape (batch, query_len, key_len) where True indicates that
        the corresponding query-key pair is valid (i.e., both query and key positions
        are valid).
    """
    query_mask = query_mask.unsqueeze(2)
    key_mask = key_mask.unsqueeze(1)
    return query_mask & key_mask


def convert_qkv_to_tuple(
    qkv: AllPackedQKVTypes,
) -> tuple[PackedMHATensor, PackedMHATensor, PackedMHATensor]:
    """Utility to convert qkv to tuple of tensor layout.

    Currently flash-attn-4 only accepts the non-packed layout for flash-attn.
    This function converts `qkv` from any of the accepted input formats into that
    layout.

    Args:
        qkv: The Query, Key, and Value tensors in any of the accepted formats.

    Returns:
        Tuple containing q, k, v tensors of shape (packed_length nheads dimension).
    """
    if isinstance(qkv, tuple) and len(qkv) == 3:
        return qkv
    if isinstance(qkv, tuple) and len(qkv) == 2:
        q = qkv[0]
        k_with_extra_dim, v_with_extra_dim = qkv[1].chunk(2, dim=1)  # gets (L, 1, H, D)
        return q, k_with_extra_dim.squeeze(1), v_with_extra_dim.squeeze(1)
    q_with_extra_dim, k_with_extra_dim, v_with_extra_dim = qkv.chunk(3, dim=1)
    return (
        q_with_extra_dim.squeeze(1),
        k_with_extra_dim.squeeze(1),
        v_with_extra_dim.squeeze(1),
    )


def get_qkv_dtype(qkv: AllPackedQKVTypes) -> th.dtype:
    """Utility function to get the dtype of the qkv tensors.

    Args:
        qkv: The Query, Key, and Value tensors.
            They can either be grouped together as three separate tensors in a tuple,
            or kv can be merged into a single tensor, or all qkv can be merged into a
            single tensor.

            Non-merged tensors should have size: (packed_length nheads dimension).
            Merged tensors should have size: (packed_length n_merge nheads dimension).

    Returns:
        The dtype of the qkv tensors.

    """
    if isinstance(qkv, tuple):
        return qkv[0].dtype
    if isinstance(qkv, th.Tensor):
        return qkv.dtype
    raise ValueError(f"get_qkv_dtype received unexpected input: {type(qkv)}")


def transform_qkv_to_bfloat16(
    qkv: AllPackedQKVTypes,
) -> AllPackedQKVTypes:
    """Utility function to convert qkv tensors to bfloat16.

    Args:
        qkv: The Query, Key, and Value tensors.
            They can either be grouped together as three separate tensors in a tuple,
            or kv can be merged into a single tensor, or all qkv can be merged into a
            single tensor.

            Non-merged tensors should have size: (packed_length nheads dimension).
            Merged tensors should have size: (packed_length n_merge nheads dimension).

    Returns:
        The qkv tensors converted to bfloat16.

    """
    if isinstance(qkv, tuple):
        return cast(
            "tuple[PackedMHATensor, PackedMHATensor, PackedMHATensor]",
            tuple(t.to(th.bfloat16) for t in qkv),
        )
    if isinstance(qkv, th.Tensor):
        return qkv.to(th.bfloat16)
    raise ValueError(
        f"transform_qkv_to_bfloat16 received unexpected input: {type(qkv)}"
    )
