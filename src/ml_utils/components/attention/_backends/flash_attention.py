import torch as th
from flash_attn.cute import flash_attn_varlen_func

from ml_utils.torch_utils.types import (
    AllPackedQKVTypes,
    CulensTensor,
    PackedMHATensor,
)
from ml_utils.utils import exists

from ._utils import (
    FlashAttentionKWArgs,
    convert_qkv_to_tuple,
    get_qkv_dtype,
    transform_qkv_to_bfloat16,
)


def common_flash_attention_interface(
    qkv: AllPackedQKVTypes,
    *,
    cu_seqlens_q: CulensTensor,
    cu_seqlens_k: CulensTensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    flash_attn_kwargs: FlashAttentionKWArgs | None = None,
) -> PackedMHATensor:
    """Args:
        qkv: The Query, Key, and Value tensors.
            They can either be grouped together as three separate tensors in a tuple,
            or kv can be merged into a single tensor, or all qkv can be merged into a
            single tensor.

            Non-merged tensors should have size: (packed_length nheads dimension).
            Merged tensors should have size: (packed_length n_merge nheads dimension).
        cu_seqlens_q: Cumulative sequence lengths for the queries.
        cu_seqlens_k: Cumulative sequence lengths for the keys/values.
            If None, then cu_seqlens_q is used (i.e., self-attention).
        max_seqlen_q: Maximum sequence length for the queries. If None, it will be
            inferred from cu_seqlens_q.
        max_seqlen_k: Maximum sequence length for the keys/values. If None, it will be
            inferred from cu_seqlens_k (or cu_seqlens_q if cu_seqlens_k is None).
        flash_attn_kwargs: Keyword arguments for the flash attention implementation.

    Returns:
        partial application of the correct flash attention implementation, with
        the provided qkv and cu_seqlens_q / cu_seqlens_k.

    """
    flash_attn_kwargs = (
        flash_attn_kwargs if exists(flash_attn_kwargs) else FlashAttentionKWArgs()
    )
    # Ensure cu_seqlens_q is int32, as required by flash attention.
    if cu_seqlens_q.dtype != th.int32:
        cu_seqlens_q = cu_seqlens_q.to(th.int32)

    original_qkv_type = get_qkv_dtype(qkv)
    if original_qkv_type not in {th.float16, th.bfloat16}:
        qkv = transform_qkv_to_bfloat16(qkv)

    if max_seqlen_q is None:
        max_seqlen_q = int(th.max(th.diff(cu_seqlens_q)).item())
    if cu_seqlens_k is None:
        cu_seqlens_k = cu_seqlens_q
    if max_seqlen_k is None:
        max_seqlen_k = int(th.max(th.diff(cu_seqlens_k)).item())

    # Ensure cu_seqlens_k is int32, as required by flash attention.
    if cu_seqlens_k.dtype != th.int32:
        cu_seqlens_k = cu_seqlens_k.to(th.int32)

    # Directly call flash_attn_impl with the provided arguments.
    # Keyword arguments: flash-attn-4's positional order after (q, k, v) is not
    # (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k).
    return flash_attn_varlen_func(
        *convert_qkv_to_tuple(qkv),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=flash_attn_kwargs.softmax_scale,
        causal=flash_attn_kwargs.causal,
        window_size=flash_attn_kwargs.window_size,
        softcap=flash_attn_kwargs.softcap,
        deterministic=flash_attn_kwargs.deterministic,
    )[0].to(original_qkv_type)  # flash_attn returns out, lse
