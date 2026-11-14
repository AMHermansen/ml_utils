import torch as th
from torch.nn.attention.varlen import varlen_attn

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


def torch_flash_attention_interface(
    qkv: AllPackedQKVTypes,
    *,
    cu_seqlens_q: CulensTensor,
    cu_seqlens_k: CulensTensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    flash_attn_kwargs: FlashAttentionKWArgs | None = None,
) -> PackedMHATensor:
    """A wrapper around PyTorch's scaled_dot_product_attention to mimic flash attention.

    This function takes packed query, key, and value tensors along with their
    cumulative sequence lengths and applies scaled dot-product attention.
    This is significantly less efficient than the true flash attention implementation.

    This function only exists to provide a fallback, since flash_attention requires
    at least Ampere GPUs.

    Args:
        qkv: A tuple of (q, k, v) or (q, kv) or a single tensor containing q, k, v
            concatenated along the last dimension.
            Shape is gnerally (total_seqlen, (merged_tensor), num_heads, head_dim).
        cu_seqlens_q: Cumulative sequence lengths for queries.
        cu_seqlens_k: Cumulative sequence lengths for keys. If None, assumed to be the
            same as cu_seqlens_q.
        max_seqlen_q: Maximum sequence length for queries. If None, inferred from
            cu_seqlens_q.
        max_seqlen_k: Maximum sequence length for keys. If None, inferred from
            cu_seqlens_k.
        flash_attn_kwargs: Additional keyword arguments to pass to
            scaled_dot_product_attention.

    Returns:
        The output tensor after applying scaled dot-product attention.
    """
    flash_attn_kwargs = (
        flash_attn_kwargs if exists(flash_attn_kwargs) else FlashAttentionKWArgs()
    )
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

    if cu_seqlens_k.dtype != th.int32:
        cu_seqlens_k = cu_seqlens_k.to(th.int32)

    if flash_attn_kwargs.window_size != (-1, -1) and flash_attn_kwargs.causal:
        raise ValueError(
            "Torch implementation does not support causal and window size. "
            "Instead set not causal, and choose window manually."
        )
    # varlen_attn has no CPU kernel in this PyTorch version, so this "fallback"
    # only actually works on CUDA tensors. window_size is (left, right) and
    # varlen_attn selects the causal kernel only for (-1, 0): unlimited left
    # context, no right context.
    return varlen_attn(
        *convert_qkv_to_tuple(qkv),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=flash_attn_kwargs.softmax_scale,
        window_size=(-1, 0) if flash_attn_kwargs.causal else (-1, -1),
    ).to(original_qkv_type)
