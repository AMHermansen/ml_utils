"""Bias attention backed by `torch.nn.functional.scaled_dot_product_attention`.

Conforms to the same `AttentionBiasFunctionInterface` as `bias_flash_attention`/
`math_bias_attention` (dense, padded `(B, N, H, D)` q/k/v with a bias/mask
broadcastable to `(B, H, N, N)`), so it is selectable through
`select_bias_attention_function`.
"""

import torch as th
import torch.nn.functional as F


# SDPA's own kernel-selection logic recompiles unstably under
# th.compile(fullgraph=True) tracing; excluding just this call from tracing
# keeps the rest of a compiled model's graph intact without that instability.
@th.compiler.disable
def sdpa_bias_attention(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None = None,
    mask: th.Tensor | None = None,
    sm_scale: float | None = None,
) -> th.Tensor:
    """Bias attention via `scaled_dot_product_attention`.

    Args:
        q: Query, shape (batch_size, seq_len, nheads, head_dim).
        k: Key, same layout as q.
        v: Value, same layout as q.
        bias: Additive attention bias, broadcastable to
            (batch_size, nheads, seq_len, seq_len).
        mask: Boolean attention mask, broadcastable to
            (batch_size, nheads, seq_len, seq_len). True marks valid positions.
        sm_scale: Pre-softmax scale factor; defaults to 1 / sqrt(head_dim).

    Returns:
        Output tensor, shape (batch_size, seq_len, nheads, head_dim).
    """
    q_headed = q.transpose(1, 2)
    k_headed = k.transpose(1, 2)
    v_headed = v.transpose(1, 2)

    attn_mask = None
    if bias is not None:
        attn_mask = bias.to(q.dtype)
        if mask is not None:
            attn_mask = attn_mask.masked_fill(~mask, float("-inf"))
    elif mask is not None:
        attn_mask = mask

    out_headed = F.scaled_dot_product_attention(
        q_headed, k_headed, v_headed, attn_mask=attn_mask, scale=sm_scale
    )
    return out_headed.transpose(1, 2)
