import torch as th


def apply_rotary_embedding(
    x: th.Tensor, position_ids: th.Tensor, base: float
) -> th.Tensor:
    """Rotate pairs of features of each head by an angle proportional to the position.

    The first half of the head dimension is paired with the second half.

    Args:
        x: Queries or keys of shape (packed_length, nheads, head_dim); head_dim even.
        position_ids: Index of each token within its sequence, (packed_length,).
        base: Frequency base; the rotation frequencies are `base ** (-2 i / head_dim)`.

    Returns:
        Tensor of the shape and dtype of `x`.
    """
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(
            f"Rotary embeddings need an even head dimension, got {head_dim}"
        )
    half = head_dim // 2
    exponents = th.arange(half, device=x.device, dtype=th.float32) / half
    angles = position_ids.to(th.float32).unsqueeze(-1) * base ** (-exponents)
    cos = angles.cos().unsqueeze(1)
    sin = angles.sin().unsqueeze(1)
    first, second = x.float().chunk(2, dim=-1)
    rotated = th.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)
    return rotated.to(x.dtype)
