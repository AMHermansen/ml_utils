"""KoLeo differential-entropy regularizer (DINOv2's anti-collapse loss)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch as th
import torch.nn.functional as F

if TYPE_CHECKING:
    import jaxtyping as jt
    from torch import Tensor


def koleo_loss(
    embeddings: jt.Float[Tensor, "batch_size features"], eps: float = 1e-8
) -> Tensor:
    """Kozachenko-Leonenko differential-entropy estimate; an anti-collapse regularizer.

    L2-normalizes `embeddings`, finds each row's nearest neighbor (by
    Euclidean distance) among the other rows in the batch, and returns the
    negative mean log nearest-neighbor distance. Minimizing this loss pushes
    a batch of embeddings apart, discouraging representation collapse - the
    KoLeo term used alongside DINO/iBOT losses in DINOv2.

    Args:
        embeddings: Batch of embedding vectors. Shape (batch_size, features).
        eps: Added to each distance before taking `log`, avoiding `-inf` for
            near-duplicate rows.

    Returns:
        Scalar loss.
    
    References:
        - Koleo regularizer: https://arxiv.org/abs/1806.03198.
        - DINOv2: https://arxiv.org/abs/2304.07193v2.
    """
    normalized = F.normalize(embeddings, dim=-1)
    pairwise_distance = th.cdist(normalized, normalized, p=2)
    # Out-of-place masking: an in-place `fill_diagonal_` here corrupts the
    # autograd graph, since cdist's own backward needs its unmodified output.
    diagonal_mask = th.eye(
        pairwise_distance.shape[-1], dtype=th.bool, device=pairwise_distance.device
    )
    pairwise_distance = pairwise_distance.masked_fill(diagonal_mask, float("inf"))
    nearest_neighbor_distance = pairwise_distance.min(dim=-1).values
    return -th.log(nearest_neighbor_distance + eps).mean()
