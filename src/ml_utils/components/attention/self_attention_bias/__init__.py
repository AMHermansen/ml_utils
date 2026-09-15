"""Self-attention-with-bias implementations.

One submodule per implementation:

- `dense`: dense q/k/v, dense bias - `SelfAttentionBias`. Switchable between
  math/triton/sdpa backends via `BiasAttentionConfig.bias_attention_mode`.
- `packed_dense`: packed q/k/v, dense bias - `PackedSelfAttentionBiasDense`.
- `packed_full`: packed q/k/v and packed bias - `PackedSelfAttentionBiasFull`.

The two packed classes are not interchangeable with each other or with
`SelfAttentionBias` (each takes a differently-shaped bias argument), so there
is no shared mode/selector across them - pick the class matching how your
bias is produced.
"""

from .dense import SelfAttentionBias
from .packed_dense import PackedSelfAttentionBiasDense
from .packed_full import PackedSelfAttentionBiasFull

__all__ = [
    "PackedSelfAttentionBiasDense",
    "PackedSelfAttentionBiasFull",
    "SelfAttentionBias",
]
