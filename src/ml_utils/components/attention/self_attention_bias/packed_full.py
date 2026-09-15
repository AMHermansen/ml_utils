from einops.layers.torch import Rearrange
from torch import nn
from typing_extensions import override

from ml_utils.components.attention._backends import packed_full_bias_attention
from ml_utils.components.attention.attention_config import PackedBiasAttentionConfig
from ml_utils.components.base import PackedBaseComponent
from ml_utils.components.utils import instantiate_norm_layer
from ml_utils.torch_utils.misc import is_increasing_sequence
from ml_utils.torch_utils.types import CulensTensor, PackedBiasTensor, PackedTensor
from ml_utils.utils import default


class PackedSelfAttentionBiasFull(PackedBaseComponent):
    """Fully packed self-attention: packed q/k/v and packed bias.

    Both the sequence and the bias are packed - use this when the bias is
    itself produced in packed form (e.g. via `pack_bias_matrix`, or computed
    packed to begin with), since that is what avoids ever materializing a
    dense (batch_size, Lmax, Lmax, bias_features) tensor.

    Args:
        in_features: Number of input features.
        bias_features: Number of bias features.
        config: Configuration for the attention mechanism.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: PackedBiasAttentionConfig | None = None,
    ):
        """Initialize PackedSelfAttentionBiasFull.

        Args:
            in_features: Number of input features.
            bias_features: Number of bias features.
            config: Configuration for the attention mechanism.
        """
        super().__init__()
        config = default(config, PackedBiasAttentionConfig())

        self._in_features = in_features
        self._bias_features = bias_features
        self._config = config

        total_head_dim = self._config.nheads * self._config.head_dim

        self._qkv_proj = nn.Linear(
            self._in_features,
            3 * total_head_dim,
            bias=self._config.qkv_bias,
        )
        self._out_proj = nn.Linear(
            total_head_dim,
            self._in_features,
            bias=self._config.out_bias,
        )
        self._gate = nn.Sequential(
            nn.Linear(self._in_features, total_head_dim),
            nn.Sigmoid(),
        )
        self._bias_proj = nn.Linear(
            self._bias_features,
            self._config.nheads,
            bias=self._config.bias_bias,
        )

        self._pre_norm = instantiate_norm_layer(
            self._config.pre_norm_type, self._in_features
        )
        self._pre_norm_bias = instantiate_norm_layer(
            self._config.pre_norm_bias_type, self._bias_features
        )
        self._to_headed_layout = Rearrange(
            "t (h d) -> t h d", h=self._config.nheads
        )
        self._from_headed_layout = Rearrange("t h d -> t (h d)")

    @property
    @override
    def in_features(self) -> int:
        return self._in_features

    @property
    @override
    def out_features(self) -> int:
        return self._in_features

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        packed_bias: PackedBiasTensor,
        max_seqlen: int | None = None,
    ) -> PackedTensor:
        """Forward pass of the PackedSelfAttentionBiasFull.

        Args:
            x: Packed tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,).
            packed_bias: Packed bias tensor of shape
                (total_pairs, bias_features), where total_pairs is the sum of
                squared per-sequence lengths implied by `cu_seqlens` (see
                `pack_bias_matrix`).
            max_seqlen: Maximum sequence length; inferred from `cu_seqlens` if
                omitted.

        Returns:
            Packed output tensor of shape (total_tokens, in_features).
        """
        assert is_increasing_sequence(cu_seqlens)

        norm_x = self._pre_norm(x)
        gate_proj = self._gate(norm_x)

        qkv = self._qkv_proj(norm_x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._to_headed_layout(q)
        k = self._to_headed_layout(k)
        v = self._to_headed_layout(v)

        bias_proj = self._bias_proj(self._pre_norm_bias(packed_bias)).contiguous()
        attn_output_headed = packed_full_bias_attention(
            q, k, v, cu_seqlens, bias_proj, max_seqlen=max_seqlen
        )
        attn_output = self._from_headed_layout(attn_output_headed)
        return self._out_proj(attn_output * gate_proj)
