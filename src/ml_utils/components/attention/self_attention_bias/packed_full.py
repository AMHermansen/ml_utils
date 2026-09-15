from typing import TYPE_CHECKING

from einops.layers.torch import Rearrange
from torch import nn
from typing_extensions import override

from ml_utils.components.attention._backends import packed_full_bias_attention
from ml_utils.components.attention.attention_config import PackedBiasAttentionConfig
from ml_utils.components.base import BaseComponent, PackedBaseComponent
from ml_utils.components.utils import instantiate_norm_layer
from ml_utils.torch_utils.misc import is_increasing_sequence
from ml_utils.torch_utils.types import CulensTensor, PackedBiasTensor, PackedTensor
from ml_utils.utils import default

if TYPE_CHECKING:
    from .dense import SelfAttentionBias


class PackedSelfAttentionBiasFull(PackedBaseComponent):
    """Fully packed self-attention: packed q/k/v and packed bias.

    Both the sequence and the bias are packed - use this when the bias is
    itself produced in packed form (e.g. via `pack_bias_matrix`, or computed
    packed to begin with), since that is what avoids ever materializing a
    dense (batch_size, Lmax, Lmax, bias_features) tensor.

    Build from a `SelfAttentionBias` instance via `from_dense_module`, or from
    either a `SelfAttentionBias` or `PackedSelfAttentionBiasDense` instance via
    `from_equivalent_module`.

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

    # Narrower than BaseComponent's signature: only SelfAttentionBias is valid here.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "SelfAttentionBias"
    ) -> "PackedSelfAttentionBiasFull":
        """Construct a PackedSelfAttentionBiasFull from a SelfAttentionBias.

        Args:
            dense_module: Source `SelfAttentionBias` instance.

        Returns:
            A new `PackedSelfAttentionBiasFull` with weights copied from
            `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `SelfAttentionBias`.
        """
        from .dense import SelfAttentionBias

        if not isinstance(dense_module, SelfAttentionBias):
            raise TypeError(
                f"Expected a SelfAttentionBias, got {type(dense_module).__name__}."
            )
        dense_config = dense_module._config
        config = PackedBiasAttentionConfig(
            nheads=dense_config.nheads,
            head_dim=dense_config.head_dim,
            pre_norm_type=dense_config.pre_norm_type,
            pre_norm_bias_type=dense_config.pre_norm_bias_type,
            qkv_bias=dense_config.qkv_bias,
            out_bias=dense_config.out_bias,
            bias_bias=dense_config.bias_bias,
            gate_bias=dense_config.gate_bias,
        )
        packed_module = cls(
            dense_module.in_features, dense_module._bias_features, config
        ).to(dense_module._qkv_proj.weight)
        packed_module.load_state_dict(dense_module.state_dict())
        return packed_module

    @classmethod
    @override
    def from_equivalent_module(
        cls, other: "BaseComponent"
    ) -> "PackedSelfAttentionBiasFull":
        """Construct a PackedSelfAttentionBiasFull from a
        PackedSelfAttentionBiasDense, or (via `from_dense_module`) a
        SelfAttentionBias.

        Args:
            other: Source `PackedSelfAttentionBiasDense` or `SelfAttentionBias`
                instance.

        Returns:
            A new `PackedSelfAttentionBiasFull` with weights copied from
            `other`.
        """
        from .packed_dense import PackedSelfAttentionBiasDense

        if not isinstance(other, PackedSelfAttentionBiasDense):
            return super().from_equivalent_module(other)
        other_config = other._config
        config = PackedBiasAttentionConfig(
            nheads=other_config.nheads,
            head_dim=other_config.head_dim,
            pre_norm_type=other_config.pre_norm_type,
            pre_norm_bias_type=other_config.pre_norm_bias_type,
            qkv_bias=other_config.qkv_bias,
            out_bias=other_config.out_bias,
            bias_bias=other_config.bias_bias,
            gate_bias=other_config.gate_bias,
        )
        new_module = cls(other.in_features, other._bias_features, config).to(
            other._qkv_proj.weight
        )
        new_module.load_state_dict(other.state_dict())
        return new_module

    def to_dense_module(self) -> "SelfAttentionBias":
        """Construct a SelfAttentionBias equivalent to this instance.

        Returns:
            A new `SelfAttentionBias` with weights copied from this instance.
        """
        from .dense import SelfAttentionBias

        return SelfAttentionBias.from_packed_module(self)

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
