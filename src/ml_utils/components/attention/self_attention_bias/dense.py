import logging
from functools import partial
from typing import TYPE_CHECKING

import torch as th
from einops.layers.torch import Rearrange
from torch import nn
from typing_extensions import override

from ml_utils.components.attention import (
    AttentionBiasMode,
    bias_flash_attention,
    math_bias_attention,
    select_bias_attention_function,
)
from ml_utils.components.attention.attention_config import BiasAttentionConfig
from ml_utils.components.base import BaseComponent
from ml_utils.components.utils import instantiate_norm_layer
from ml_utils.torch_utils.types import (
    BatchedMatrixTensor,
)
from ml_utils.utils import default, exists

if TYPE_CHECKING:
    from .packed_dense import PackedSelfAttentionBiasDense
    from .packed_full import PackedSelfAttentionBiasFull


class SelfAttentionBias(BaseComponent):
    """Self-Attention with Biases.

    This class implements a self-attention mechanism that uses attention bias.
    As such it processes both input features and bias features to compute attention
    scores.

    Build from a `PackedSelfAttentionBiasDense`/`PackedSelfAttentionBiasFull`
    instance via `from_packed_module`.

    Args:
        in_features: Number of input features.
        bias_features: Number of bias features.
        config: Configuration for the attention mechanism.

    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: BiasAttentionConfig | None = None,
    ):
        """Initialize SelfAttentionBias.

        Args:
            in_features: Number of input features.
            bias_features: Number of bias features.
            config: Configuration for the attention mechanism.
        """
        super().__init__()
        config = default(config, BiasAttentionConfig())

        self._in_features = in_features
        self._bias_features = bias_features
        self._config = config

        self._logger = logging.getLogger(self.__class__.__name__)
        self._bias_attention_function = select_bias_attention_function(
            config.bias_attention_mode, logger=self._logger
        )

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
            "b i (h d) -> b i h d", h=self._config.nheads
        )
        self._from_headed_layout = Rearrange("b i h d -> b i (h d)")
        self._to_headed_bias_layout = Rearrange("b s1 s2 h -> b h s1 s2")

        self._compute_scores = partial(th.einsum, "b i h d, b j h d -> b h i j")
        self._compute_out = partial(th.einsum, "b h i j, b h j d -> b i h d")

    # Narrower than BaseComponent's signature: only the two packed siblings are valid.
    @classmethod
    def from_packed_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        packed_module: "PackedSelfAttentionBiasDense | PackedSelfAttentionBiasFull",
        bias_attention_mode: AttentionBiasMode = "sdpa",
    ) -> "SelfAttentionBias":
        """Construct a SelfAttentionBias from a packed sibling, copying weights.

        Args:
            packed_module: Source `PackedSelfAttentionBiasDense` or
                `PackedSelfAttentionBiasFull` instance.
            bias_attention_mode: Attention backend for the new instance -
                packed configs have no equivalent field to copy.

        Returns:
            A new `SelfAttentionBias` with weights copied from `packed_module`.

        Raises:
            TypeError: If `packed_module` is neither a
                `PackedSelfAttentionBiasDense` nor a `PackedSelfAttentionBiasFull`.
        """
        from .packed_dense import PackedSelfAttentionBiasDense
        from .packed_full import PackedSelfAttentionBiasFull

        if not isinstance(
            packed_module, PackedSelfAttentionBiasDense | PackedSelfAttentionBiasFull
        ):
            raise TypeError(
                "Expected a PackedSelfAttentionBiasDense or "
                f"PackedSelfAttentionBiasFull, got {type(packed_module).__name__}."
            )
        packed_config = packed_module._config
        config = BiasAttentionConfig(
            nheads=packed_config.nheads,
            head_dim=packed_config.head_dim,
            pre_norm_type=packed_config.pre_norm_type,
            pre_norm_bias_type=packed_config.pre_norm_bias_type,
            qkv_bias=packed_config.qkv_bias,
            out_bias=packed_config.out_bias,
            bias_bias=packed_config.bias_bias,
            gate_bias=packed_config.gate_bias,
            bias_attention_mode=bias_attention_mode,
        )
        dense_module = cls(
            packed_module.in_features, packed_module._bias_features, config
        ).to(packed_module._qkv_proj.weight)
        dense_module.load_state_dict(packed_module.state_dict())
        return dense_module

    @property
    def attention_bias_mode(self) -> AttentionBiasMode:
        if self._bias_attention_function is bias_flash_attention:
            return "triton"
        if self._bias_attention_function is math_bias_attention:
            return "math"
        return "sdpa"

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasMode | None) -> None:
        self._bias_attention_function = select_bias_attention_function(
            mode, logger=self._logger
        )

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
        x: th.Tensor,
        bias: BatchedMatrixTensor,
        mask: th.Tensor | None = None,
    ):
        """Forward pass of the SelfAttentionBias.

        Args:
            x: Tensor of shape (batch_size, seq_len, single_features).
            bias: Bias tensor of shape (batch_size, seq_len, seq_len, bias_features).
            mask: Optional attention mask of shape (batch_size, seq_len).

        Returns:
            Output tensor.
        """
        attention_mask = (
            self._create_attention_mask(mask=mask) if exists(mask) else mask
        )

        norm_x = self._pre_norm(x)
        gate_proj = self._gate(norm_x)

        qkv = self._qkv_proj(norm_x)
        q, k, v = th.chunk(qkv, 3, dim=-1)
        q = self._to_headed_layout(q)
        k = self._to_headed_layout(k)
        v = self._to_headed_layout(v)

        bias_proj = self._to_headed_bias_layout(
            self._bias_proj(self._pre_norm_bias(bias))
        ).contiguous()
        attn_output_headed = self._bias_attention_function(
            q=q,
            k=k,
            v=v,
            bias=bias_proj,
            mask=attention_mask,
        )
        attn_output = self._from_headed_layout(attn_output_headed)
        return self._out_proj(attn_output * gate_proj)

    def _create_attention_mask(self, mask: th.Tensor) -> th.Tensor:
        """Creates attention mask from seqlen mask."""
        _batch_size, seq_len = mask.shape
        return mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, seq_len, -1).contiguous()
