from dataclasses import dataclass, field, replace
from functools import partial
from typing import TypeAlias

import jaxtyping as jt
import torch as th
from typing_extensions import override

from ml_utils.components.attention import CrossAttentionConfig, PackedCrossAttention
from ml_utils.components.base import BaseComponent
from ml_utils.components.swiglu import PackedSwiGLUMLP, SwiGLUBackends, SwiGLUMLPConfig
from ml_utils.components.wrapper import (
    PackedResidual,
    PackedResidualWithContext,
    ResidualConfig,
)
from ml_utils.torch_utils.types import CulensTensor, PackedTensor
from ml_utils.utils import exists

from .utils import _default_residual_config_pooling_factory

PackedContextTensor: TypeAlias = jt.Float[th.Tensor, " packed_length context_dim"]
BatchedContextTensor: TypeAlias = jt.Float[th.Tensor, " batch_size context_dim"]


@dataclass(frozen=True)
class CrossAttentionPoolingBlockConfig:
    """Configuration for a CrossAttentionPoolingBlock.

    Configuration for a pooling block consisting solely of cross-attention
    (no self-attention) followed by a SwiGLU MLP.

    Args:
        cross_attention_config: Configuration for the cross-attention layer.
            See `CrossAttentionConfig` for details.
        residual_config: Configuration for the residual connections. See
            `ResidualConfig` for details.
        swiglu_config: Configuration for the SwiGLU MLP.
    """

    cross_attention_config: CrossAttentionConfig = field(
        default_factory=CrossAttentionConfig
    )
    residual_config: ResidualConfig = field(default_factory=_default_residual_config_pooling_factory)
    swiglu_config: SwiGLUMLPConfig = field(default_factory=SwiGLUMLPConfig)


class CrossAttentionPoolingBlock(BaseComponent):
    """Cross-attention-only block with a SwiGLU MLP, no self-attention sub-layer.

    Unlike `TransformerDecoderBlock`, this block never applies self-attention to
    `q_sequence`. It exists purely to update a query sequence (e.g. a class token)
    via cross-attention against a fixed `kv_sequence`, which is returned unmodified.

    Args:
        in_features: Number of input features.
        config: Configuration for the block.
    """

    def __init__(
        self,
        in_features: int,
        config: CrossAttentionPoolingBlockConfig | None = None,
        context_dim: int = 0,
    ):
        """Cross-attention block consisting of cross-attention and SwiGLU MLP.

        Context dimension changes how the residual connections are handled. If
        context is provided, the residual connections will use adaptive
        normalization to provide conditioning for the sequence. This was the most
        successful way of doing conditioning for DiffusionTransformers (DiT). See
        https://arxiv.org/pdf/2212.09748

        Args:
            in_features: Number of input features.
            config: Configuration for the block.
            context_dim: Dimension of the context vector for conditioning.
        """
        super().__init__()
        config = config if exists(config) else CrossAttentionPoolingBlockConfig()
        self._config = config
        self._context_dim = context_dim
        residual_wrapper = (
            partial(
                PackedResidualWithContext,
                context_dim=context_dim,
                config=config.residual_config,
            )
            if context_dim
            else partial(PackedResidual, config=config.residual_config)
        )
        no_layer_scale_config = replace(config.residual_config, use_layer_scale=False)
        residual_wrapper_no_layer_scale = (
            partial(
                PackedResidualWithContext,
                context_dim=context_dim,
                config=no_layer_scale_config,
            )
            if context_dim
            else partial(PackedResidual, config=no_layer_scale_config)
        )

        self.cross_attention = residual_wrapper_no_layer_scale(
            PackedCrossAttention(
                in_features=in_features, config=config.cross_attention_config
            ),
        )
        self._feed_forward = residual_wrapper(
            PackedSwiGLUMLP(
                in_features=in_features,
                config=config.swiglu_config,
            ),
        )

    def forward(
        self,
        q_sequence: PackedTensor,
        kv_sequence: PackedTensor,
        cu_seqlens_q: CulensTensor,
        cu_seqlens_kv: CulensTensor,
        max_seqlen_q: int | None = None,
        max_seqlen_kv: int | None = None,
        *,
        context: BatchedContextTensor | PackedContextTensor | None = None,
    ) -> PackedTensor:
        """Forward pass through the cross-attention pooling block.

        Args:
            q_sequence: The query sequence tensor of shape (total_q_tokens,
                in_features).
            kv_sequence: The key/value sequence tensor of shape (total_kv_tokens,
                in_features).
            cu_seqlens_q: Cumulative sequence lengths for the query sequence.
            cu_seqlens_kv: Cumulative sequence lengths for the key/value sequence.
            max_seqlen_q: Maximum sequence length for the query sequence.
            max_seqlen_kv: Maximum sequence length for the key/value sequence.
            context: Optional context tensor for conditioning, either batched or
                packed.

        Returns:
            Updated query sequence tensor of shape (total_q_tokens, in_features).
        """
        if self.using_context != exists(context):
            raise ValueError(
                f"Context dimension mismatch. Expected context: {self.using_context}, "
                f"but got context: {exists(context)}"
            )
        if exists(context) and context.shape[-1] != self.context_dim:
            raise ValueError(
                f"Context dimension mismatch. Expected: {self.context_dim}, "
                f"but got: {context.shape[-1]}"
            )
        if exists(context) and len(context) != len(q_sequence):
            context = th.repeat_interleave(context, th.diff(cu_seqlens_q), dim=0)

        x = self._apply_cross_attention(
            q_sequence,
            kv_sequence,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
            context=context,
        )
        return self._apply_feed_forward(x, cu_seqlens_q, context=context)

    def _apply_cross_attention(
        self,
        x: PackedTensor,
        kv_sequence: PackedTensor,
        cu_seqlens_q: CulensTensor,
        cu_seqlens_kv: CulensTensor,
        max_seqlen_q: int | None,
        max_seqlen_kv: int | None,
        context: PackedContextTensor | None = None,
    ) -> PackedTensor:
        """Helper to handle optional context."""
        if self.using_context:
            return self.cross_attention(
                x,
                kv_sequence=kv_sequence,
                cu_seqlens_kv=cu_seqlens_kv,
                max_seqlen=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                context=context,
                cu_seqlens=cu_seqlens_q,
            )
        return self.cross_attention(
            x,
            kv_sequence=kv_sequence,
            cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            cu_seqlens=cu_seqlens_q,
        )

    def _apply_feed_forward(
        self,
        x: PackedTensor,
        cu_seqlens_q: CulensTensor,
        context: PackedContextTensor | None = None,
    ) -> PackedTensor:
        """Helper to handle optional context."""
        if self.using_context:
            return self._feed_forward(
                x,
                context=context,
                cu_seqlens=cu_seqlens_q,
            )
        return self._feed_forward(
            x,
            cu_seqlens=cu_seqlens_q,
        )

    @property
    def use_flash_attention(self) -> bool:
        """Whether flash attention is used in the cross-attention layer."""
        assert isinstance(self.cross_attention.wrapped_component, PackedCrossAttention)
        return self.cross_attention.wrapped_component.use_flash_attention

    @use_flash_attention.setter
    def use_flash_attention(self, value: bool):
        assert isinstance(self.cross_attention.wrapped_component, PackedCrossAttention)
        self.cross_attention.wrapped_component.use_flash_attention = value

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert isinstance(self._feed_forward.wrapped_component, PackedSwiGLUMLP)
        return self._feed_forward.wrapped_component.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        assert isinstance(self._feed_forward.wrapped_component, PackedSwiGLUMLP)
        self._feed_forward.wrapped_component.swiglu_backend = backend

    @property
    @override
    def in_features(self) -> int:
        return self.cross_attention.in_features

    @property
    @override
    def out_features(self) -> int:
        return self.cross_attention.out_features

    @property
    def context_dim(self) -> int:
        """Dimension of the context vector."""
        return self._context_dim

    @property
    def using_context(self) -> bool:
        """Whether the block is using context vectors."""
        return self._context_dim > 0
