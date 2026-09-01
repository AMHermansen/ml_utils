from typing import TypeAlias

import jaxtyping as jt
import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import BaseComponent
from ml_utils.torch_utils.misc import ParameterNoWeightDecay
from ml_utils.torch_utils.types import CulensTensor, PackedTensor
from ml_utils.utils import default

from .cross_attention_pooling_block import (
    CrossAttentionPoolingBlock,
    CrossAttentionPoolingBlockConfig,
)
from .utils import (
    PoolingType,
    build_conditional_projection,
    build_pooling_out_mapping,
    compute_pooled_features,
)

BatchedContextTensor: TypeAlias = jt.Float[th.Tensor, " batch_size context_dim"]


class CrossAttentionPooling(BaseComponent):
    """Cross-Attention Pooling module.

    This module pools a packed sequence into one vector per batch element using a
    single learned query (class) token that is updated purely via cross-attention:
    q = class token, k = v = sequence tokens. Unlike `ClassAttentionPooling`, the
    class token never self-attends (to itself across layers or to a prepended
    version of itself), and the key/value sequence is never updated by any layer —
    cross-attention only ever writes into the query.

    Args:
        in_features (int): Dimension of the input features. If not the same as the
            internal latent dimension, the input will be projected through a linear
            layer to match the latent dimension.
        out_features (int): Dimension of the output features. If out_features is not
            the same as the internal latent dimension, either specified or defaulted,
            then the output will be projected through a linear layer to match
            specified out_features.
        latent_dim: Latent feature dimension for internal projections.
                If None, defaults to in_features.
        context_dim (int): Dimension of the context vector. If 0, no context is used.
        num_layers (int): Number of cross-attention pooling layers to use.
        block_config (CrossAttentionPoolingBlockConfig | None): Configuration for the
            cross-attention pooling blocks. If None, defaults to standard
            configuration.
        pooling_type (PoolingType | None): If set, additionally sum- and/or mean-pool
            the (projected) input tokens and concatenate the result with the class
            token before the output projection. Since the key/value sequence is never
            updated by this architecture, this pools over the input tokens directly,
            not "post-encoder" tokens as in `ClassAttentionPooling`. One of "mean",
            "sum", "both", or None to only use the class token (default).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        latent_dim: int | None = None,
        context_dim: int = 0,
        num_layers: int = 1,
        block_config: CrossAttentionPoolingBlockConfig | None = None,
        pooling_type: PoolingType | None = None,
    ):
        """Initializes the CrossAttentionPooling module.

        Args:
            in_features (int): Dimension of the input features.
            out_features (int): Dimension of the output features.
            latent_dim: Latent feature dimension for internal projections.
                If None, defaults to in_features.
            context_dim (int): Dimension of the context vector. If 0, no context is
                used.
            num_layers (int): Number of cross-attention pooling layers to use.
            block_config (CrossAttentionPoolingBlockConfig | None): Configuration for
                the cross-attention pooling blocks. If None, defaults to standard
                configuration.
            pooling_type (PoolingType | None): If set, additionally sum- and/or
                mean-pool the (projected) input tokens and concatenate the result
                with the class token before the output projection. One of "mean",
                "sum", "both", or None to only use the class token (default).
        """
        super().__init__()
        self._in_features = in_features
        self._out_features = out_features
        self._block_config = default(block_config, CrossAttentionPoolingBlockConfig())
        self._context_dim = context_dim
        self._latent_dim = default(latent_dim, in_features)
        self._pooling_type: PoolingType | None = pooling_type

        self._class_token = ParameterNoWeightDecay(th.randn(1, self._latent_dim))
        self._layers = nn.ModuleList([
            CrossAttentionPoolingBlock(
                in_features=self._latent_dim,
                config=self._block_config,
                context_dim=context_dim,
            )
            for _ in range(num_layers)
        ])

        self._conditional_layer_setup(
            in_features=in_features, out_features=out_features
        )

    def _conditional_layer_setup(self, in_features: int, out_features: int):
        """Sets up the input projection and pooling-aware output projection."""
        self._in_projection = build_conditional_projection(
            in_features, self._latent_dim
        )
        self._out_mapping = build_pooling_out_mapping(
            self._latent_dim, out_features, self._pooling_type
        )

    @property
    @override
    def out_features(self) -> int:
        return self._out_features

    @property
    @override
    def in_features(self) -> int:
        return self._in_features

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        max_seqlen: int | None = None,
        *,
        context: BatchedContextTensor | None = None,
    ) -> jt.Float[th.Tensor, " batch_size out_features"]:
        """Forward pass of the CrossAttentionPooling module.

        Args:
            x: Input packed tensor of shape (total_seq_len, in_features).
            cu_seqlens: Cumulative sequence lengths tensor of shape (batch_size + 1).
            max_seqlen: Maximum sequence length in the batch. If None, it will be
                inferred.
            context: Optional context tensor of shape (batch_size, context_dim).

        Returns:
            Pooled output tensor of shape (batch_size, out_features).
        """
        kv_sequence = self._in_projection(x)
        batch_size = len(cu_seqlens) - 1
        q_sequence, cu_seqlens_q = self._build_query_batch(batch_size, x)

        for layer in self._layers:
            q_sequence = layer(
                q_sequence,
                kv_sequence,
                cu_seqlens_q,
                cu_seqlens,
                max_seqlen_q=1,
                max_seqlen_kv=max_seqlen,
                context=context,
            )

        pooling_type = self._pooling_type
        if pooling_type is None:
            return self._out_mapping(q_sequence)

        pooled_features = compute_pooled_features(kv_sequence, cu_seqlens, pooling_type)
        return self._out_mapping(th.cat([q_sequence, pooled_features], dim=-1))

    def _build_query_batch(
        self,
        batch_size: int,
        x: PackedTensor,
    ) -> tuple[PackedTensor, CulensTensor]:
        """Builds one learned query token per batch element with trivial cu_seqlens."""
        q_sequence = self._class_token.repeat(batch_size, 1)
        cu_seqlens_q = th.arange(batch_size + 1, device=x.device, dtype=th.int32)
        return q_sequence, cu_seqlens_q
