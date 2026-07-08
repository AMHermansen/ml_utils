from typing import TypeAlias

import jaxtyping as jt
import torch as th
from typing_extensions import override

from ml_utils.components.base import BaseComponent
from ml_utils.components.transformer.encoder import (
    TransformerEncoder,
    TransformerEncoderConfig,
)
from ml_utils.components.transformer.encoder_block import TransformerEncoderBlockConfig
from ml_utils.torch_utils import remove_tokens_from_packed_tensor
from ml_utils.torch_utils.types import CulensTensor, PackedTensor
from ml_utils.utils import default

from .utils import (
    PoolingType,
    build_conditional_projection,
    build_pooling_out_mapping,
    compute_pooled_features,
)

BatchedContextTensor: TypeAlias = jt.Float[th.Tensor, " batch_size context_dim"]


class ClassAttentionPooling(BaseComponent):
    """Class Attention Pooling module.

    This module implements a pooling mechanism using class attention via a transformer
    encoder. It projects input features into a latent space, processes them through
    multiple transformer layers, and extracts a class token as the pooled output.
    Optionally, sum- and/or mean-pooled features computed over the post-encoder real
    tokens are concatenated with the class token before the final output projection.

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
        num_layers (int): Number of transformer encoder layers to use.
        block_config (TransformerEncoderBlockConfig | None): Configuration for the
            transformer encoder blocks. If None, defaults to standard configuration.
        pooling_type (PoolingType | None): If set, additionally sum- and/or mean-pool
            the post-encoder real tokens and concatenate the result with the class
            token before the output projection. One of "mean", "sum", "both", or None
            to only use the class token (default).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        latent_dim: int | None = None,
        context_dim: int = 0,
        num_layers: int = 1,
        block_config: TransformerEncoderBlockConfig | None = None,
        pooling_type: PoolingType | None = None,
    ):
        """Initializes the ClassAttentionPooling module.

        Args:
            in_features (int): Dimension of the input features.
            out_features (int): Dimension of the output features.
            latent_dim: Latent feature dimension for internal projections.
                If None, defaults to in_features.
            context_dim (int): Dimension of the context vector. If 0, no context is
                used.
            num_layers (int): Number of transformer encoder layers to use.
            block_config (TransformerEncoderBlockConfig | None): Configuration for the
                transformer encoder blocks. If None, defaults to standard configuration.
            pooling_type (PoolingType | None): If set, additionally sum- and/or
                mean-pool the post-encoder real tokens and concatenate the result with
                the class token before the output projection. One of "mean", "sum",
                "both", or None to only use the class token (default).
        """
        super().__init__()
        self._in_features = in_features
        self._out_features = out_features
        self._block_config = default(block_config, TransformerEncoderBlockConfig())
        self._full_encoder_config = TransformerEncoderConfig(
            num_layers=num_layers,
            num_registers=0,
            num_class_tokens=1,
            transformer_config=self._block_config,
        )
        self._context_dim = context_dim
        self._latent_dim = default(latent_dim, in_features)
        self._pooling_type: PoolingType | None = pooling_type

        self._encoder = TransformerEncoder(
            in_features=self._latent_dim,
            config=self._full_encoder_config,
            context_dim=context_dim,
        )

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
        """Forward pass of the ClassAttentionPooling module.

        Args:
            x: Input packed tensor of shape (total_seq_len, in_features).
            cu_seqlens: Cumulative sequence lengths tensor of shape (batch_size + 1).
            max_seqlen: Maximum sequence length in the batch. If None, it will be
                inferred.
            context: Optional context tensor of shape (batch_size, context_dim).

        Returns:
            Pooled output tensor of shape (batch_size, out_features).
        """
        encoded_features, new_cu_seqlens, _ = self._encoder(
            self._in_projection(x),
            cu_seqlens,
            max_seqlen,
            context=context,
        )
        # Class token is the first token of every sequence in the packed output.
        class_token = encoded_features[new_cu_seqlens[:-1]]
        pooling_type = self._pooling_type
        # `exists()`'s generic TypeGuard widens Literal types on narrowing (a known
        # pyright limitation), so use `is None` directly to preserve PoolingType here.
        if pooling_type is None:
            return self._out_mapping(class_token)

        real_features, real_cu_seqlens = remove_tokens_from_packed_tensor(
            encoded_features, new_cu_seqlens, n_tokens=1
        )
        pooled_features = compute_pooled_features(
            real_features, real_cu_seqlens, pooling_type
        )
        return self._out_mapping(th.cat([class_token, pooled_features], dim=-1))
