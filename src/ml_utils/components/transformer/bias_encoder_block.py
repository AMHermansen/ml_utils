from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, TypeAlias

import torch as th
from typing_extensions import override

from ml_utils.components import SwiGLUMLP
from ml_utils.components.attention import (
    AttentionBiasModeEnum,
    BiasAttentionConfig,
    PackedSelfAttentionBiasDense,
    PackedSelfAttentionBiasFull,
    SelfAttentionBias,
)
from ml_utils.components.base import BaseComponent
from ml_utils.components.swiglu import SwiGLUBackends, SwiGLUMLPConfig
from ml_utils.components.wrapper import (
    PackedResidual,
    PackedResidualWithContext,
    Residual,
    ResidualConfig,
    ResidualWithContext,
)
from ml_utils.torch_utils.types import BatchedMatrixTensor, BatchSequenceTensor
from ml_utils.utils import exists

if TYPE_CHECKING:
    from .packed_bias_encoder_block import (
        PackedBiasTransformerEncoderBlockDense,
        PackedBiasTransformerEncoderBlockFull,
    )

    _PackedBlockSibling: TypeAlias = (
        PackedBiasTransformerEncoderBlockDense | PackedBiasTransformerEncoderBlockFull
    )


@dataclass(frozen=True)
class BiasTransformerEncoderBlockConfig:
    """Configuration for a transformer encoder block with bias attention.

    Attributes:
        attention_config: Configuration for the bias attention mechanism.
        residual_config: Configuration for the residual connections.
        swiglu_config: Configuration for the SwiGLU MLP.
    """

    attention_config: BiasAttentionConfig = field(default_factory=BiasAttentionConfig)
    residual_config: ResidualConfig = field(default_factory=ResidualConfig)
    swiglu_config: SwiGLUMLPConfig = field(default_factory=SwiGLUMLPConfig)


class BiasTransformerEncoderBlock(BaseComponent):
    """Transformer encoder block with bias attention.

    This block consists of a bias attention mechanism followed by a feedforward network,
    both wrapped in residual connections.

    Build from a `PackedBiasTransformerEncoderBlockDense`/
    `PackedBiasTransformerEncoderBlockFull` instance via `from_packed_module`.

    Args:
        in_features: The number of input features for the encoder block.
        bias_features: The number of features in the bias tensor.
        config: Configuration for the encoder block.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: BiasTransformerEncoderBlockConfig,
        context_dim: int = 0,
    ):
        """Initialize BiasTransformerEncoderBlock.

        Args:
            in_features: The number of input features for the encoder block.
            bias_features: The number of features in the bias tensor.
            config: Configuration for the encoder block.
            context_dim: Dimension of the context vector for conditioning.
        """
        super().__init__()
        self._in_features = in_features
        self._bias_features = bias_features
        self._config = config
        self._context_dim = context_dim
        residual_wrapper = (
            partial(
                ResidualWithContext,
                context_dim=context_dim,
                config=config.residual_config,
            )
            if context_dim
            else partial(Residual, config=config.residual_config)
        )
        self._attention = residual_wrapper(
            SelfAttentionBias(
                in_features=in_features,
                bias_features=bias_features,
                config=self._config.attention_config,
            )
        )
        self._feed_forward = residual_wrapper(
            SwiGLUMLP(in_features=in_features, config=self._config.swiglu_config)
        )

    # Narrower than BaseComponent's signature: only the two packed siblings are valid.
    @classmethod
    def from_packed_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        packed_module: "_PackedBlockSibling",
    ) -> "BiasTransformerEncoderBlock":
        """Construct a BiasTransformerEncoderBlock from a packed sibling.

        Args:
            packed_module: Source `PackedBiasTransformerEncoderBlockDense` or
                `PackedBiasTransformerEncoderBlockFull` instance.

        Returns:
            A new `BiasTransformerEncoderBlock` with weights copied from
            `packed_module`, including automatically converted wrapped
            components.

        Raises:
            TypeError: If `packed_module` is neither a
                `PackedBiasTransformerEncoderBlockDense` nor a
                `PackedBiasTransformerEncoderBlockFull`.
        """
        from .packed_bias_encoder_block import (
            PackedBiasTransformerEncoderBlockDense,
            PackedBiasTransformerEncoderBlockFull,
        )

        if not isinstance(
            packed_module,
            PackedBiasTransformerEncoderBlockDense
            | PackedBiasTransformerEncoderBlockFull,
        ):
            raise TypeError(
                "Expected a PackedBiasTransformerEncoderBlockDense or "
                f"PackedBiasTransformerEncoderBlockFull, got "
                f"{type(packed_module).__name__}."
            )
        assert isinstance(
            packed_module._attention.wrapped_component,
            PackedSelfAttentionBiasDense | PackedSelfAttentionBiasFull,
        )
        dense_attention = SelfAttentionBias.from_packed_module(
            packed_module._attention.wrapped_component
        )
        config = BiasTransformerEncoderBlockConfig(
            attention_config=dense_attention._config,
            residual_config=packed_module._config.residual_config,
            swiglu_config=packed_module._config.swiglu_config,
        )
        dense_module = cls(
            packed_module.in_features,
            packed_module.in_bias_features,
            config,
            context_dim=packed_module.context_dim,
        ).to(next(dense_attention.parameters()))
        if packed_module.using_context:
            assert isinstance(packed_module._attention, PackedResidualWithContext)
            assert isinstance(packed_module._feed_forward, PackedResidualWithContext)
            dense_module._attention = ResidualWithContext.from_packed_module(
                packed_module._attention
            )
            dense_module._feed_forward = ResidualWithContext.from_packed_module(
                packed_module._feed_forward
            )
        else:
            assert isinstance(packed_module._attention, PackedResidual)
            assert isinstance(packed_module._feed_forward, PackedResidual)
            dense_module._attention = Residual.from_packed_module(
                packed_module._attention
            )
            dense_module._feed_forward = Residual.from_packed_module(
                packed_module._feed_forward
            )
        return dense_module

    def forward(
        self,
        x: BatchSequenceTensor,
        bias: BatchedMatrixTensor,
        mask: th.Tensor | None = None,
        *,
        context: th.Tensor | None = None,
    ) -> BatchSequenceTensor:
        """Forward pass of the encoder block.

        Args:
            x: Input tensor of shape (batch_size, seq_length, in_features).
            bias: Bias tensor of shape (batch_size, seq_length, bias_features).
            mask: Optional attention mask of shape (batch_size, seq_length).
            context: Optional context tensor of shape (batch_size, context_dim)
                for conditioning.

        Returns:
            Output tensor of shape (batch_size, seq_length, in_features).

        Raises:
            ValueError: If context is provided but the block is not configured
                to use context, or vice versa.
        """
        if self.using_context != exists(context):
            raise ValueError(
                f"Context dimension mismatch. Expected context: {self.using_context}, "
                f"but got context: {exists(context)}"
            )
        if not self.using_context:
            x = self._attention(x, bias, mask=mask)
            return self._feed_forward(x)
        x = self._attention(x, bias, mask=mask, context=context)
        return self._feed_forward(x, context=context)

    @property
    def attention_bias_mode(self) -> AttentionBiasModeEnum:
        assert isinstance(self._attention.wrapped_component, SelfAttentionBias)
        return self._attention.wrapped_component.attention_bias_mode

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasModeEnum) -> None:
        assert isinstance(self._attention.wrapped_component, SelfAttentionBias)
        self._attention.wrapped_component.attention_bias_mode = mode

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert isinstance(self._feed_forward.wrapped_component, SwiGLUMLP)
        return self._feed_forward.wrapped_component.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        assert isinstance(self._feed_forward.wrapped_component, SwiGLUMLP)
        self._feed_forward.wrapped_component.swiglu_backend = backend

    @property
    @override
    def in_features(self) -> int:
        return self._in_features

    @property
    @override
    def out_features(self) -> int:
        return self._in_features

    @property
    def in_bias_features(self) -> int:
        return self._bias_features

    @property
    def context_dim(self) -> int:
        """Dimension of the context vector."""
        return self._context_dim

    @property
    def using_context(self) -> bool:
        """Whether the block is using context vectors."""
        return self._context_dim > 0
