from dataclasses import dataclass, field
from functools import partial

import torch as th
from typing_extensions import override

from ml_utils.components import SwiGLUMLP
from ml_utils.components.attention import (
    AttentionBiasModeEnum,
    BiasAttentionConfig,
    SelfAttentionBias,
)
from ml_utils.components.base import BaseComponent
from ml_utils.components.swiglu import SwiGLUBackends, SwiGLUMLPConfig
from ml_utils.components.wrapper import Residual, ResidualConfig
from ml_utils.torch_utils.types import BatchedMatrixTensor, BatchSequenceTensor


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

    Args:
        in_features: The number of input features for the encoder block.
        bias_features: The number of features in the bias tensor.
        config: Configuration for the encoder block.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: BiasTransformerEncoderBlockConfig,
    ):
        super().__init__()
        self._in_features = in_features
        self._bias_features = bias_features
        self._config = config
        ResidualWrapper = partial(Residual, config=self._config.residual_config)
        self._attention = ResidualWrapper(
            SelfAttentionBias(
                in_features=in_features,
                bias_features=bias_features,
                config=self._config.attention_config,
            )
        )
        self._feed_forward = ResidualWrapper(
            SwiGLUMLP(in_features=in_features, config=self._config.swiglu_config)
        )

    def forward(
        self,
        x: BatchSequenceTensor,
        bias: BatchedMatrixTensor,
        mask: th.Tensor | None = None,
    ) -> BatchSequenceTensor:
        """Forward pass of the encoder block.

        Args:
            x: Input tensor of shape (batch_size, seq_length, in_features).
            bias: Bias tensor of shape (batch_size, seq_length, bias_features).
            mask: Optional attention mask of shape (batch_size, seq_length).

        Returns:
            Output tensor of shape (batch_size, seq_length, in_features).
        """
        x = self._attention(x, bias, mask=mask)
        return self._feed_forward(x)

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
