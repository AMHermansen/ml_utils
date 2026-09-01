from dataclasses import dataclass, field

import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.attention import AttentionBiasModeEnum
from ml_utils.components.base import BaseComponent
from ml_utils.components.swiglu import SwiGLUBackends
from ml_utils.torch_utils.types import BatchedMatrixTensor, BatchSequenceTensor

from .bias_encoder_block import (
    BiasTransformerEncoderBlock,
    BiasTransformerEncoderBlockConfig,
)


@dataclass(frozen=True)
class BiasTransformerEncoderConfig:
    """Configuration for a full Bias Transformer Encoder.

    Args:
        num_layers: The number of layers in the encoder.
        transformer_config: The configuration for the Bias Transformer Encoder.

    """

    num_layers: int = 6
    transformer_config: BiasTransformerEncoderBlockConfig = field(
        default_factory=BiasTransformerEncoderBlockConfig
    )


class BiasTransformerEncoder(BaseComponent):
    """Transformer Encoder composed of multiple Bias Transformer Encoder Blocks.

    Args:
        in_features: Input feature dimension.
        bias_features: Bias feature dimension.
        config: Configuration for the Bias Transformer Encoder.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: BiasTransformerEncoderConfig,
    ):
        super().__init__()
        self._config = config
        self._in_features = in_features
        self._bias_features = bias_features

        self._layers = nn.ModuleList([
            BiasTransformerEncoderBlock(
                in_features=in_features,
                bias_features=bias_features,
                config=config.transformer_config,
            )
            for _ in range(config.num_layers)
        ])

    @property
    def attention_bias_mode(self) -> AttentionBiasModeEnum:
        assert all(
            layer.attention_bias_mode == self._layers[0].attention_bias_mode
            for layer in self._layers
        ), "All layers should have the same attention bias mode"
        return self._layers[0].attention_bias_mode

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasModeEnum) -> None:
        for layer in self._layers:
            layer.attention_bias_mode = mode

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert all(
            layer.swiglu_backend == self._layers[0].swiglu_backend
            for layer in self._layers
        ), "All layers should have the same swiglu backend"
        # Type checker only assumes that self._layers is a ModuleList[Module].
        # And gets confused that non-Module attributes may not exist.
        return self._layers[0].swiglu_backends  # type: ignore

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        for layer in self._layers:
            # Type checker only assumes that self._layers is a ModuleList[Module].
            # And gets confused that non-Module attributes may not exist.
            layer.swiglu_backend = backend  # type: ignore

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasModeEnum) -> None:
        self._attention.attention_bias_mode = mode

    @property
    @override
    def out_features(self) -> int:
        return self._in_features

    @property
    @override
    def in_features(self) -> int | None:
        return self._in_features

    @property
    def in_bias_features(self) -> int:
        return self._bias_features

    def forward(
        self,
        x: BatchSequenceTensor,
        bias: BatchedMatrixTensor,
        mask: th.Tensor | None = None,
    ) -> BatchSequenceTensor:
        """Forward pass through the Bias Transformer Encoder.

        Args:
            x: Input tensor of shape (batch_size, seq_length, in_features).
            bias: Bias tensor of shape (batch_size, seq_length, seq_length, bias_features).
            mask: Optional mask tensor of shape (batch_size, seq_length).

        Returns:
            Output tensor of shape (batch_size, seq_length, out_features).

        """
        for layer in self._layers:
            x = layer(x, bias, mask=mask)
        return x
