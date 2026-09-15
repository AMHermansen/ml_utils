from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from .packed_bias_encoder import (
        PackedBiasTransformerEncoderDense,
        PackedBiasTransformerEncoderFull,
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

    Build from a `PackedBiasTransformerEncoderDense`/
    `PackedBiasTransformerEncoderFull` instance via `from_packed_module`.

    Args:
        in_features: Input feature dimension.
        bias_features: Bias feature dimension.
        config: Configuration for the Bias Transformer Encoder.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: BiasTransformerEncoderConfig,
        context_dim: int = 0,
    ):
        """Initialize BiasTransformerEncoder.

        Args:
            in_features: Input feature dimension.
            bias_features: Bias feature dimension.
            config: Configuration for the Bias Transformer Encoder.
            context_dim: Dimension of the context vector for conditioning.
        """
        super().__init__()
        self._config = config
        self._in_features = in_features
        self._bias_features = bias_features
        self._context_dim = context_dim

        self._layers = nn.ModuleList([
            BiasTransformerEncoderBlock(
                in_features=in_features,
                bias_features=bias_features,
                config=config.transformer_config,
                context_dim=context_dim,
            )
            for _ in range(config.num_layers)
        ])

    # Narrower than BaseComponent's signature: only the two packed siblings are valid.
    @classmethod
    def from_packed_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        packed_module: (
            "PackedBiasTransformerEncoderDense | PackedBiasTransformerEncoderFull"
        ),
    ) -> "BiasTransformerEncoder":
        """Construct a BiasTransformerEncoder from a packed sibling.

        Args:
            packed_module: Source `PackedBiasTransformerEncoderDense` or
                `PackedBiasTransformerEncoderFull` instance.

        Returns:
            A new `BiasTransformerEncoder` with weights copied from
            `packed_module`, including automatically converted layers.

        Raises:
            TypeError: If `packed_module` is neither a
                `PackedBiasTransformerEncoderDense` nor a
                `PackedBiasTransformerEncoderFull`.
        """
        from .packed_bias_encoder import (
            PackedBiasTransformerEncoderDense,
            PackedBiasTransformerEncoderFull,
        )

        if not isinstance(
            packed_module,
            PackedBiasTransformerEncoderDense | PackedBiasTransformerEncoderFull,
        ):
            raise TypeError(
                "Expected a PackedBiasTransformerEncoderDense or "
                f"PackedBiasTransformerEncoderFull, got {type(packed_module).__name__}."
            )
        dense_layers = [
            BiasTransformerEncoderBlock.from_packed_module(layer)  # type: ignore
            for layer in packed_module._layers
        ]
        config = BiasTransformerEncoderConfig(
            num_layers=len(dense_layers),
            transformer_config=dense_layers[0]._config,
        )
        dense_module = cls(
            packed_module.in_features,
            packed_module.in_bias_features,
            config,
            context_dim=packed_module.context_dim,
        ).to(next(dense_layers[0].parameters()))
        dense_module._layers = nn.ModuleList(dense_layers)
        return dense_module

    @property
    def attention_bias_mode(self) -> AttentionBiasModeEnum:
        # Type checker only assumes that self._layers is a ModuleList[Module].
        # And gets confused that non-Module attributes may not exist.
        assert all(
            layer.attention_bias_mode == self._layers[0].attention_bias_mode  # type: ignore
            for layer in self._layers
        ), "All layers should have the same attention bias mode"
        return self._layers[0].attention_bias_mode  # type: ignore

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasModeEnum) -> None:
        for layer in self._layers:
            layer.attention_bias_mode = mode  # type: ignore

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert all(
            layer.swiglu_backend == self._layers[0].swiglu_backend  # type: ignore
            for layer in self._layers
        ), "All layers should have the same swiglu backend"
        return self._layers[0].swiglu_backend  # type: ignore

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        for layer in self._layers:
            layer.swiglu_backend = backend  # type: ignore

    @property
    @override
    def out_features(self) -> int:
        return self._in_features

    @property
    @override
    def in_features(self) -> int:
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
        """Whether the encoder is using context vectors."""
        return self._context_dim > 0

    def forward(
        self,
        x: BatchSequenceTensor,
        bias: BatchedMatrixTensor,
        mask: th.Tensor | None = None,
        *,
        context: th.Tensor | None = None,
    ) -> BatchSequenceTensor:
        """Forward pass through the Bias Transformer Encoder.

        Args:
            x: Input tensor of shape (batch_size, seq_length, in_features).
            bias: Bias tensor of shape
                (batch_size, seq_length, seq_length, bias_features).
            mask: Optional mask tensor of shape (batch_size, seq_length).
            context: Optional context tensor of shape (batch_size, context_dim)
                for conditioning.

        Returns:
            Output tensor of shape (batch_size, seq_length, out_features).

        """
        for layer in self._layers:
            x = layer(x, bias, mask=mask, context=context)
        return x
