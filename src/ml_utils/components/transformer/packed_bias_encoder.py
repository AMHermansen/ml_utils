from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import BaseComponent, PackedBaseComponent
from ml_utils.components.swiglu import SwiGLUBackends
from ml_utils.torch_utils.types import BatchedMatrixTensor, CulensTensor, PackedTensor

from .packed_bias_encoder_block import (
    BatchedContextTensor,
    PackedBiasTransformerEncoderBlockConfig,
    PackedBiasTransformerEncoderBlockDense,
    PackedBiasTransformerEncoderBlockFull,
    PackedContextTensor,
)

if TYPE_CHECKING:
    from .bias_encoder import BiasTransformerEncoder


@dataclass(frozen=True)
class PackedBiasTransformerEncoderConfig:
    """Configuration for a full packed Bias Transformer Encoder.

    Args:
        num_layers: The number of layers in the encoder.
        transformer_config: Configuration for each encoder block.
    """

    num_layers: int = 6
    transformer_config: PackedBiasTransformerEncoderBlockConfig = field(
        default_factory=PackedBiasTransformerEncoderBlockConfig
    )


class PackedBiasTransformerEncoderDense(PackedBaseComponent):
    """Packed Transformer Encoder composed of
    `PackedBiasTransformerEncoderBlockDense` layers.

    See `PackedBiasTransformerEncoderFull` for the fully-packed-bias sibling,
    and `BiasTransformerEncoder` for the dense (batched) sibling -
    convertible via `from_dense_module`/`to_dense_module`/
    `from_equivalent_module`.

    Args:
        in_features: Input feature dimension.
        bias_features: Bias feature dimension.
        config: Configuration for the encoder.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: PackedBiasTransformerEncoderConfig,
        context_dim: int = 0,
    ):
        """Initialize PackedBiasTransformerEncoderDense.

        Args:
            in_features: Input feature dimension.
            bias_features: Bias feature dimension.
            config: Configuration for the encoder.
            context_dim: Dimension of the context vector for conditioning.
        """
        super().__init__()
        self._config = config
        self._in_features = in_features
        self._bias_features = bias_features
        self._context_dim = context_dim

        self._layers = nn.ModuleList([
            PackedBiasTransformerEncoderBlockDense(
                in_features=in_features,
                bias_features=bias_features,
                config=config.transformer_config,
                context_dim=context_dim,
            )
            for _ in range(config.num_layers)
        ])

    # Narrower than BaseComponent's signature: only BiasTransformerEncoder valid here.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "BiasTransformerEncoder"
    ) -> "PackedBiasTransformerEncoderDense":
        """Construct a PackedBiasTransformerEncoderDense from a
        BiasTransformerEncoder.

        Args:
            dense_module: Source `BiasTransformerEncoder` instance.

        Returns:
            A new `PackedBiasTransformerEncoderDense` with weights copied
            from `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `BiasTransformerEncoder`.
        """
        from .bias_encoder import BiasTransformerEncoder

        if not isinstance(dense_module, BiasTransformerEncoder):
            raise TypeError(
                f"Expected a BiasTransformerEncoder, got {type(dense_module).__name__}."
            )
        packed_layers = [
            PackedBiasTransformerEncoderBlockDense.from_dense_module(layer)  # type: ignore
            for layer in dense_module._layers
        ]
        config = PackedBiasTransformerEncoderConfig(
            num_layers=len(packed_layers),
            transformer_config=packed_layers[0]._config,
        )
        packed_module = cls(
            dense_module.in_features,
            dense_module.in_bias_features,
            config,
            context_dim=dense_module.context_dim,
        ).to(next(packed_layers[0].parameters()))
        packed_module._layers = nn.ModuleList(packed_layers)
        return packed_module

    @classmethod
    @override
    def from_equivalent_module(
        cls, other: "BaseComponent"
    ) -> "PackedBiasTransformerEncoderDense":
        """Construct a PackedBiasTransformerEncoderDense from a
        PackedBiasTransformerEncoderFull, or (via `from_dense_module`) a
        BiasTransformerEncoder.

        Args:
            other: Source `PackedBiasTransformerEncoderFull` or
                `BiasTransformerEncoder` instance.

        Returns:
            A new `PackedBiasTransformerEncoderDense` with weights copied
            from `other`.
        """
        if not isinstance(other, PackedBiasTransformerEncoderFull):
            return super().from_equivalent_module(other)
        packed_layers = [
            PackedBiasTransformerEncoderBlockDense.from_equivalent_module(layer)  # type: ignore
            for layer in other._layers
        ]
        config = PackedBiasTransformerEncoderConfig(
            num_layers=len(packed_layers),
            transformer_config=packed_layers[0]._config,
        )
        new_module = cls(
            other.in_features,
            other.in_bias_features,
            config,
            context_dim=other.context_dim,
        ).to(next(packed_layers[0].parameters()))
        new_module._layers = nn.ModuleList(packed_layers)
        return new_module

    def to_dense_module(self) -> "BiasTransformerEncoder":
        """Construct a BiasTransformerEncoder equivalent to this instance.

        Returns:
            A new `BiasTransformerEncoder` with weights copied from this
            instance, including automatically converted layers.
        """
        from .bias_encoder import BiasTransformerEncoder

        return BiasTransformerEncoder.from_packed_module(self)

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        bias: BatchedMatrixTensor,
        max_seqlen: int | None = None,
        *,
        context: "BatchedContextTensor | PackedContextTensor | None" = None,
    ) -> PackedTensor:
        """Forward pass through the packed Bias Transformer Encoder.

        Args:
            x: Packed input tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths tensor.
            bias: Dense bias tensor of shape
                (batch_size, max_seqlen, max_seqlen, bias_features).
            max_seqlen: Maximum sequence length.
            context: Optional context tensor for conditioning, of shape
                (batch_size, context_dim) or (total_tokens, context_dim).

        Returns:
            Output tensor of shape (total_tokens, out_features).
        """
        for layer in self._layers:
            x = layer(x, cu_seqlens, bias, max_seqlen=max_seqlen, context=context)
        return x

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
        """Whether the encoder is using context vectors."""
        return self._context_dim > 0


class PackedBiasTransformerEncoderFull(PackedBaseComponent):
    """Packed Transformer Encoder composed of
    `PackedBiasTransformerEncoderBlockFull` layers.

    See `PackedBiasTransformerEncoderDense` for the dense-bias sibling, and
    `BiasTransformerEncoder` for the dense (batched) sibling - convertible
    via `from_dense_module`/`to_dense_module`/`from_equivalent_module`.

    Args:
        in_features: Input feature dimension.
        bias_features: Bias feature dimension.
        config: Configuration for the encoder.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: PackedBiasTransformerEncoderConfig,
        context_dim: int = 0,
    ):
        """Initialize PackedBiasTransformerEncoderFull.

        Args:
            in_features: Input feature dimension.
            bias_features: Bias feature dimension.
            config: Configuration for the encoder.
            context_dim: Dimension of the context vector for conditioning.
        """
        super().__init__()
        self._config = config
        self._in_features = in_features
        self._bias_features = bias_features
        self._context_dim = context_dim

        self._layers = nn.ModuleList([
            PackedBiasTransformerEncoderBlockFull(
                in_features=in_features,
                bias_features=bias_features,
                config=config.transformer_config,
                context_dim=context_dim,
            )
            for _ in range(config.num_layers)
        ])

    # Narrower than BaseComponent's signature: only BiasTransformerEncoder valid here.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "BiasTransformerEncoder"
    ) -> "PackedBiasTransformerEncoderFull":
        """Construct a PackedBiasTransformerEncoderFull from a
        BiasTransformerEncoder.

        Args:
            dense_module: Source `BiasTransformerEncoder` instance.

        Returns:
            A new `PackedBiasTransformerEncoderFull` with weights copied from
            `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `BiasTransformerEncoder`.
        """
        from .bias_encoder import BiasTransformerEncoder

        if not isinstance(dense_module, BiasTransformerEncoder):
            raise TypeError(
                f"Expected a BiasTransformerEncoder, got {type(dense_module).__name__}."
            )
        packed_layers = [
            PackedBiasTransformerEncoderBlockFull.from_dense_module(layer)  # type: ignore
            for layer in dense_module._layers  # type: ignore
        ]
        config = PackedBiasTransformerEncoderConfig(
            num_layers=len(packed_layers),
            transformer_config=packed_layers[0]._config,
        )
        packed_module = cls(
            dense_module.in_features,
            dense_module.in_bias_features,
            config,
            context_dim=dense_module.context_dim,
        ).to(next(packed_layers[0].parameters()))
        packed_module._layers = nn.ModuleList(packed_layers)
        return packed_module

    @classmethod
    @override
    def from_equivalent_module(
        cls, other: "BaseComponent"
    ) -> "PackedBiasTransformerEncoderFull":
        """Construct a PackedBiasTransformerEncoderFull from a
        PackedBiasTransformerEncoderDense, or (via `from_dense_module`) a
        BiasTransformerEncoder.

        Args:
            other: Source `PackedBiasTransformerEncoderDense` or
                `BiasTransformerEncoder` instance.

        Returns:
            A new `PackedBiasTransformerEncoderFull` with weights copied
            from `other`.
        """
        if not isinstance(other, PackedBiasTransformerEncoderDense):
            return super().from_equivalent_module(other)
        packed_layers = [
            PackedBiasTransformerEncoderBlockFull.from_equivalent_module(layer)  # type: ignore
            for layer in other._layers  # type: ignore
        ]
        config = PackedBiasTransformerEncoderConfig(
            num_layers=len(packed_layers),
            transformer_config=packed_layers[0]._config,
        )
        new_module = cls(
            other.in_features,
            other.in_bias_features,
            config,
            context_dim=other.context_dim,
        ).to(next(packed_layers[0].parameters()))
        new_module._layers = nn.ModuleList(packed_layers)
        return new_module

    def to_dense_module(self) -> "BiasTransformerEncoder":
        """Construct a BiasTransformerEncoder equivalent to this instance.

        Returns:
            A new `BiasTransformerEncoder` with weights copied from this
            instance, including automatically converted layers.
        """
        from .bias_encoder import BiasTransformerEncoder

        return BiasTransformerEncoder.from_packed_module(self)

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        packed_bias: th.Tensor,
        max_seqlen: int | None = None,
        *,
        context: "BatchedContextTensor | PackedContextTensor | None" = None,
    ) -> PackedTensor:
        """Forward pass through the packed Bias Transformer Encoder.

        Args:
            x: Packed input tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths tensor.
            packed_bias: Packed bias tensor of shape (total_pairs, bias_features)
                (see `pack_bias_matrix`).
            max_seqlen: Maximum sequence length.
            context: Optional context tensor for conditioning, of shape
                (batch_size, context_dim) or (total_tokens, context_dim).

        Returns:
            Output tensor of shape (total_tokens, out_features).
        """
        for layer in self._layers:
            x = layer(
                x, cu_seqlens, packed_bias, max_seqlen=max_seqlen, context=context
            )
        return x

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
        """Whether the encoder is using context vectors."""
        return self._context_dim > 0
