from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, TypeAlias

import jaxtyping as jt
import torch as th
from typing_extensions import override

from ml_utils.components.attention import (
    PackedBiasAttentionConfig,
    PackedSelfAttentionBiasDense,
    PackedSelfAttentionBiasFull,
    SelfAttentionBias,
)
from ml_utils.components.base import BaseComponent, PackedBaseComponent
from ml_utils.components.swiglu import PackedSwiGLUMLP, SwiGLUBackends, SwiGLUMLPConfig
from ml_utils.components.wrapper import (
    PackedResidual,
    PackedResidualWithContext,
    Residual,
    ResidualConfig,
    ResidualWithContext,
)
from ml_utils.torch_utils.types import (
    BatchedMatrixTensor,
    CulensTensor,
    PackedBiasTensor,
    PackedTensor,
)
from ml_utils.utils import exists

if TYPE_CHECKING:
    from .bias_encoder_block import BiasTransformerEncoderBlock

PackedContextTensor: TypeAlias = jt.Float[th.Tensor, " packed_length context_dim"]
BatchedContextTensor: TypeAlias = jt.Float[th.Tensor, " batch_size context_dim"]


@dataclass(frozen=True)
class PackedBiasTransformerEncoderBlockConfig:
    """Configuration for a packed transformer encoder block with bias attention.

    Args:
        attention_config: Configuration for the packed bias attention mechanism.
        residual_config: Configuration for the residual connections.
        swiglu_config: Configuration for the SwiGLU MLP.
    """

    attention_config: PackedBiasAttentionConfig = field(
        default_factory=PackedBiasAttentionConfig
    )
    residual_config: ResidualConfig = field(default_factory=ResidualConfig)
    swiglu_config: SwiGLUMLPConfig = field(default_factory=SwiGLUMLPConfig)


def _validate_and_expand_context(
    context: "BatchedContextTensor | PackedContextTensor | None",
    context_dim: int,
    using_context: bool,
    cu_seqlens: CulensTensor,
) -> "PackedContextTensor | None":
    """Validates context usage and expands a batched context to packed form."""
    if using_context != exists(context):
        raise ValueError(
            f"Context dimension mismatch. Expected context: {using_context}, "
            f"but got context: {exists(context)}"
        )
    if not exists(context):
        return None
    if context.shape[-1] != context_dim:
        raise ValueError(
            f"Context dimension mismatch. Expected: {context_dim}, "
            f"but got: {context.shape[-1]}"
        )
    if len(context) == len(cu_seqlens) - 1:
        return th.repeat_interleave(context, th.diff(cu_seqlens), dim=0)
    return context


def _clone_residual_wrapper(
    source: Residual | PackedResidual | ResidualWithContext | PackedResidualWithContext,
    new_wrapped_component: PackedBaseComponent,
) -> PackedResidual | PackedResidualWithContext:
    """Rebuilds a packed residual wrapper around an already-converted wrapped
    component, copying the wrapper's own (non-wrapped-component) weights.
    """
    if isinstance(source, ResidualWithContext | PackedResidualWithContext):
        target = PackedResidualWithContext(
            new_wrapped_component, source.context_dim, source._config
        ).to(next(new_wrapped_component.parameters()))
        target._load_context_mixer_state(source)
        return target
    target = PackedResidual(new_wrapped_component, source._config).to(
        next(new_wrapped_component.parameters())
    )
    target.norm.load_state_dict(source.norm.state_dict())
    if exists(source.layer_scale):
        assert target.layer_scale is not None
        target.layer_scale.data.copy_(source.layer_scale.data)
    return target


class PackedBiasTransformerEncoderBlockDense(PackedBaseComponent):
    """Packed transformer encoder block using dense-bias packed attention.

    Wraps `PackedSelfAttentionBiasDense` (packed q/k/v, dense bias) and a
    `PackedSwiGLUMLP` feed-forward, each in a residual connection. See
    `PackedBiasTransformerEncoderBlockFull` for the fully-packed-bias
    sibling, and `BiasTransformerEncoderBlock` for the dense (batched)
    sibling - convertible via `from_dense_module`/`to_dense_module`/
    `from_equivalent_module`.

    Args:
        in_features: Number of input features.
        bias_features: Number of bias features.
        config: Configuration for the encoder block.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: PackedBiasTransformerEncoderBlockConfig,
        context_dim: int = 0,
    ) -> None:
        """Initialize PackedBiasTransformerEncoderBlockDense.

        Args:
            in_features: Number of input features.
            bias_features: Number of bias features.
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
                PackedResidualWithContext,
                context_dim=context_dim,
                config=config.residual_config,
            )
            if context_dim
            else partial(PackedResidual, config=config.residual_config)
        )
        self._attention = residual_wrapper(
            PackedSelfAttentionBiasDense(
                in_features=in_features,
                bias_features=bias_features,
                config=config.attention_config,
            )
        )
        self._feed_forward = residual_wrapper(
            PackedSwiGLUMLP(in_features=in_features, config=config.swiglu_config)
        )

    # Narrower than BaseComponent's signature: only BiasTransformerEncoderBlock valid.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "BiasTransformerEncoderBlock"
    ) -> "PackedBiasTransformerEncoderBlockDense":
        """Construct a PackedBiasTransformerEncoderBlockDense from a
        BiasTransformerEncoderBlock.

        Args:
            dense_module: Source `BiasTransformerEncoderBlock` instance.

        Returns:
            A new `PackedBiasTransformerEncoderBlockDense` with weights
            copied from `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `BiasTransformerEncoderBlock`.
        """
        from .bias_encoder_block import BiasTransformerEncoderBlock

        if not isinstance(dense_module, BiasTransformerEncoderBlock):
            raise TypeError(
                f"Expected a BiasTransformerEncoderBlock, got "
                f"{type(dense_module).__name__}."
            )
        assert isinstance(dense_module._attention.wrapped_component, SelfAttentionBias)
        packed_attention = PackedSelfAttentionBiasDense.from_dense_module(
            dense_module._attention.wrapped_component
        )
        config = PackedBiasTransformerEncoderBlockConfig(
            attention_config=packed_attention._config,
            residual_config=dense_module._config.residual_config,
            swiglu_config=dense_module._config.swiglu_config,
        )
        packed_module = cls(
            dense_module.in_features,
            dense_module.in_bias_features,
            config,
            context_dim=dense_module.context_dim,
        ).to(next(packed_attention.parameters()))
        packed_module._attention = _clone_residual_wrapper(
            dense_module._attention, packed_attention
        )
        packed_module._feed_forward = dense_module._feed_forward.to_packed_module()
        return packed_module

    @classmethod
    @override
    def from_equivalent_module(
        cls, other: "BaseComponent"
    ) -> "PackedBiasTransformerEncoderBlockDense":
        """Construct a PackedBiasTransformerEncoderBlockDense from a
        PackedBiasTransformerEncoderBlockFull, or (via `from_dense_module`) a
        BiasTransformerEncoderBlock.

        Args:
            other: Source `PackedBiasTransformerEncoderBlockFull` or
                `BiasTransformerEncoderBlock` instance.

        Returns:
            A new `PackedBiasTransformerEncoderBlockDense` with weights
            copied from `other`.
        """
        if not isinstance(other, PackedBiasTransformerEncoderBlockFull):
            return super().from_equivalent_module(other)
        packed_attention = PackedSelfAttentionBiasDense.from_equivalent_module(
            other._attention.wrapped_component
        )
        # The feed-forward is a PackedSwiGLUMLP on both packed siblings - no
        # conversion needed, just an independent copy of its weights.
        assert isinstance(other._feed_forward.wrapped_component, PackedSwiGLUMLP)
        packed_feed_forward = deepcopy(other._feed_forward.wrapped_component)
        config = PackedBiasTransformerEncoderBlockConfig(
            attention_config=packed_attention._config,
            residual_config=other._config.residual_config,
            swiglu_config=other._config.swiglu_config,
        )
        new_module = cls(
            other.in_features,
            other.in_bias_features,
            config,
            context_dim=other.context_dim,
        ).to(next(packed_attention.parameters()))
        new_module._attention = _clone_residual_wrapper(
            other._attention, packed_attention
        )
        new_module._feed_forward = _clone_residual_wrapper(
            other._feed_forward, packed_feed_forward
        )
        return new_module

    def to_dense_module(self) -> "BiasTransformerEncoderBlock":
        """Construct a BiasTransformerEncoderBlock equivalent to this instance.

        Returns:
            A new `BiasTransformerEncoderBlock` with weights copied from this
            instance, including automatically converted wrapped components.
        """
        from .bias_encoder_block import BiasTransformerEncoderBlock

        return BiasTransformerEncoderBlock.from_packed_module(self)

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        bias: BatchedMatrixTensor,
        max_seqlen: int | None = None,
        *,
        context: "BatchedContextTensor | PackedContextTensor | None" = None,
    ) -> PackedTensor:
        """Forward pass through the packed bias-transformer encoder block.

        Args:
            x: Packed input tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths tensor.
            bias: Dense bias tensor of shape
                (batch_size, max_seqlen, max_seqlen, bias_features).
            max_seqlen: Maximum sequence length.
            context: Optional context tensor for conditioning, of shape
                (batch_size, context_dim) or (total_tokens, context_dim).

        Returns:
            Output tensor of shape (total_tokens, in_features).
        """
        context = _validate_and_expand_context(
            context, self.context_dim, self.using_context, cu_seqlens
        )
        if not self.using_context:
            x = self._attention(x, cu_seqlens, bias, max_seqlen=max_seqlen)
            return self._feed_forward(x, cu_seqlens=cu_seqlens)
        x = self._attention(
            x, cu_seqlens, bias, max_seqlen=max_seqlen, context=context
        )
        return self._feed_forward(x, context=context, cu_seqlens=cu_seqlens)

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


class PackedBiasTransformerEncoderBlockFull(PackedBaseComponent):
    """Packed transformer encoder block using fully-packed bias attention.

    Wraps `PackedSelfAttentionBiasFull` (packed q/k/v, packed bias) and a
    `PackedSwiGLUMLP` feed-forward, each in a residual connection. See
    `PackedBiasTransformerEncoderBlockDense` for the dense-bias sibling, and
    `BiasTransformerEncoderBlock` for the dense (batched) sibling -
    convertible via `from_dense_module`/`to_dense_module`/
    `from_equivalent_module`.

    Args:
        in_features: Number of input features.
        bias_features: Number of bias features.
        config: Configuration for the encoder block.
        context_dim: Dimension of the context vector for conditioning. If 0,
            no context conditioning is used.
    """

    def __init__(
        self,
        in_features: int,
        bias_features: int,
        config: PackedBiasTransformerEncoderBlockConfig,
        context_dim: int = 0,
    ) -> None:
        """Initialize PackedBiasTransformerEncoderBlockFull.

        Args:
            in_features: Number of input features.
            bias_features: Number of bias features.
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
                PackedResidualWithContext,
                context_dim=context_dim,
                config=config.residual_config,
            )
            if context_dim
            else partial(PackedResidual, config=config.residual_config)
        )
        self._attention = residual_wrapper(
            PackedSelfAttentionBiasFull(
                in_features=in_features,
                bias_features=bias_features,
                config=config.attention_config,
            )
        )
        self._feed_forward = residual_wrapper(
            PackedSwiGLUMLP(in_features=in_features, config=config.swiglu_config)
        )

    # Narrower than BaseComponent's signature: only BiasTransformerEncoderBlock valid.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "BiasTransformerEncoderBlock"
    ) -> "PackedBiasTransformerEncoderBlockFull":
        """Construct a PackedBiasTransformerEncoderBlockFull from a
        BiasTransformerEncoderBlock.

        Args:
            dense_module: Source `BiasTransformerEncoderBlock` instance.

        Returns:
            A new `PackedBiasTransformerEncoderBlockFull` with weights copied
            from `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `BiasTransformerEncoderBlock`.
        """
        from .bias_encoder_block import BiasTransformerEncoderBlock

        if not isinstance(dense_module, BiasTransformerEncoderBlock):
            raise TypeError(
                f"Expected a BiasTransformerEncoderBlock, got "
                f"{type(dense_module).__name__}."
            )
        assert isinstance(dense_module._attention.wrapped_component, SelfAttentionBias)
        packed_attention = PackedSelfAttentionBiasFull.from_dense_module(
            dense_module._attention.wrapped_component
        )
        config = PackedBiasTransformerEncoderBlockConfig(
            attention_config=packed_attention._config,
            residual_config=dense_module._config.residual_config,
            swiglu_config=dense_module._config.swiglu_config,
        )
        packed_module = cls(
            dense_module.in_features,
            dense_module.in_bias_features,
            config,
            context_dim=dense_module.context_dim,
        ).to(next(packed_attention.parameters()))
        packed_module._attention = _clone_residual_wrapper(
            dense_module._attention, packed_attention
        )
        packed_module._feed_forward = dense_module._feed_forward.to_packed_module()
        return packed_module

    @classmethod
    @override
    def from_equivalent_module(
        cls, other: "BaseComponent"
    ) -> "PackedBiasTransformerEncoderBlockFull":
        """Construct a PackedBiasTransformerEncoderBlockFull from a
        PackedBiasTransformerEncoderBlockDense, or (via `from_dense_module`)
        a BiasTransformerEncoderBlock.

        Args:
            other: Source `PackedBiasTransformerEncoderBlockDense` or
                `BiasTransformerEncoderBlock` instance.

        Returns:
            A new `PackedBiasTransformerEncoderBlockFull` with weights copied
            from `other`.
        """
        if not isinstance(other, PackedBiasTransformerEncoderBlockDense):
            return super().from_equivalent_module(other)
        packed_attention = PackedSelfAttentionBiasFull.from_equivalent_module(
            other._attention.wrapped_component
        )
        # The feed-forward is a PackedSwiGLUMLP on both packed siblings - no
        # conversion needed, just an independent copy of its weights.
        assert isinstance(other._feed_forward.wrapped_component, PackedSwiGLUMLP)
        packed_feed_forward = deepcopy(other._feed_forward.wrapped_component)
        config = PackedBiasTransformerEncoderBlockConfig(
            attention_config=packed_attention._config,
            residual_config=other._config.residual_config,
            swiglu_config=other._config.swiglu_config,
        )
        new_module = cls(
            other.in_features,
            other.in_bias_features,
            config,
            context_dim=other.context_dim,
        ).to(next(packed_attention.parameters()))
        new_module._attention = _clone_residual_wrapper(
            other._attention, packed_attention
        )
        new_module._feed_forward = _clone_residual_wrapper(
            other._feed_forward, packed_feed_forward
        )
        return new_module

    def to_dense_module(self) -> "BiasTransformerEncoderBlock":
        """Construct a BiasTransformerEncoderBlock equivalent to this instance.

        Returns:
            A new `BiasTransformerEncoderBlock` with weights copied from this
            instance, including automatically converted wrapped components.
        """
        from .bias_encoder_block import BiasTransformerEncoderBlock

        return BiasTransformerEncoderBlock.from_packed_module(self)

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        packed_bias: PackedBiasTensor,
        max_seqlen: int | None = None,
        *,
        context: "BatchedContextTensor | PackedContextTensor | None" = None,
    ) -> PackedTensor:
        """Forward pass through the packed bias-transformer encoder block.

        Args:
            x: Packed input tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths tensor.
            packed_bias: Packed bias tensor of shape (total_pairs, bias_features)
                (see `pack_bias_matrix`).
            max_seqlen: Maximum sequence length.
            context: Optional context tensor for conditioning, of shape
                (batch_size, context_dim) or (total_tokens, context_dim).

        Returns:
            Output tensor of shape (total_tokens, in_features).
        """
        context = _validate_and_expand_context(
            context, self.context_dim, self.using_context, cu_seqlens
        )
        if not self.using_context:
            x = self._attention(x, cu_seqlens, packed_bias, max_seqlen=max_seqlen)
            return self._feed_forward(x, cu_seqlens=cu_seqlens)
        x = self._attention(
            x, cu_seqlens, packed_bias, max_seqlen=max_seqlen, context=context
        )
        return self._feed_forward(x, context=context, cu_seqlens=cu_seqlens)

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
