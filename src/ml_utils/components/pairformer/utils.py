import warnings
from dataclasses import dataclass, field
from typing import Literal

import torch as th
from torch import nn

from ml_utils.components.attention import AttentionBiasMode
from ml_utils.components.attention.attention_config import BiasAttentionConfig
from ml_utils.components.swiglu import SwiGLUMLPConfig
from ml_utils.utils import exists


class Dropout(nn.Module):
    """Row and column dropout for PairFormer triangle operations.

    Args:
        probability: Dropout probability.
        axis: Axis along which to drop entire slices. "row", "column", or None
            for standard element-wise dropout.
    """

    def __init__(
        self,
        probability: float = 0.25,
        *,
        axis: Literal["row", "column"] | None = None,
    ) -> None:
        """Initialise dropout module.

        Args:
            probability: Dropout probability.
            axis: Axis along which to drop entire slices.
        """
        super().__init__()
        self._dropout = nn.Dropout(probability)
        self._axis = axis

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Apply dropout.

        Args:
            x: Input tensor.

        Returns:
            Tensor with dropout applied.
        """
        self._verify_valid_axis(x)
        if not exists(self._axis):
            return self._dropout(x)
        ones = self._construct_ones_tensor(x)
        return x * self._dropout(ones)

    def _verify_valid_axis(self, x: th.Tensor) -> None:
        """Raise if axis-specific dropout is requested on a non-4D tensor."""
        if self._axis in {"row", "column"} and x.ndim != 4:
            raise ValueError(
                f"Input tensor must be 4-dimensional when dropping rows or columns, "
                f"but got {x.ndim} dimensions."
            )

    def _construct_ones_tensor(self, x: th.Tensor) -> th.Tensor:
        """Build a broadcastable ones tensor for the given axis."""
        batch_size, n_rows, n_cols, features = x.shape
        if self._axis == "row":
            return th.ones(
                (batch_size, 1, n_cols, features), device=x.device, dtype=x.dtype
            )
        if self._axis == "column":
            return th.ones(
                (batch_size, n_rows, 1, features), device=x.device, dtype=x.dtype
            )
        raise ValueError(f"Invalid axis: {self._axis}")


@dataclass
class TriangleMultiplicationConfig:
    """Configuration for triangle multiplication operation.

    Attributes:
        norm_type: Type of normalization for the internal output projection. Options
            are "layer", "rms", or None. This is the norm applied inside
            `_out_operation`, not a pre-norm (pre-norm is handled by the Residual
            wrapper at the caller level).
        use_bias: Whether to include a bias term in the multiplication.
    """

    norm_type: Literal["layer", "rms"] | None = "rms"
    use_bias: bool = False


@dataclass
class TriangleAttentionConfig:
    """Configuration for triangle attention operation.

    Attributes:
        use_bias: Whether to include a bias term in the attention mechanism.
        num_heads: Number of attention heads to use.
        bias_attention_mode: Mode for applying bias in attention. If None,
            resolves via the `ML_UTILS_BIAS_ATTENTION_BACKEND` environment
            variable, falling back to "triton" if that is also unset.
            `ML_UTILS_BIAS_ATTENTION_BACKEND_OVERRIDE` always wins over this
            field when set. See `select_bias_attention_function`.
    """

    use_bias: bool = False
    num_heads: int = 4
    bias_attention_mode: AttentionBiasMode | None = None


@dataclass
class PairFormerBlockConfig:
    """Configuration for a single PairFormer block.

    Args:
        triangle_multiplication_config: Configuration for triangle multiplication.
        triangle_attention_config: Configuration for triangle attention.
        single_attention_config: Configuration for the single attention operation.
        pair_mlp_config: Configuration for the MLP applied to pair features.
        single_mlp_config: Configuration for the MLP applied to single features.
        norm_type: Type of normalization to use. Options are "layer", "rms", or None.
            This defines the norm layers to using before MLPs and Single attention.
        use_layer_scale: Whether to apply layer scaling to sub-components.
        dropout_probability: Dropout probability to apply after each operation.
        compile_modules: Deprecated, no longer used - setting this raises a
            `DeprecationWarning`. Compile the entire model externally instead.
    """

    triangle_multiplication_config: TriangleMultiplicationConfig = field(
        default_factory=TriangleMultiplicationConfig
    )
    triangle_attention_config: TriangleAttentionConfig = field(
        default_factory=TriangleAttentionConfig
    )
    single_attention_config: BiasAttentionConfig = field(
        default_factory=BiasAttentionConfig
    )
    pair_mlp_config: SwiGLUMLPConfig = field(default_factory=SwiGLUMLPConfig)
    single_mlp_config: SwiGLUMLPConfig = field(default_factory=SwiGLUMLPConfig)

    norm_type: Literal["layer", "rms"] | None = "rms"
    use_layer_scale: bool = False
    dropout_probability: float = 0.25
    # Deprecated
    compile_modules: bool = False

    def __post_init__(self):
        if self.compile_modules:
            warnings.warn(
                "PairFormerBlockConfig.compile_modules is no longer used. "
                "Instead compile the entire model as is.",
                DeprecationWarning,
                stacklevel=2,
            )


@dataclass
class PairFormerConfig:
    """Configuration for the PairFormer model.

    Attributes:
        num_layers: Number of PairFormer blocks to stack.
        block_config: Configuration for each PairFormer block.
    """

    num_layers: int = 4
    block_config: PairFormerBlockConfig = field(default_factory=PairFormerBlockConfig)
