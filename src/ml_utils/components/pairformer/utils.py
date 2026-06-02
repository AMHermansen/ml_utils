import warnings
from dataclasses import dataclass, field
from typing import Literal

from ml_utils.components.attention import AttentionBiasModeEnum
from ml_utils.components.attention.attention_config import BiasAttentionConfig
from ml_utils.components.swiglu import SwiGLUMLPConfig


@dataclass
class TriangleMultiplicationConfig:
    """Configuration for triangle multiplication operation.

    Attributes:
        norm_type: Type of normalization to use. Options are "layer", "rms", or None.
            Using no normalization is not recommended, and can lead to training
            instability.
        use_bias: Whether to include a bias term in the multiplication.
    """

    norm_type: Literal["layer", "rms"] | None = "rms"
    use_bias: bool = False


@dataclass
class TriangleAttentionConfig:
    """Configuration for triangle attention operation.

    Attributes:
        norm_type: Type of normalization to use. Options are "layer", "rms", or None.
            Using no normalization is not recommended, and can lead to training
            instability.
        use_bias: Whether to include a bias term in the attention mechanism.
        num_heads: Number of attention heads to use.
        bias_attention_mode: Mode for applying bias in attention.
    """

    norm_type: Literal["layer", "rms"] | None = "rms"
    use_bias: bool = False
    num_heads: int = 4
    bias_attention_mode: AttentionBiasModeEnum = AttentionBiasModeEnum.triton


@dataclass
class PairFormerBlockConfig:
    """Configuration for a single PairFormer block.

    Args:
        triangle_multiplication_config: Configuration for the triangle multiplication operation.
        triangle_attention_config: Configuration for the triangle attention operation.
        single_attention_config: Configuration for the single attention operation.
        pair_mlp_config: Configuration for the MLP applied to pair features.
        single_mlp_config: Configuration for the MLP applied to single features.
        norm_type: Type of normalization to use. Options are "layer", "rms", or None.
            This defines the norm layers to using before MLPs and Single attention.
        dropout_probability: Dropout probability to apply after each operation.
        compile_modules: Generally not encouraged. Performance tests seems to indicate
            better performance using custom triton kernels. This is the preferred way
            to compile the pairformer block, if you absolutely must.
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
