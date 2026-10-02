import logging

import torch as th
from torch import nn

from ml_utils.components import SwiGLUMLP
from ml_utils.components.attention import AttentionBiasMode, SelfAttentionBias
from ml_utils.components.swiglu import SwiGLUBackends
from ml_utils.components.utils import instantiate_norm_layer
from ml_utils.components.wrapper.residual import Residual, ResidualConfig
from ml_utils.torch_utils.types import BatchedMatrixTensor
from ml_utils.utils import default

from .triangle_attention import TriangleAttention
from .triangle_multiplication import TriangleMultiplication
from .utils import PairFormerBlockConfig


class PairFormerBlock(nn.Module):
    """Implements a single block of the PairFormer architecture.

    Args:
        single_features: Number of features in the single representations.
        pair_features: Number of features in the pair representations.
        config: Configuration for the PairFormer block.
    """

    def __init__(
        self,
        single_features: int,
        pair_features: int,
        config: PairFormerBlockConfig | None = None,
    ):
        """Initializes the PairFormer block.

        Args:
            single_features: Number of features in the single representations.
            pair_features: Number of features in the pair representations.
            config: Configuration for the PairFormer block.
        """
        config = default(config, PairFormerBlockConfig())
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._single_features = single_features
        self._pair_features = pair_features
        self._config = config

        residual_cfg = ResidualConfig(
            norm_name=config.norm_type,
            use_layer_scale=config.use_layer_scale,
        )

        self.triangle_multiplication_outgoing = Residual(
            TriangleMultiplication(
                in_features=pair_features,
                direction="outgoing",
                config=config.triangle_multiplication_config,
                dropout_probability=config.dropout_probability,
            ),
            config=residual_cfg,
        )
        self.triangle_multiplication_incoming = Residual(
            TriangleMultiplication(
                in_features=pair_features,
                direction="incoming",
                config=config.triangle_multiplication_config,
                dropout_probability=config.dropout_probability,
            ),
            config=residual_cfg,
        )
        self.triangle_attention_starting = Residual(
            TriangleAttention(
                in_features=pair_features,
                direction="starting",
                config=config.triangle_attention_config,
                dropout_probability=config.dropout_probability,
            ),
            config=residual_cfg,
        )
        self.triangle_attention_ending = Residual(
            TriangleAttention(
                in_features=pair_features,
                direction="ending",
                config=config.triangle_attention_config,
                dropout_probability=config.dropout_probability,
            ),
            config=residual_cfg,
        )
        self.pair_mlp = Residual(
            SwiGLUMLP(in_features=pair_features, config=config.pair_mlp_config),
            config=residual_cfg,
        )
        self.single_attention = Residual(
            SelfAttentionBias(
                in_features=single_features,
                bias_features=pair_features,
                config=config.single_attention_config,
            ),
            config=residual_cfg,
        )
        self.single_mlp = Residual(
            SwiGLUMLP(in_features=single_features, config=config.single_mlp_config),
            config=residual_cfg,
        )
        self._pre_single_attention_pair_norm = instantiate_norm_layer(
            self._config.norm_type, pair_features
        )

    def forward(
        self,
        single_features: th.Tensor,
        pair_features: BatchedMatrixTensor,
        seq_lens: th.Tensor,
        mask: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor]:
        """Forward pass of the PairFormer module.

        Args:
            single_features: Single representations of shape
                (batch_size, seq_len, single_features).
            pair_features: Pair representations of shape
                (batch_size, seq_len, seq_len, pair_features).
            seq_lens: Sequence lengths for each batch element. Shape (batch_size,).
            mask: Attention mask. Shape (batch_size, seq_len).

        Returns:
            Updated single and pair representations.
        """
        # Even though seq_lens and mask contain the same information, we require both
        # because some modules use seq_lens, while others use mask...
        # The interface is cleaned up in the PairFormer module.
        pair_features = self.triangle_multiplication_outgoing(pair_features, seq_lens)
        pair_features = self.triangle_multiplication_incoming(pair_features, seq_lens)
        pair_features = self.triangle_attention_starting(pair_features, seq_lens)
        pair_features = self.triangle_attention_ending(pair_features, seq_lens)
        pair_features = self.pair_mlp(pair_features)

        single_features = self.single_attention(
            single_features,
            bias=self._pre_single_attention_pair_norm(pair_features),
            mask=mask,
        )
        single_features = self.single_mlp(single_features)
        return single_features, pair_features

    @property
    def in_features(self) -> int:
        """Number of input features in the primary sequences."""
        return self._single_features

    @property
    def pair_features(self) -> int:
        """Number of input features in the pairwise representations."""
        return self._pair_features

    @property
    def single_features(self) -> int:
        """Alias for in_features."""
        return self._single_features

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        """Current SwiGLU backend (read from single_mlp, warns if ambiguous)."""
        if self._config.compile_modules:  # torch compile forces math path.
            return "math"
        assert isinstance(self.single_mlp.wrapped_component, SwiGLUMLP)
        assert isinstance(self.pair_mlp.wrapped_component, SwiGLUMLP)
        if (
            self.single_mlp.wrapped_component.swiglu_backend
            != self.pair_mlp.wrapped_component.swiglu_backend
        ):
            self._logger.warning("Ambiguous swiglu backend")
        return self.single_mlp.wrapped_component.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, swiglu_backend: SwiGLUBackends) -> None:
        if self._config.compile_modules:
            return
        assert isinstance(self.single_mlp.wrapped_component, SwiGLUMLP)
        assert isinstance(self.pair_mlp.wrapped_component, SwiGLUMLP)
        self.single_mlp.wrapped_component.swiglu_backend = swiglu_backend
        self.pair_mlp.wrapped_component.swiglu_backend = swiglu_backend

    @property
    def attention_bias_mode(self) -> AttentionBiasMode:
        """Current attention bias backend (warns if ambiguous across sub-modules)."""
        assert isinstance(self.single_attention.wrapped_component, SelfAttentionBias)
        assert isinstance(
            self.triangle_attention_ending.wrapped_component, TriangleAttention
        )
        assert isinstance(
            self.triangle_attention_starting.wrapped_component, TriangleAttention
        )
        if not (
            self.single_attention.wrapped_component.attention_bias_mode
            == self.triangle_attention_ending.wrapped_component.attention_bias_mode
            == self.triangle_attention_starting.wrapped_component.attention_bias_mode
        ):
            self._logger.warning("Ambiguous attention bias backend")
        return self.single_attention.wrapped_component.attention_bias_mode

    @attention_bias_mode.setter
    def attention_bias_mode(self, attention_bias_mode: AttentionBiasMode) -> None:
        assert isinstance(self.single_attention.wrapped_component, SelfAttentionBias)
        assert isinstance(
            self.triangle_attention_ending.wrapped_component, TriangleAttention
        )
        assert isinstance(
            self.triangle_attention_starting.wrapped_component, TriangleAttention
        )
        self.single_attention.wrapped_component.attention_bias_mode = (
            attention_bias_mode
        )
        self.triangle_attention_ending.wrapped_component.attention_bias_mode = (
            attention_bias_mode
        )
        self.triangle_attention_starting.wrapped_component.attention_bias_mode = (
            attention_bias_mode
        )
