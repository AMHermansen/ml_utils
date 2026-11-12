from dataclasses import replace
from functools import partial
from typing import cast

import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import PackedBaseComponent
from ml_utils.torch_utils.misc import is_increasing_sequence
from ml_utils.torch_utils.packing import get_packed_position_ids
from ml_utils.torch_utils.types import (
    CulensTensor,
    PackedMHATensor,
    PackedQKVTensor,
    PackedTensor,
)
from ml_utils.utils import default, exists

from . import FlashAttentionKWArgs
from ._backends import (
    common_flash_attention_interface,
    torch_flash_attention_interface,
)
from ._utils import (
    convert_from_headed_layout,
    convert_to_headed_and_qkvmerged_layout,
    convert_to_headed_layout,
)
from .attention_config import SelfAttentionConfig
from .qk_norm import QKNorm
from .qkv_linear import QKVLinear
from .rotary import apply_rotary_embedding


class PackedSelfAttention(PackedBaseComponent):
    """Multi-head self-attention layer for packed sequences.

    Args:
        in_features: Dimension of the input and output features.
        config: Configuration for the self-attention layer. See `SelfAttentionConfig`.
            for detailed explanations.
    """

    def __init__(
        self,
        in_features: int,
        config: SelfAttentionConfig | None = None,
    ):
        """Constructor for PackedSelfAttention.

        Args:
            in_features: Dimension of the input and output features.
            config: Configuration for the self-attention layer. See `SelfAttentionConfig`.

        Raises:
            ValueError: If dimension is not divisible by nheads.
        """
        config = default(config, SelfAttentionConfig())
        assert isinstance(config, SelfAttentionConfig)
        super().__init__()
        if in_features % config.nheads != 0:
            raise ValueError("dimension must be divisible by nheads")
        if in_features // config.nheads < 16:
            raise ValueError(
                f"Minimal allowed dimension for attention heads is 16 got {in_features=} and {config.nheads=}"
            )
        self._nheads = config.nheads
        self._dimension = in_features
        self._qkv_bias = config.qkv_bias
        self._qk_norm_type = config.qk_norm_type
        self._include_qk_norm = exists(config.qk_norm_type)
        self._train_flash_attention_kwargs = (
            config.flash_attention_kwargs
            if exists(config.flash_attention_kwargs)
            else FlashAttentionKWArgs()
        )
        self._eval_flash_attention_kwargs = replace(
            self._train_flash_attention_kwargs,
            dropout_p=0.0,  # No dropout during evaluation
        )
        self._use_flash_attention = config.use_flash_attention
        self._rope_base = config.rope_base
        self._convert_to_headed_and_merged_layout = partial(
            convert_to_headed_and_qkvmerged_layout,
            nheads=config.nheads,
        )
        self._convert_to_headed_layout = partial(
            convert_to_headed_layout,
            nheads=config.nheads,
        )
        self._convert_from_headed_layout = partial(
            convert_from_headed_layout,
            nheads=config.nheads,
        )
        self._attention_function = (
            common_flash_attention_interface
            if config.use_flash_attention
            else torch_flash_attention_interface
        )

        # QKNorm only gets initialized if self._qk_norm_type is not None
        # Somehow type checker fails to realize that so disabling the check here
        self._qk_norm = (
            QKNorm(in_features // config.nheads, norm_type=self._qk_norm_type)  # type: ignore
            if self._include_qk_norm
            else None
        )
        self._qkv_proj = QKVLinear(
            in_features,
            bias=config.qkv_bias,
            split_qkv=config.split_qkv,
        )
        self._out_proj = nn.Linear(in_features, in_features)

    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        max_seqlen: int | None,
    ) -> PackedTensor:
        """Forward pass of the packed self-attention layer.

        Args:
            x: Packed input tensor of shape (packed_length, dimension)
            cu_seqlens: Cumulative lengths tensor of shape (batch_size + 1)
            max_seqlen: Maximum sequence length in the batch. If None, it will be
                inferred from `culens`.

        Returns:
            Packed output tensor of shape (packed_length, dimension)
        """
        assert is_increasing_sequence(cu_seqlens), (
            "cu_seqlens must be an increasing sequence"
        )
        flash_attention_kwargs = (
            self._train_flash_attention_kwargs
            if self.training
            else self._eval_flash_attention_kwargs
        )
        position_ids = (
            None if self._rope_base is None else get_packed_position_ids(cu_seqlens)
        )
        qkv = self._extract_qkv(x, position_ids)

        out = self._attention_function(
            qkv,
            cu_seqlens_q=cu_seqlens,
            max_seqlen_q=max_seqlen,
            flash_attn_kwargs=flash_attention_kwargs,
        )
        out = self._convert_from_headed_layout(out)
        return self._out_proj(out)

    def _extract_qkv(
        self, x: PackedTensor, position_ids: th.Tensor | None = None
    ) -> PackedMHATensor | PackedQKVTensor:
        if self._qkv_proj.split_qkv:
            # Separate projections for Q, K, V
            q, k, v = self._qkv_proj(x)
            if self._include_qk_norm:
                assert self._qk_norm is not None
                q, k = self._qk_norm(q, k)
                q = q.to(x.dtype)
                k = k.to(x.dtype)
            qkv = q, k, v
        else:
            qkv = self._convert_to_headed_and_merged_layout(self._qkv_proj(x))
            # Combined projection for Q, K, V
            if self._include_qk_norm:
                assert self._qk_norm is not None
                q, k, v = th.unbind(qkv, dim=1)
                q, k = self._qk_norm(q, k)
                q = q.to(x.dtype)
                k = k.to(x.dtype)
                qkv = q, k, v
        if position_ids is not None:
            qkv = self._rotate_query_and_key(qkv, position_ids)
        return qkv  # type: ignore

    def _rotate_query_and_key(
        self, qkv: PackedMHATensor | PackedQKVTensor, position_ids: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """Apply rotary embeddings to the queries and keys of a qkv in either layout."""
        assert self._rope_base is not None
        query, key, value = qkv if isinstance(qkv, tuple) else th.unbind(qkv, dim=1)
        return (
            apply_rotary_embedding(query, position_ids, self._rope_base),
            apply_rotary_embedding(key, position_ids, self._rope_base),
            value,
        )

    @override
    def reset_parameters(
        self,
        init_qkv_std: float | None = None,
        init_proj_std: float | None = None,
        factor: float = 1.0,
    ):
        """Initialize the weights of the attention layer.

        Args:
            init_qkv_std: Standard deviation for initializing attention weights.
                If None, defaults to 0.02.
            init_proj_std: Standard deviation for initializing projection weights.
                If None, defaults to 0.02.
            factor: Scaling factor for initialization standard deviations.
        """
        init_qkv_std = (
            init_qkv_std if init_qkv_std is not None else self.in_features**-0.5
        )
        proj_std = (
            init_proj_std
            if init_proj_std is not None
            else cast("float", init_qkv_std) * factor
        )

        self._qkv_proj.reset_parameters(
            init_std=init_qkv_std,
        )
        nn.init.normal_(self._out_proj.weight, std=proj_std)
        if self._out_proj.bias is not None:
            nn.init.zeros_(self._out_proj.bias)

    @property
    def use_flash_attention(self) -> bool:
        """Get whether flash attention is used."""
        return self._use_flash_attention

    @use_flash_attention.setter
    def use_flash_attention(self, value: bool) -> None:
        """Set whether to use flash attention or standard attention."""
        self._use_flash_attention = value
        self._attention_function = (
            common_flash_attention_interface
            if value
            else torch_flash_attention_interface
        )

    @property
    @override
    def in_features(self) -> int:
        return self._dimension

    @property
    @override
    def out_features(self) -> int:
        return self._dimension
