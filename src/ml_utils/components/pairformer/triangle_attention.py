from typing import Literal

import einops
import torch as th
from torch import nn

from ml_utils.components.attention import (
    AttentionBiasModeEnum,
    select_bias_attention_function,
)
from ml_utils.components.utils import instantiate_norm_layer
from ml_utils.torch_utils.types import BatchedMatrixTensor
from ml_utils.utils import default

from .utils import TriangleAttentionConfig


def flatten_function(x: BatchedMatrixTensor) -> th.Tensor:
    batch_size, seq_length, seq_length, num_features = x.shape
    return x.reshape(batch_size * seq_length, seq_length, num_features)


def unflatten_function(
    x: th.Tensor, batch_size: int, seq_length: int
) -> BatchedMatrixTensor:
    return x.reshape(batch_size, seq_length, seq_length, -1)


def to_headed_shape(x: th.Tensor, num_heads: int) -> th.Tensor:
    _batch_size, _seq_length, num_features = x.shape
    head_dim = num_features // num_heads
    return x.unflatten(-1, (num_heads, head_dim)).transpose(1, 2)  # (B, H, N, D)


def from_headed_shape(x: th.Tensor) -> th.Tensor:
    return x.transpose(1, 2).flatten(-2)  # (B, N, C)


class TriangleAttention(nn.Module):
    """Triangle Attention module as described in AlphaFold3.

    Args:
        in_features: Number of input (pair) features
        config: Configuration for Triangle Attention
    """

    def __init__(
        self,
        in_features: int,
        direction: Literal["starting", "ending"] = "starting",
        config: TriangleAttentionConfig | None = None,
    ):
        """Instantiates Triangle Attention module.

        Args:
            in_features: Number of input (pair) features
            direction: Direction of attention ("starting" or "ending" node).
                Follows naming from AlphaFold3.
            config: Configuration for Triangle Attention
        """
        config = default(config, TriangleAttentionConfig())
        self._direction = direction
        super().__init__()
        self._in_features = in_features
        self._config = config

        self._bias_attention_mode = config.bias_attention_mode
        self._bias_attention_function = select_bias_attention_function(
            self._bias_attention_mode
        )

        self._norm = instantiate_norm_layer(config.norm_type, in_features)
        self._qkv_proj = nn.Linear(in_features, 3 * in_features, bias=config.use_bias)
        self._out_proj = nn.Linear(in_features, in_features, bias=config.use_bias)

        self._bias_proj = nn.Linear(in_features, config.num_heads, bias=config.use_bias)
        self._gate = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.Sigmoid(),
        )

        self._flatten_func = flatten_function
        self._unflatten_func = unflatten_function

        self._to_headed_shape = to_headed_shape
        self._from_headed_shape = from_headed_shape

    # Properties
    @property
    def should_flip_coordinates(self) -> bool:
        return self._direction == "ending"

    @property
    def attention_bias_mode(self) -> AttentionBiasModeEnum:
        return self._bias_attention_mode

    @attention_bias_mode.setter
    def attention_bias_mode(self, mode: AttentionBiasModeEnum) -> None:
        self._bias_attention_mode = mode
        self._bias_attention_function = select_bias_attention_function(mode)

    def forward(
        self,
        x: BatchedMatrixTensor,
        seq_lens: th.Tensor,
    ):
        """Forward pass of TriangleAttention.

        Args:
            x: BatchedMatrixTensor: Input tensor of shape (B, N, N, C)
            seq_lens: th.Tensor: Sequence lengths tensor of shape (B,)

        Returns:
            BatchedMatrixTensor: Output tensor of shape (B, N, N, C)
        """
        x_norm = self._norm(x)
        _batch_size, max_seq_len, *_ = x_norm.shape

        # Flipping coordinates captures symmetry of starting/ending definitions.
        if self.should_flip_coordinates:
            x_norm = einops.rearrange(x_norm, "b i j c -> b j i c")

        q, k, v = th.chunk(self._qkv_proj(x_norm), 3, dim=-1)
        # We're merging "head" into batch dimension, and using sequence "i" as head dimension instead
        # This enables the triton kernel to effectively broadcast the bias tensor across all "i".
        q_headed = einops.rearrange(
            q, "b i j (h c) -> (b h) j i c", h=self._config.num_heads
        )
        k_headed = einops.rearrange(
            k, "b i j (h c) -> (b h) j i c", h=self._config.num_heads
        )
        v_headed = einops.rearrange(
            v, "b i j (h c) -> (b h) j i c", h=self._config.num_heads
        )
        bias_proj = einops.rearrange(self._bias_proj(x_norm), "b j k h -> (b h) 1 j k")

        # # Bias applies coordinatewise differently depending on starting/ending node
        # if self.should_flip_coordinates:
        #     bias_proj = einops.rearrange(bias_proj, "b i j c -> b j i c")

        gate = self._gate(x_norm)
        attn_output = einops.rearrange(
            self._bias_attention_function(
                q=q_headed,
                k=k_headed,
                v=v_headed,
                bias=bias_proj,
                mask=self._construct_matrix_mask(seq_lens, max_seq_len),
            ),
            "(b h) j i c -> b i j (h c)",
            h=self._config.num_heads,
        )
        output = self._out_proj(attn_output * gate)
        if self.should_flip_coordinates:
            output = einops.rearrange(output, "b i j c -> b j i c")
        return output

    # Attention implementations
    def _math_attention_forward(
        self,
        x: BatchedMatrixTensor,
        seq_lens: th.Tensor,
    ):
        """Alternative forward pass using mathematical definition."""
        x_norm = self._norm(x)
        _batch_size, max_seq_len, *_ = x_norm.shape

        q, k, v = th.chunk(self._qkv_proj(x_norm), 3, dim=-1)
        bias = self._bias_proj(x_norm)
        bias = bias.permute(0, 3, 1, 2)  # (B, H, N, N)
        gate = self._gate(x_norm)

        q_h = q.unflatten(-1, (self._config.num_heads, -1)).permute(
            0, 3, 1, 2, 4
        )  # (B, H, N, N, D)
        k_h = k.unflatten(-1, (self._config.num_heads, -1)).permute(
            0, 3, 1, 2, 4
        )  # (B, H, N, N, D)
        v_h = v.unflatten(-1, (self._config.num_heads, -1)).permute(
            0, 3, 1, 2, 4
        )  # (B, H, N, N, D)

        score_transformer_string = (
            "bhijc,bhikc->bhijk"
            if not self.should_flip_coordinates
            else "bhijc,bhkjc->bhijk"
        )
        attn_out_string = (
            "bhijk,bhikc->bhijc"
            if not self.should_flip_coordinates
            else "bhijk,bhkjc->bhijc"
        )
        # Adjust broadcasting dimension of bias based on direction.
        # "Ending" broadcast over "j" (unsqueeze dim 3) and swap from "ik" to "ki".
        # "Starting" broadcast over "i" (unsqueeze dim 2)
        bias = (
            bias.unsqueeze(3).transpose(2, 4)
            if self.should_flip_coordinates
            else bias.unsqueeze(2)
        )

        scores = th.einsum(
            score_transformer_string,
            q_h,
            k_h,
        ) / th.sqrt(th.tensor(q_h.shape[-1], device=x_norm.device, dtype=x_norm.dtype))
        scores_with_bias = scores + bias
        mask = (
            (
                th.arange(
                    max_seq_len, device=x_norm.device, dtype=x_norm.dtype
                ).unsqueeze(0)
                >= seq_lens.unsqueeze(1)
            )
            .unsqueeze(1)
            .unsqueeze(1)
            .unsqueeze(1)
            .repeat(1, self._config.num_heads, max_seq_len, max_seq_len, 1)
        )
        scores_with_bias = scores_with_bias.masked_fill(mask, float("-inf"))
        attn_weights = th.softmax(scores_with_bias, dim=-1)
        attn_output = th.einsum(
            attn_out_string,
            attn_weights,
            v_h,
        )  # (B, H, N, N, D)
        attn_output_normal = attn_output.permute(0, 2, 3, 1, 4).flatten(-2)
        return self._out_proj(attn_output_normal * gate)

    def _construct_matrix_mask(self, seq_lens: th.Tensor, max_seq_len) -> th.Tensor:
        """Constructs the attention matrix mask."""
        batch_size = seq_lens.shape[0]
        valid = th.arange(max_seq_len, device=seq_lens.device).unsqueeze(
            0
        ) < seq_lens.unsqueeze(1)  # (batch_size, max_seq_len)

        valid = valid[:, None, None, :].expand(
            batch_size, 1, max_seq_len, max_seq_len
        )  # (B, 1, max_seq_len, max_seq_len)
        return valid.repeat_interleave(self._config.num_heads, dim=0)
