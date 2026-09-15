"""Module providing common interfaces for attention functions across different backends.

There should generally be nothing of interest to import this module directly.
Generally all aspects that would be of interest are re-exported to attention/__init__.py
"""

from enum import StrEnum
from typing import Protocol, cast

import torch as th

from ._utils import FlashAttentionKWArgs
from .sdpa_bias import sdpa_bias_attention
from .torch_flash_interface import torch_flash_attention_interface
from .triton_bias import bias_flash_attention, math_bias_attention
from .triton_packed_bias import (
    pack_bias_matrix,
    packed_dense_bias_attention,
    packed_full_bias_attention,
)

try:
    from .flash_attention import common_flash_attention_interface
except ImportError:
    import logging

    logger = logging.getLogger(__name__)
    logger.warning(
        "flash attention could not be imported, falling back to torch implementation."
    )
    common_flash_attention_interface = torch_flash_attention_interface


class AttentionBiasModeEnum(StrEnum):
    math = "math"
    triton = "triton"
    sdpa = "sdpa"


class AttentionBiasFunctionInterface(Protocol):
    def __call__(
        self,
        q: th.Tensor,
        k: th.Tensor,
        v: th.Tensor,
        bias: th.Tensor | None = None,
        mask: th.Tensor | None = None,
        sm_scale: float | None = None,
    ) -> th.Tensor: ...


def select_bias_attention_function(
    bias_attention_mode: AttentionBiasModeEnum,
) -> AttentionBiasFunctionInterface:
    """Returns one of equivalent bias attention functions.

    Handler to select appropriate bias attention functions.
    Different implementations all have identical functional interfaces.
    Currently, 'math' and 'triton' implementations are supported.
    Would like to get xformers supported, but currently it's incompatible with
    flash-attn-4.

    Args:
        bias_attention_mode: Mode used to select the bias attention function.
            'math', 'triton', or 'sdpa' are supported methods.

    Returns:
        A bias attention function with the same functional interface as
        bias_flash_attention.
    """
    if bias_attention_mode == AttentionBiasModeEnum.triton:
        return bias_flash_attention
    if bias_attention_mode == AttentionBiasModeEnum.math:
        return math_bias_attention
    if bias_attention_mode == AttentionBiasModeEnum.sdpa:
        # th.compiler.disable's overloaded stub makes the decorated function's
        # inferred type wider than a plain callable; it is one at runtime.
        return cast("AttentionBiasFunctionInterface", sdpa_bias_attention)
    raise ValueError(f"Invalid bias attention mode: {bias_attention_mode}. ")


__all__ = [
    "AttentionBiasModeEnum",
    "FlashAttentionKWArgs",
    "bias_flash_attention",
    "common_flash_attention_interface",
    "math_bias_attention",
    "pack_bias_matrix",
    "packed_dense_bias_attention",
    "packed_full_bias_attention",
    "sdpa_bias_attention",
    "select_bias_attention_function",
    "torch_flash_attention_interface",
]
