"""Module providing common interfaces for attention functions across different backends.

There should generally be nothing of interest to import this module directly.
Generally all aspects that would be of interest are re-exported to attention/__init__.py
"""

from enum import StrEnum
from typing import Protocol

import torch as th

from ._utils import FlashAttentionKWArgs
from .torch_flash_interface import torch_flash_attention_interface
from .triton_bias import bias_flash_attention, math_bias_attention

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
            'math' or 'triton' are only supported methods.

    Returns:
        A bias attention function with the same functional interface as bias_flash_attention.
    """
    if bias_attention_mode == AttentionBiasModeEnum.triton:
        return bias_flash_attention
    if bias_attention_mode == AttentionBiasModeEnum.math:
        return math_bias_attention
    raise ValueError(f"Invalid bias attention mode: {bias_attention_mode}. ")


__all__ = [
    "AttentionBiasModeEnum",
    "FlashAttentionKWArgs",
    "bias_flash_attention",
    "common_flash_attention_interface",
    "math_bias_attention",
    "select_bias_attention_function",
    "torch_flash_attention_interface",
]
