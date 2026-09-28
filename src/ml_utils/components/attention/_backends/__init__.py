"""Module providing common interfaces for attention functions across different backends.

There should generally be nothing of interest to import this module directly.
Generally all aspects that would be of interest are re-exported to attention/__init__.py
"""

import logging
from typing import Final, Literal, Protocol, TypeAlias, cast, get_args

import torch as th

from ml_utils.env_backend import _resolve_backend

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


AttentionBiasMode: TypeAlias = Literal["math", "triton", "sdpa"]

BIAS_ATTENTION_BACKEND_ENV_VAR: Final = "ML_UTILS_BIAS_ATTENTION_BACKEND"
BIAS_ATTENTION_BACKEND_OVERRIDE_ENV_VAR: Final = (
    "ML_UTILS_BIAS_ATTENTION_BACKEND_OVERRIDE"
)


def _parse_bias_attention_mode(raw_value: str) -> AttentionBiasMode:
    """Validate a raw string against the supported bias attention modes."""
    if raw_value not in get_args(AttentionBiasMode):
        raise ValueError(
            f"'{raw_value}' is not a valid bias attention mode; "
            f"expected one of {get_args(AttentionBiasMode)}"
        )
    return cast("AttentionBiasMode", raw_value)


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
    bias_attention_mode: AttentionBiasMode | None,
    default: AttentionBiasMode = "math",
    logger: logging.Logger | None = None,
) -> AttentionBiasFunctionInterface:
    """Returns one of equivalent bias attention functions.

    Handler to select appropriate bias attention functions.
    Different implementations all have identical functional interfaces.
    Currently, 'math' and 'triton' implementations are supported.

    If `bias_attention_mode` is None, it resolves via the
    `ML_UTILS_BIAS_ATTENTION_BACKEND` environment variable, falling back to
    `default` if that is also unset. `ML_UTILS_BIAS_ATTENTION_BACKEND_OVERRIDE`
    takes precedence over everything else, including an explicit
    `bias_attention_mode`, when set. If `logger` is given and an environment
    variable determines the result, that is logged at INFO level once per
    distinct value - repeated calls with the same outcome do not log again.

    Args:
        bias_attention_mode: Mode used to select the bias attention function, or
            None to resolve one from the environment. 'math', 'triton', or
            'sdpa' are supported methods.
        default: Mode used when `bias_attention_mode` is None and
            `ML_UTILS_BIAS_ATTENTION_BACKEND` is unset.
        logger: Logger to report environment-variable-driven resolutions to.
            No logging happens if omitted.

    Returns:
        A bias attention function with the same functional interface as
        bias_flash_attention.

    Raises:
        ValueError: An environment variable names an unsupported mode.
    """
    resolved_mode = _resolve_backend(
        bias_attention_mode,
        _parse_bias_attention_mode,
        BIAS_ATTENTION_BACKEND_ENV_VAR,
        BIAS_ATTENTION_BACKEND_OVERRIDE_ENV_VAR,
        default,
        logger=logger,
    )
    if resolved_mode == "triton":
        return bias_flash_attention
    if resolved_mode == "math":
        return math_bias_attention
    if resolved_mode == "sdpa":
        # th.compiler.disable's overloaded stub makes the decorated function's
        # inferred type wider than a plain callable; it is one at runtime.
        return cast("AttentionBiasFunctionInterface", sdpa_bias_attention)
    raise ValueError(f"Invalid bias attention mode: {resolved_mode}. ")


__all__ = [
    "BIAS_ATTENTION_BACKEND_ENV_VAR",
    "BIAS_ATTENTION_BACKEND_OVERRIDE_ENV_VAR",
    "AttentionBiasMode",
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
