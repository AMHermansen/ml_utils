"""Exponential-moving-average utilities for a teacher/student momentum-encoder pair."""

import math

import torch as th
from torch import nn


@th.no_grad()
def ema_update_(target: nn.Module, source: nn.Module, momentum: float) -> None:
    """In-place exponential moving average of `source`'s parameters into `target`'s.

    Args:
        target: Module receiving the EMA update (e.g. a momentum/teacher
            network). Modified in place.
        source: Module supplying the new values (e.g. the trained/student
            network). Never modified.
        momentum: Weight retained from `target`'s current values, in [0, 1].
            `momentum=1` leaves `target` unchanged; `momentum=0` copies
            `source` exactly.

    Raises:
        ValueError: If `target` and `source` do not have identical parameter
            names.
    """
    target_parameters = dict(target.named_parameters())
    source_parameters = dict(source.named_parameters())
    if target_parameters.keys() != source_parameters.keys():
        raise ValueError(
            "target and source must have identical parameter names for an "
            f"EMA update; got {sorted(target_parameters.keys())} vs "
            f"{sorted(source_parameters.keys())}."
        )
    for name, target_parameter in target_parameters.items():
        source_parameter = source_parameters[name]
        target_parameter.mul_(momentum).add_(source_parameter, alpha=1.0 - momentum)


def cosine_schedule_value(
    step: int, total_steps: int, start: float, end: float
) -> float:
    """Value of a cosine ramp from `start` to `end` over `total_steps`.

    Args:
        step: Current step, expected `>= 0`.
        total_steps: Length of the ramp, in steps. Must be positive.
        start: Value at `step=0`.
        end: Value at `step >= total_steps`.

    Returns:
        The interpolated value at `step`.

    Raises:
        ValueError: If `total_steps` is not positive.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    progress = min(max(step / total_steps, 0.0), 1.0)
    return start + (end - start) * 0.5 * (1.0 - math.cos(math.pi * progress))
