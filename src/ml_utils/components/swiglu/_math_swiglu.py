import jaxtyping as jt
import torch as th
from torch.nn.functional import silu


def math_swiglu(
    tensor: jt.Float[th.Tensor, "... in_features"],
    inner_factor: float = 1.0,
    outer_factor: float = 1.0,
) -> jt.Float[th.Tensor, "... in_features // 2"]:
    """SwiGLU activation function.

    Applies the SwiGLU activation function to the input tensor.
    The input tensor is split into two halves along the last dimension.

    If the scaling factors are equal it corresponds to changing the multiplicative
    factor inside sigmoid alone of silu. If they are different it corresponds to a more
    general form of SwiGLU.

    Args:
        tensor: Input tensor of shape (..., in_features)
        inner_factor: Scaling factor applied inside silu. Defaults to 1.0.
        outer_factor: Scaling factor applied outside silu. Defaults to 1.0.

    Returns:
        Output tensor of shape (..., in_features // 2)
    """
    x, gate = tensor.chunk(2, dim=-1)
    return x * silu(inner_factor * gate) / outer_factor


def gated_linear_unit(
    tensor: jt.Float[th.Tensor, "... in_features"],
):
    """GLU activation function.

    Applies the GLU activation function to the input tensor.
    The input tensor is split into two halves along the last dimension.

    Args:
        tensor (jt.Float[th.Tensor, "... in_features"]): Input tensor of shape (..., in_features)

    Returns:
        jt.Float[th.Tensor, "... in_features // 2"]: Output tensor of shape (..., in_features // 2)
    """
    x, gate = tensor.chunk(2, dim=-1)
    return x * th.sigmoid(gate)
