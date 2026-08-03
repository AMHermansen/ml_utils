import logging
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

import jaxtyping as jt
import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import BaseComponent
from ml_utils.components.wrapper.base import PackedAdapter
from ml_utils.utils import default

from ._triton_swiglu import math_swiglu, triton_swiglu

SwiGLUBackends: TypeAlias = Literal["math", "triton"]


class SwishInterface(Protocol):
    def __call__(
        self,
        tensor: jt.Float[th.Tensor, "... in_features"],
        inner_factor: float = 1.0,
        outer_factor: float = 1.0,
    ) -> jt.Float[th.Tensor, "... in_features // 2"]: ...


def select_swiglu_function(backend: SwiGLUBackends) -> SwishInterface:
    if backend == "math":
        return math_swiglu
    if backend == "triton":
        return triton_swiglu
    raise ValueError(f"Unknown SwiGLU mode: {backend}")


def swish_gated_linear_unit(
    tensor: jt.Float[th.Tensor, "... in_features"],
    inner_factor: float = 1.0,
    outer_factor: float = 1.0,
    *,
    backend: SwiGLUBackends = "math",
):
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

    Keyword Args:
        backend: SwiGLU backend. Defaults to "math".

    Returns:
        Output tensor of shape (..., in_features // 2)
    """
    return select_swiglu_function(backend)(tensor, inner_factor, outer_factor)


class SwiGLU(nn.Module):
    """SwiGLU activation.

    Args:
        mode: Literal["swish", "mp", "gelu", "silu"]: Mode of SwiGLU activation.
            If "swish", uses standard SwiGLU.
            If "mp", uses the Magnitude-Preserving SwiGLU variant from EDM2.
            If "gelu", uses the GeLU approximation using swish.

    Keyword Args:
        backend: SwiGLU backend to use.
            If math uses a naive mathematical implementation in pytorch.
            If triton uses a fused triton kernel.
    """

    def __init__(
        self,
        mode: Literal["swish", "mp", "gelu", "silu"] = "swish",
        *,
        backend: SwiGLUBackends = "triton",
    ):
        """SwiGLU activation.

        Args:
            mode: Literal["swish", "mp", "gelu", "silu"]: Mode of SwiGLU activation.
                If "swish", uses standard SwiGLU.
                If "mp", uses the Magnitude-Preserving SwiGLU variant from EDM2.
                If "gelu", uses the GeLU approximation using swish.

        Keyword Args:
            backend: SwiGLU backend to use.
                If math uses a naive mathematical implementation in pytorch.
                If triton uses a fused triton kernel.
        """
        super().__init__()

        self._swiglu_backend: SwiGLUBackends = backend
        self._swiglu_function = select_swiglu_function(backend)

        self._logger = logging.getLogger(self.__class__.__name__)
        self._has_warned_cpu = False

        if mode in {"swish", "silu"}:
            self.inner_factor, self.outer_factor = 1.0, 1.0
        elif mode == "mp":
            self.inner_factor, self.outer_factor = 1.0, 0.596
            # See https://arxiv.org/abs/2312.02696 Eq: 80
        elif mode == "gelu":
            self.inner_factor, self.outer_factor = 1.702, 1.702
            # See https://arxiv.org/abs/1606.08415 Section 2
        else:
            raise ValueError(f"Unknown mode: {mode}")

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        return self._swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        self._swiglu_backend = backend
        self._swiglu_function = select_swiglu_function(backend)

    def forward(
        self, tensor: jt.Float[th.Tensor, "... in_features"]
    ) -> jt.Float[th.Tensor, "... (in_features//2)"]:  # noqa: F821
        active_backend = self._swiglu_backend
        if tensor.device == th.device("cpu") and self._swiglu_backend == "triton":
            if not self._has_warned_cpu:
                self._logger.warning(
                    "Impossible to use tensors on cpu, while using swiglu-triton backend, switching to math-backend."
                )
                self._has_warned_cpu = True
            active_backend = "math"
        swiglu_func = select_swiglu_function(active_backend)

        return swiglu_func(
            tensor,
            inner_factor=self.inner_factor,
            outer_factor=self.outer_factor,
        )


@dataclass
class SwiGLUMLPConfig:
    """Configuration for SwiGLU MLP.

    Attributes:
        upscale_factor (float, optional): Factor to upscale the hidden layer.
                Defaults to 2.0.
        mode: Literal["swish", "mp", "gelu", "silu"]: Mode of SwiGLU activation.
            If "swish"/"silu", uses standard SwiGLU.
            If "mp", uses the Magnitude-Preserving SwiGLU variant from EDM2.
            If "gelu", uses the GeLU approximation using swish.
        backend: SwiGLU backend to use.
    """

    upscale_factor: float = 2.0
    mode: Literal["swish", "mp", "gelu", "silu"] = "swish"
    backend: SwiGLUBackends = "triton"


class SwiGLUMLP(BaseComponent):
    def __init__(
        self,
        in_features: int,
        config: SwiGLUMLPConfig | None = None,
    ):
        """MLP with SwiGLU activation.

        Args:
            in_features (int): Number of input features.
            config: Configuration for the the SwiGLU MLP. For more information see `SwiGLUMLPConfig`.
        """
        super().__init__()
        config = default(config, SwiGLUMLPConfig())
        hidden_dimension = int(in_features * config.upscale_factor)
        self._hidden_dimension = hidden_dimension
        self._in_proj = nn.Linear(in_features, 2 * hidden_dimension)
        self._activation = SwiGLU(mode=config.mode, backend=config.backend)
        self._out_proj = nn.Linear(hidden_dimension, in_features)
        self._features = in_features
        self._mode = config.mode

    @property
    @override
    def out_features(self) -> int:
        return self._features

    @property
    @override
    def in_features(self) -> int:
        return self._features

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        return self._activation.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        self._activation.swiglu_backend = backend

    def forward(
        self, tensor: jt.Float[th.Tensor, "... in_features"]
    ) -> jt.Float[th.Tensor, "... in_features"]:
        return self._out_proj(self._activation(self._in_proj(tensor)))


class PackedSwiGLUMLP(PackedAdapter):
    """Adapts SwiGLUMLP to the PackedBaseComponent contract.

    SwiGLUMLP itself is packed/unpacked-agnostic (a plain per-token MLP with no
    sequence-boundary dependency) and stays that way - this adapter exists purely
    so it can be wrapped by a packed-format Residual alongside genuinely packed
    components (attention).

    Args:
        in_features: Number of input features.
        config: Configuration for the SwiGLU MLP. See `SwiGLUMLPConfig`.
    """

    def __init__(
        self,
        in_features: int,
        config: SwiGLUMLPConfig | None = None,
    ) -> None:
        """Constructor for PackedSwiGLUMLP.

        Args:
            in_features: Number of input features.
            config: Configuration for the SwiGLU MLP. See `SwiGLUMLPConfig`.
        """
        super().__init__(SwiGLUMLP(in_features, config))

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert isinstance(self.wrapped_component, SwiGLUMLP)
        return self.wrapped_component.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends) -> None:
        assert isinstance(self.wrapped_component, SwiGLUMLP)
        self.wrapped_component.swiglu_backend = backend
