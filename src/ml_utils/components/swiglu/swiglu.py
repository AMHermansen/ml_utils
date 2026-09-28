import logging
from dataclasses import dataclass
from typing import Final, Literal, Protocol, TypeAlias, cast, get_args

import jaxtyping as jt
import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import BaseComponent
from ml_utils.components.wrapper.base import PackedAdapter
from ml_utils.env_backend import _resolve_backend
from ml_utils.utils import default

from ._triton_swiglu import math_swiglu, triton_swiglu

SwiGLUBackends: TypeAlias = Literal["math", "triton"]

SWIGLU_BACKEND_ENV_VAR: Final = "ML_UTILS_SWIGLU_BACKEND"
SWIGLU_BACKEND_OVERRIDE_ENV_VAR: Final = "ML_UTILS_SWIGLU_BACKEND_OVERRIDE"

_module_logger = logging.getLogger(__name__)


def _parse_swiglu_backend(raw_value: str) -> SwiGLUBackends:
    """Validate a raw string against the supported SwiGLU backends."""
    if raw_value not in get_args(SwiGLUBackends):
        raise ValueError(
            f"'{raw_value}' is not a valid SwiGLU backend; "
            f"expected one of {get_args(SwiGLUBackends)}"
        )
    return cast("SwiGLUBackends", raw_value)


class SwishInterface(Protocol):
    def __call__(
        self,
        tensor: jt.Float[th.Tensor, "... in_features"],
        inner_factor: float = 1.0,
        outer_factor: float = 1.0,
    ) -> jt.Float[th.Tensor, "... in_features // 2"]: ...


def select_swiglu_function(
    backend: SwiGLUBackends | None,
    default: SwiGLUBackends = "math",
    logger: logging.Logger | None = None,
) -> SwishInterface:
    """Returns the SwiGLU implementation for a backend.

    If `backend` is None, it resolves via the `ML_UTILS_SWIGLU_BACKEND`
    environment variable, falling back to `default` if that is also unset.
    `ML_UTILS_SWIGLU_BACKEND_OVERRIDE` takes precedence over everything else,
    including an explicit `backend`, when set. If `logger` is given and an
    environment variable determines the result, that is logged at INFO level
    once per distinct value - repeated calls with the same outcome do not log
    again.

    Args:
        backend: SwiGLU backend to use, or None to resolve one from the
            environment.
        default: Backend used when `backend` is None and
            `ML_UTILS_SWIGLU_BACKEND` is unset.
        logger: Logger to report environment-variable-driven resolutions to.
            No logging happens if omitted.

    Returns:
        The SwiGLU implementation matching the resolved backend.

    Raises:
        ValueError: An environment variable names an unsupported backend.
    """
    resolved_backend = _resolve_backend(
        backend,
        _parse_swiglu_backend,
        SWIGLU_BACKEND_ENV_VAR,
        SWIGLU_BACKEND_OVERRIDE_ENV_VAR,
        default,
        logger=logger,
    )
    if resolved_backend == "math":
        return math_swiglu
    if resolved_backend == "triton":
        return triton_swiglu
    raise ValueError(f"Unknown SwiGLU mode: {resolved_backend}")


def swish_gated_linear_unit(
    tensor: jt.Float[th.Tensor, "... in_features"],
    inner_factor: float = 1.0,
    outer_factor: float = 1.0,
    *,
    backend: SwiGLUBackends | None = None,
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
        backend: SwiGLU backend. If None, resolves via the
            `ML_UTILS_SWIGLU_BACKEND` environment variable, falling back to
            "math" if that is also unset. `ML_UTILS_SWIGLU_BACKEND_OVERRIDE`
            always wins over this argument when set.

    Returns:
        Output tensor of shape (..., in_features // 2)
    """
    return select_swiglu_function(backend, default="math", logger=_module_logger)(
        tensor, inner_factor, outer_factor
    )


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
            If None, resolves via the `ML_UTILS_SWIGLU_BACKEND` environment
            variable, falling back to "triton" if that is also unset.
            `ML_UTILS_SWIGLU_BACKEND_OVERRIDE` always wins over this argument
            when set.
    """

    def __init__(
        self,
        mode: Literal["swish", "mp", "gelu", "silu"] = "swish",
        *,
        backend: SwiGLUBackends | None = None,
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
                If None, resolves via the `ML_UTILS_SWIGLU_BACKEND` environment
                variable, falling back to "math" if that is also unset.
                `ML_UTILS_SWIGLU_BACKEND_OVERRIDE` always wins over this
                argument when set.
        """
        super().__init__()

        self._logger = logging.getLogger(self.__class__.__name__)
        self._has_warned_cpu = False
        self._swiglu_function = select_swiglu_function(backend, logger=self._logger)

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
        return "triton" if self._swiglu_function is triton_swiglu else "math"

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends | None) -> None:
        self._swiglu_function = select_swiglu_function(backend, logger=self._logger)

    def forward(
        self, tensor: jt.Float[th.Tensor, "... in_features"]
    ) -> jt.Float[th.Tensor, "... (in_features//2)"]:  # noqa: F821
        active_function = self._swiglu_function
        if tensor.device == th.device("cpu") and active_function is triton_swiglu:
            if not self._has_warned_cpu:
                self._logger.warning(
                    "Impossible to use tensors on cpu, while using swiglu-triton backend, switching to math-backend."
                )
                self._has_warned_cpu = True
            active_function = math_swiglu

        return active_function(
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
        backend: SwiGLU backend to use. If None, resolves via the
            `ML_UTILS_SWIGLU_BACKEND` environment variable, falling back to
            "triton" if that is also unset. `ML_UTILS_SWIGLU_BACKEND_OVERRIDE`
            always wins over this field when set. See `select_swiglu_function`.
    """

    upscale_factor: float = 2.0
    mode: Literal["swish", "mp", "gelu", "silu"] = "swish"
    backend: SwiGLUBackends | None = None


class SwiGLUMLP(BaseComponent):
    """MLP with SwiGLU activation.

    Build from a `PackedSwiGLUMLP` instance via `from_packed_module`, or
    convert an instance of this class via `to_packed_module`.
    """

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
        self._mode: Literal["swish", "mp", "gelu", "silu"] = config.mode

    # Narrower than BaseComponent's signature: only PackedSwiGLUMLP is valid here.
    @classmethod
    def from_packed_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, packed_module: "PackedSwiGLUMLP"
    ) -> "SwiGLUMLP":
        """Construct a SwiGLUMLP from a PackedSwiGLUMLP, copying weights.

        Args:
            packed_module: Source `PackedSwiGLUMLP` instance.

        Returns:
            A new `SwiGLUMLP` with weights copied from `packed_module`.

        Raises:
            TypeError: If `packed_module` is not a `PackedSwiGLUMLP`.
        """
        if not isinstance(packed_module, PackedSwiGLUMLP):
            raise TypeError(
                f"Expected a PackedSwiGLUMLP, got {type(packed_module).__name__}."
            )
        wrapped = packed_module.wrapped_component
        if not isinstance(wrapped, SwiGLUMLP):
            raise TypeError(
                f"PackedSwiGLUMLP wraps a {type(wrapped).__name__}, expected a "
                "SwiGLUMLP."
            )
        config = SwiGLUMLPConfig(
            upscale_factor=wrapped._hidden_dimension / wrapped.in_features,
            mode=wrapped._mode,
            backend=wrapped.swiglu_backend,
        )
        dense_module = cls(wrapped.in_features, config).to(wrapped._in_proj.weight)
        dense_module.load_state_dict(wrapped.state_dict())
        return dense_module

    def to_packed_module(self) -> "PackedSwiGLUMLP":
        """Construct a PackedSwiGLUMLP equivalent to this instance.

        Returns:
            A new `PackedSwiGLUMLP` with weights copied from this instance.
        """
        return PackedSwiGLUMLP.from_dense_module(self)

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
    def swiglu_backend(self, backend: SwiGLUBackends | None) -> None:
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

    Build from a `SwiGLUMLP` instance via `from_dense_module`, or convert an
    instance of this class via `to_dense_module`.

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

    # Narrower than BaseComponent's signature: only SwiGLUMLP is valid here.
    @classmethod
    def from_dense_module(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, dense_module: "SwiGLUMLP"
    ) -> "PackedSwiGLUMLP":
        """Construct a PackedSwiGLUMLP from a SwiGLUMLP, copying weights.

        Args:
            dense_module: Source `SwiGLUMLP` instance.

        Returns:
            A new `PackedSwiGLUMLP` with weights copied from `dense_module`.

        Raises:
            TypeError: If `dense_module` is not a `SwiGLUMLP`.
        """
        if not isinstance(dense_module, SwiGLUMLP):
            raise TypeError(f"Expected a SwiGLUMLP, got {type(dense_module).__name__}.")
        config = SwiGLUMLPConfig(
            upscale_factor=dense_module._hidden_dimension / dense_module.in_features,
            mode=dense_module._mode,
            backend=dense_module.swiglu_backend,
        )
        packed_module = cls(dense_module.in_features, config).to(
            dense_module._in_proj.weight
        )
        packed_module.wrapped_component.load_state_dict(dense_module.state_dict())
        return packed_module

    def to_dense_module(self) -> "SwiGLUMLP":
        """Construct a SwiGLUMLP equivalent to this instance.

        Returns:
            A new `SwiGLUMLP` with weights copied from this instance.
        """
        return SwiGLUMLP.from_packed_module(self)

    @property
    def swiglu_backend(self) -> SwiGLUBackends:
        assert isinstance(self.wrapped_component, SwiGLUMLP)
        return self.wrapped_component.swiglu_backend

    @swiglu_backend.setter
    def swiglu_backend(self, backend: SwiGLUBackends | None) -> None:
        assert isinstance(self.wrapped_component, SwiGLUMLP)
        self.wrapped_component.swiglu_backend = backend
