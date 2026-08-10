from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import jaxtyping as jt
import torch as th
from torch import nn
from typing_extensions import override

from ml_utils.components.base import BaseComponent, PackedBaseComponent
from ml_utils.torch_utils.misc import ParameterNoWeightDecay, append_dimensions
from ml_utils.torch_utils.types import CulensTensor, PackedTensor
from ml_utils.utils import exists

from .base import Wrapper
from .drop import maybe_apply_dropout, maybe_apply_stochastic_depth

StateT = TypeVar("StateT", bound=th.Tensor)


@dataclass(frozen=True)
class ResidualConfig:
    """Configuration for residual wrappers.

    Args:
        norm_name: Name of the normalisation layer to use.
            One of "layer", "rms", or None. If None, no normalisation is applied.
        norm_eps: Epsilon value for the normalisation layer.
        use_layer_scale: Whether to use layer scaling.
        layer_scale_init_epsilon: Initial value for layer scaling.
        layer_scale_init_method: Method for initializing layer scaling.
        drop_path_rate: Probability of an element to be zeroed by stochastic depth.
        dropout_rate: Dropout probability applied to the wrapped component's output.
    """

    norm_name: Literal["layer", "rms"] | None = "rms"
    norm_eps: float = 1e-5
    use_layer_scale: bool = True
    layer_scale_init_epsilon: float = 1e-5
    layer_scale_init_method: Literal["constant", "uniform"] = "uniform"
    drop_path_rate: float = 0.0
    dropout_rate: float = 0.0


def setup_layer_scale(config: ResidualConfig | None, dim: int) -> nn.Parameter | None:
    """Normal setup for layer scaling.

    Args:
        config: Configuration for layer scaling. If None, no layer scaling is applied.
        dim: Dimensionality of the value to be scaled.

    Returns:
        A learnable parameter for layer scaling, or None if no layer scaling is applied.
    """
    if config is None or not config.use_layer_scale:
        return None
    if config.layer_scale_init_method == "constant":
        return ParameterNoWeightDecay(config.layer_scale_init_epsilon * th.ones(dim))
    if config.layer_scale_init_method == "uniform":
        return ParameterNoWeightDecay(
            th.empty(dim).uniform_(0, 2 * config.layer_scale_init_epsilon)
        )
    raise ValueError(f"Unknown init_method: {config.layer_scale_init_method}")


def setup_norm(config: ResidualConfig, in_features: int) -> nn.Module:
    """Normal setup for the pre-residual normalisation layer.

    Args:
        config: Configuration for the residual wrapper.
        in_features: Dimensionality of the value to be normalised.

    Returns:
        A normalisation module, or `nn.Identity` if `config.norm_name` is `None`.
    """
    if config.norm_name == "layer":
        return nn.LayerNorm(in_features, elementwise_affine=False, eps=config.norm_eps)
    if config.norm_name == "rms":
        return nn.RMSNorm(in_features, elementwise_affine=False, eps=config.norm_eps)
    if not exists(config.norm_name):
        return nn.Identity()
    raise ValueError(f"Unknown norm_name: {config.norm_name}")


class ResidualMixer(Wrapper, ABC, Generic[StateT]):
    """Base class for a residual-connection mechanism wrapping a sublayer.

    Subclasses own everything about how the wrapped component's output is combined
    back into the residual state `x` (normalisation, layer-scale, dropout,
    drop-path, and the combination itself). This is the extension point for
    alternative residual mechanisms beyond plain addition - e.g. Hyper-Connections /
    Manifold-Constrained Hyper-Connections (mHC), which operate on a wider
    multi-stream state instead of a single tensor. `ResidualMixer` is generic over
    that state type (`StateT`) so such a mixer could implement this same base
    without touching it; today `Residual`/`PackedResidual`/`ResidualWithContext`/
    `PackedResidualWithContext` are the only concrete subclasses and all use
    `StateT = th.Tensor` - the packed-vs-unpacked shape distinction is already
    fully carried by which concrete class is used and each `forward()`'s own
    jaxtyping-annotated parameter, not by this generic parameter, so it stays at
    its natural bound rather than being narrowed to a specific packed/unpacked
    shape alias.

    `ResidualMixer` itself is deliberately *not* a `PackedBaseComponent` - it wraps
    both genuinely packed and genuinely unpacked components, and a base class
    cannot honestly promise a required, second-positional `cu_seqlens` while also
    serving unpacked wrapping. `PackedResidual`/`PackedResidualWithContext` are the
    ones that add that promise, since they only ever wrap `PackedBaseComponent`s.
    """

    dropout_rate: float
    drop_path_rate: float

    @property
    @abstractmethod
    def has_layer_scale(self) -> bool:
        """Whether layer scaling is applied.

        How layer-scale is actually applied differs between concrete subclasses
        (a plain learnable per-feature parameter for `Residual`/`PackedResidual`,
        folded into the context-derived gate for the `*WithContext` family), so
        each `forward()` applies its own layer-scale before calling `_combine` -
        `_combine` itself only handles the part that's genuinely identical across
        all four classes: dropout, drop-path, and the residual add.
        """

    @abstractmethod
    @override
    def forward(self, x: StateT, *args, **kwargs) -> StateT:
        """Applies a residual-connection mechanism around the wrapped component.

        Args:
            x: Residual state.
            *args: Additional positional arguments forwarded to the wrapped
                component.
            **kwargs: Additional keyword arguments forwarded to the wrapped
                component.

        Returns:
            Updated residual state.
        """

    def _combine(
        self,
        x: th.Tensor,
        out: th.Tensor,
        cu_seqlens: CulensTensor | None,
        input_format: Literal["packed", "unpacked"],
    ) -> th.Tensor:
        """Applies dropout and stochastic depth, then the residual add.

        Purely elementwise tensor logic - used by all four current concrete
        residual mixers (packed and unpacked alike), since none of them have
        adopted a wider, non-elementwise state yet. A future wider-state mixer
        (e.g. Hyper-Connections) would not call this helper.
        """
        out = maybe_apply_dropout(out, self.dropout_rate, self.training)
        out = maybe_apply_stochastic_depth(
            out, cu_seqlens, self.drop_path_rate, self.training, input_format
        )
        return x + out


class Residual(ResidualMixer[th.Tensor]):
    """Wraps an unpacked module with a normalisation layer and residual connection.

    Args:
        component (BaseComponent): Wrapped component. Must not be a
            `PackedBaseComponent` - use `PackedResidual` for those.
        config (ResidualConfig | None): Configuration for residual wrapper.
    """

    def __init__(
        self,
        component: BaseComponent,
        config: ResidualConfig | None = None,
    ) -> None:
        """Initialises the Residual module.

        Args:
            component: Wrapped component. Must not be a `PackedBaseComponent`.
            config: Configuration for residual wrapper.

        Raises:
            TypeError: If `component` is a `PackedBaseComponent`.
        """
        if isinstance(component, PackedBaseComponent):
            raise TypeError(
                f"{component} is a PackedBaseComponent - use PackedResidual, not "
                "Residual."
            )
        super().__init__(component)
        config = config if exists(config) else ResidualConfig()
        self._config = config
        self.drop_path_rate = config.drop_path_rate
        self.dropout_rate = config.dropout_rate
        self.norm = setup_norm(config, self.in_features)
        self.layer_scale = setup_layer_scale(config, self.out_features)

    def __repr__(self) -> str:
        return f"Residual-{self.wrapped_component}"

    @property
    def has_layer_scale(self) -> bool:
        """Whether layer scaling is applied."""
        return self.layer_scale is not None

    @override
    def forward(
        self,
        x: jt.Float[th.Tensor, "*batches dim"],
        *args,
        **kwargs,
    ) -> jt.Float[th.Tensor, "*batches dim"]:
        out = self.wrapped_component(self.norm(x), *args, **kwargs)
        if self.layer_scale is not None:
            out = self.layer_scale * out
        return self._combine(x, out, cu_seqlens=None, input_format="unpacked")


class PackedResidual(ResidualMixer[PackedTensor], PackedBaseComponent):
    """Wraps a packed module with a normalisation layer and residual connection.

    Args:
        component (PackedBaseComponent): Wrapped component.
        config (ResidualConfig | None): Configuration for residual wrapper.
    """

    def __init__(
        self,
        component: PackedBaseComponent,
        config: ResidualConfig | None = None,
    ) -> None:
        """Initialises the PackedResidual module.

        Args:
            component: Wrapped component. Must be a `PackedBaseComponent`.
            config: Configuration for residual wrapper.

        Raises:
            TypeError: If `component` is not a `PackedBaseComponent`.
        """
        if not isinstance(component, PackedBaseComponent):
            raise TypeError(
                f"{component} is not a PackedBaseComponent - use Residual instead."
            )
        super().__init__(component)
        config = config if exists(config) else ResidualConfig()
        self._config = config
        self.drop_path_rate = config.drop_path_rate
        self.dropout_rate = config.dropout_rate
        self.norm = setup_norm(config, self.in_features)
        self.layer_scale = setup_layer_scale(config, self.out_features)

    def __repr__(self) -> str:
        return f"PackedResidual-{self.wrapped_component}"

    @property
    def has_layer_scale(self) -> bool:
        """Whether layer scaling is applied."""
        return self.layer_scale is not None

    @override
    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        *args,
        **kwargs,
    ) -> PackedTensor:
        out = self.wrapped_component(self.norm(x), cu_seqlens, *args, **kwargs)
        if self.layer_scale is not None:
            out = self.layer_scale * out
        return self._combine(x, out, cu_seqlens, input_format="packed")


class _ContextConditionedResidualMixer(ResidualMixer[th.Tensor], ABC):
    """Shared base for residual wrappers using adaptive normalisation and gating.

    If context is provided, it is used for adaptive normalisation and gating.
    Gating is always initialised as zero, so the wrapped component is initially
    bypassed.
    """

    def __init__(
        self,
        wrapped_component: BaseComponent,
        context_dim: int,
        config: ResidualConfig | None = None,
    ) -> None:
        """Initialises the context-conditioned residual mixer.

        Args:
            wrapped_component: Wrapped component.
            context_dim: Dimension of the context vector.
            config: Configuration for residual wrapper.
        """
        super().__init__(wrapped_component=wrapped_component)
        if context_dim <= 0:
            raise ValueError(f"context_dim must be positive: {context_dim}")
        config = config if exists(config) else ResidualConfig()
        self.drop_path_rate = config.drop_path_rate
        self.dropout_rate = config.dropout_rate
        self._context_dim = context_dim
        self._config = config
        self._setup_layer_scale(config)

        self.norm = nn.LayerNorm(self.in_features, elementwise_affine=False)
        self.scale = nn.Linear(context_dim, self.out_features)
        self.shift = nn.Linear(context_dim, self.out_features)
        self.reset_parameters()

    def _setup_layer_scale(self, config: ResidualConfig) -> None:
        self.layer_scale_gate = (
            nn.Linear(self._context_dim, self.out_features)
            if config.use_layer_scale
            else nn.Identity()
        )

    @property
    def has_layer_scale(self) -> bool:
        """Whether layer scaling is applied."""
        return self._config.use_layer_scale

    @property
    def context_dim(self) -> int:
        """Dimension of the context vector."""
        return self._context_dim

    def reset_parameters(self) -> None:
        self.scale.weight.data.zero_()
        self.scale.bias.data.zero_()
        self.shift.weight.data.zero_()
        self.shift.bias.data.zero_()
        if self.has_layer_scale:
            assert isinstance(self.layer_scale_gate, nn.Linear)
            if self._config.layer_scale_init_method == "constant":
                self.layer_scale_gate.weight.data.fill_(
                    self._config.layer_scale_init_epsilon
                )
                self.layer_scale_gate.bias.data.fill_(
                    self._config.layer_scale_init_epsilon
                )
            elif self._config.layer_scale_init_method == "uniform":
                self.layer_scale_gate.weight.data.uniform_(
                    0, 2 * self._config.layer_scale_init_epsilon
                )
                self.layer_scale_gate.bias.data.uniform_(
                    0, 2 * self._config.layer_scale_init_epsilon
                )
            else:
                raise ValueError(
                    f"Unknown init_method: {self._config.layer_scale_init_method}"
                )
        if hasattr(self.wrapped_component, "reset_parameters"):
            # pyright thinks all attributes are Tensors...
            self.wrapped_component.reset_parameters()  # type: ignore

    def __repr__(self) -> str:
        return f"Context-{self.__class__.__name__}-{self.wrapped_component}"

    def _apply_context_norm(
        self,
        x: jt.Float[th.Tensor, "*batches dim"],
        context: th.Tensor | None,
    ) -> tuple[
        jt.Float[th.Tensor, "*batches dim"],
        jt.Float[th.Tensor, "*batches dim"] | float,
    ]:
        """Computes the adaptively-normalised value and gate from context.

        Args:
            x: Residual state.
            context: Context tensor used for adaptive normalisation and gating.

        Returns:
            A tuple `(tmp, gate)`: the adaptively-normalised value to feed to the
            wrapped component, and the gate to multiply its output by. `gate` is
            `1.0` (a no-op) when `has_layer_scale` is False, since
            `layer_scale_gate` is then an `nn.Identity` with no notion of a
            learned per-context gate to apply.
        """
        assert context is not None, f"{self} initialised with ctxt_dim but none given!"
        context = nn.functional.silu(context)
        scale = append_dimensions(self.scale(context), x.dim(), dim=1)
        shift = append_dimensions(self.shift(context), x.dim(), dim=1)
        tmp = self.norm(x) * (scale + 1) + shift
        if not self.has_layer_scale:
            return tmp, 1.0
        assert isinstance(self.layer_scale_gate, nn.Linear)
        gate = append_dimensions(self.layer_scale_gate(context), x.dim(), dim=1)
        return tmp, gate


class ResidualWithContext(_ContextConditionedResidualMixer):
    """Wraps an unpacked module with adaptive normalisation, gating, and a residual
    connection.
    """

    def __init__(
        self,
        wrapped_component: BaseComponent,
        context_dim: int,
        config: ResidualConfig | None = None,
    ) -> None:
        """Initialises the ResidualWithContext module.

        Args:
            wrapped_component: Wrapped component. Must not be a `PackedBaseComponent`.
            context_dim: Dimension of the context vector.
            config: Configuration for residual wrapper.

        Raises:
            TypeError: If `wrapped_component` is a `PackedBaseComponent`.
        """
        if isinstance(wrapped_component, PackedBaseComponent):
            raise TypeError(
                f"{wrapped_component} is a PackedBaseComponent - use "
                "PackedResidualWithContext, not ResidualWithContext."
            )
        super().__init__(wrapped_component, context_dim, config)

    @override
    def forward(
        self,
        x: jt.Float[th.Tensor, "*batches dim"],
        *args,
        context: th.Tensor | None = None,
        **kwargs,
    ) -> jt.Float[th.Tensor, "*batches dim"]:
        tmp, gate = self._apply_context_norm(x, context)
        out = self.wrapped_component(tmp, *args, **kwargs) * gate
        return self._combine(x, out, cu_seqlens=None, input_format="unpacked")


class PackedResidualWithContext(_ContextConditionedResidualMixer, PackedBaseComponent):
    """Wraps a packed module with adaptive normalisation, gating, and a residual
    connection.
    """

    def __init__(
        self,
        wrapped_component: PackedBaseComponent,
        context_dim: int,
        config: ResidualConfig | None = None,
    ) -> None:
        """Initialises the PackedResidualWithContext module.

        Args:
            wrapped_component: Wrapped component. Must be a `PackedBaseComponent`.
            context_dim: Dimension of the context vector.
            config: Configuration for residual wrapper.

        Raises:
            TypeError: If `wrapped_component` is not a `PackedBaseComponent`.
        """
        if not isinstance(wrapped_component, PackedBaseComponent):
            raise TypeError(
                f"{wrapped_component} is not a PackedBaseComponent - use "
                "ResidualWithContext instead."
            )
        super().__init__(wrapped_component, context_dim, config)

    @override
    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        *args,
        context: th.Tensor | None = None,
        **kwargs,
    ) -> PackedTensor:
        tmp, gate = self._apply_context_norm(x, context)
        out = self.wrapped_component(tmp, cu_seqlens, *args, **kwargs) * gate
        return self._combine(x, out, cu_seqlens, input_format="packed")
