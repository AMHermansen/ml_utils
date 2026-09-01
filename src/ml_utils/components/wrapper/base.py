from abc import ABC, abstractmethod

import jaxtyping as jt
import torch as th
from typing_extensions import override

from ml_utils.components.base import BaseComponent, PackedBaseComponent
from ml_utils.torch_utils.types import CulensTensor, PackedTensor


def check_feature_preserving(component: BaseComponent):
    """Check if a component is feature-preserving.

    Args:
        component: A component to check.

    Raises:
        ValueError: If the component is not shape-preserving.
    """
    if component.in_features != component.out_features:
        raise ValueError(
            f"Component {component} is not feature-preserving: in_dim={component.in_features}, out_dim={component.out_features}"
        )


class Wrapper(BaseComponent, ABC):
    """Base class for components that wrap another feature-preserving component.

    Args:
        wrapped_component (BaseComponent): A component with matching input and output
            dimensions.
    """

    def __init__(
        self,
        wrapped_component: BaseComponent,
    ) -> None:
        """Constructor.

        Args:
            wrapped_component: A component with matching input and output dimensions.
        """
        super().__init__()
        check_feature_preserving(wrapped_component)
        self.wrapped_component = wrapped_component

    @property
    @override
    def in_features(self) -> int:
        """Input dimension of this module."""
        assert isinstance(self.wrapped_component.in_features, int), (
            "Expected in_features to be an int"
        )
        return self.wrapped_component.in_features

    @property
    @override
    def out_features(self) -> int:
        """Input dimension of this module."""
        return self.wrapped_component.out_features

    @abstractmethod
    def forward(
        self,
        x: jt.Float[th.Tensor, "*batches dim"],
        *args,
        **kwargs,
    ) -> jt.Float[th.Tensor, "*batches dim"]:
        """Applies a wrapping effect around the wrapped component.

        Args:
            x: input tensor of shape `(*batches, dim)`
            *args: additional positional arguments to pass to the wrapped component
            **kwargs: additional keyword arguments to pass to the wrapped component

        Returns:
            Output tensor of shape `(*batches, dim)`
        """


class PackedAdapter(Wrapper, PackedBaseComponent, ABC):
    """Adapts a cu_seqlens-agnostic component into the PackedBaseComponent contract.

    Lets a component with no sequence-boundary dependency (e.g. a plain per-token
    MLP) be wrapped by a packed-format `Residual` alongside genuinely packed
    components (attention), by ignoring `cu_seqlens` and forwarding everything else
    unchanged.
    """

    @override
    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        *args,
        **kwargs,
    ) -> PackedTensor:
        return self.wrapped_component(x, *args, **kwargs)
