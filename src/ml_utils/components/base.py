import logging
from abc import ABC, abstractmethod

from torch.nn import Module

from ml_utils.torch_utils.types import CulensTensor, PackedTensor

logger = logging.getLogger(__name__)


class BaseComponent(Module, ABC):
    @property
    @abstractmethod
    def out_features(self) -> int:
        """Number of output features of the component."""

    @property
    @abstractmethod
    def in_features(self) -> int | None:
        """Number of input features of the component. If None, component is agnostic."""

    # Subclasses can optionally implement this method, to define custom parameter reset
    # behavior.
    # We include this method here, to specify what function modules should look for.
    # If this method is called on a subclass that does not implement it, a warning
    # will be logged.
    def reset_parameters(self) -> None:
        """Reset the parameters of the component to their initial state."""
        logger.warning(
            f"{self.__class__.__name__} does not implement reset_parameters(). "
            f"Parameters have not been reset."
        )


class PackedBaseComponent(BaseComponent, ABC):
    """Base class for components operating on packed (variable-length) sequences.

    Standardizes `cu_seqlens` as the second positional parameter of `forward`,
    immediately after the packed tensor itself, so generic code (e.g. `Residual`)
    can call any `PackedBaseComponent` uniformly via `component(x, cu_seqlens, ...)`
    without needing per-component knowledge of its full signature.
    """

    @abstractmethod
    def forward(
        self,
        x: PackedTensor,
        cu_seqlens: CulensTensor,
        *args,
        **kwargs,
    ) -> PackedTensor:
        """Applies the component to a packed sequence.

        Args:
            x: Packed input tensor of shape (total_tokens, in_features).
            cu_seqlens: Cumulative sequence lengths tensor. Shape (batch_size + 1,).
            *args: Additional positional arguments specific to the component.
            **kwargs: Additional keyword arguments specific to the component.

        Returns:
            Packed output tensor of shape (total_tokens, out_features).
        """
