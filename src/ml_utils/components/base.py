import logging
from abc import ABC, abstractmethod
from typing import Self

from torch.nn import Module
from typing_extensions import override

from ml_utils.torch_utils.types import CulensTensor, PackedTensor

logger = logging.getLogger(__name__)


class BaseComponent(Module, ABC):
    """Base class for all components.

    Subclasses with a packed sibling may implement `from_packed_module`
    (build a `cls` instance from a specific packed instance) and, if that
    sibling is unambiguous, `to_packed_module` (return this instance's packed
    equivalent). Both are optional and raise `NotImplementedError` unless
    overridden.

    Subclasses with some other structurally-compatible sibling that isn't a
    dense/packed counterpart (e.g. two packed classes differing only in how
    one argument is shaped) may implement `from_equivalent_module` instead -
    the same opt-in, `NotImplementedError`-by-default pattern, for any such
    pairing.
    """

    @classmethod
    def from_packed_module(cls, packed_module: "PackedBaseComponent") -> Self:
        """Construct an instance from a packed module, copying its weights.

        Args:
            packed_module: Source packed module to copy weights from.

        Returns:
            A new instance of this class with weights copied from
            `packed_module`.

        Raises:
            NotImplementedError: If this class does not support construction
                from a packed module.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support construction from a packed module."
        )

    @classmethod
    def from_equivalent_module(cls, other: "BaseComponent") -> Self:
        """Construct an instance from another compatible module, copying weights.

        Default implementation delegates to `from_packed_module` - override
        for pairings that doesn't cover (e.g. two packed classes differing
        only in how one argument is shaped), typically by handling the extra
        case(s) and falling back to `super().from_equivalent_module(other)`
        for the rest.

        Args:
            other: Source module of a class this class knows how to convert
                from.

        Returns:
            A new instance of this class with weights copied from `other`.
        """
        # other is only guaranteed PackedBaseComponent-shaped once inside
        # from_packed_module's own isinstance check.
        return cls.from_packed_module(other)  # pyright: ignore[reportArgumentType]

    def to_packed_module(self) -> "PackedBaseComponent":
        """Construct this instance's packed equivalent, copying its weights.

        Returns:
            A new packed instance with weights copied from this instance.

        Raises:
            NotImplementedError: If this class has no unambiguous packed
                equivalent.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support conversion to a packed module."
        )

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

    Subclasses with a dense sibling may implement `from_dense_module` (build a
    `cls` instance from a specific dense instance) and, if that sibling is
    unambiguous, `to_dense_module` (return this instance's dense equivalent).
    Both are optional and raise `NotImplementedError` unless overridden.
    """

    @classmethod
    def from_dense_module(cls, dense_module: "BaseComponent") -> Self:
        """Construct an instance from a dense module, copying its weights.

        Args:
            dense_module: Source dense module to copy weights from.

        Returns:
            A new instance of this class with weights copied from
            `dense_module`.

        Raises:
            NotImplementedError: If this class does not support construction
                from a dense module.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support construction from a dense module."
        )

    @classmethod
    @override
    def from_equivalent_module(cls, other: "BaseComponent") -> Self:
        """Construct an instance from another compatible module, copying weights.

        Default implementation delegates to `from_dense_module` - override
        for pairings that doesn't cover, typically by handling the extra
        case(s) and falling back to `super().from_equivalent_module(other)`
        for the rest.

        Args:
            other: Source module of a class this class knows how to convert
                from.

        Returns:
            A new instance of this class with weights copied from `other`.
        """
        return cls.from_dense_module(other)

    def to_dense_module(self) -> "BaseComponent":
        """Construct this instance's dense equivalent, copying its weights.

        Returns:
            A new dense instance with weights copied from this instance.

        Raises:
            NotImplementedError: If this class has no unambiguous dense
                equivalent.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support conversion to a dense module."
        )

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
