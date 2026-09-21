"""Shared interface for distribution regularizers."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from typing_extensions import override

from ml_utils.components.base import BaseComponent

if TYPE_CHECKING:
    import jaxtyping as jt
    from torch import Tensor


class DistributionRegularizer(BaseComponent):
    """Penalizes a batch of embeddings for deviating from a target latent
    distribution.

    Args:
        in_features: Embedding dimensionality.
    """

    def __init__(self, in_features: int) -> None:
        """Initialize DistributionRegularizer.

        Args:
            in_features: Embedding dimensionality.
        """
        super().__init__()
        self._in_features = in_features

    @property
    @override
    def in_features(self) -> int:
        """Embedding dimensionality this regularizer expects."""
        return self._in_features

    @property
    @override
    def out_features(self) -> int:
        """A regularization statistic is a scalar."""
        return 1

    @abstractmethod
    def forward(
        self, proj: jt.Float[Tensor, "*leading batch_size in_features"]
    ) -> Tensor:
        """Compute the regularization statistic for a batch of embeddings.

        Args:
            proj: Shape `(*leading, batch_size, in_features)`.

        Returns:
            Scalar loss, averaged over any leading dims.
        """
