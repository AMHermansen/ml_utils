from dataclasses import dataclass

import jaxtyping as jt
import torch as th
from torch import distributions as thd
from typing_extensions import override

from ml_utils.utils import exists

from .base import BaseComponent
from .mlp import MLP, MLPConfig


@dataclass
class MixtureDensityConfig:
    """Configuration for the MixtureOfGaussians head.

    Attributes:
        num_components: Number of Gaussian mixture components.
        mlp_config: Configuration for the MLP mapping inputs to mixture parameters.
            If None, a default MLP configuration is used.
        min_log_scale: Lower clamp on predicted log standard deviations (stability).
        max_log_scale: Upper clamp on predicted log standard deviations (stability).
    """

    num_components: int = 8
    mlp_config: MLPConfig | None = None
    min_log_scale: float = -7.0
    max_log_scale: float = 5.0


class MixtureOfGaussians(BaseComponent):
    """Mixture density head modelling a diagonal-covariance Gaussian mixture.

    Maps an input feature vector to the parameters of a `K`-component mixture of
    `event_dim`-dimensional Gaussians with diagonal covariance, and exposes the
    negative log-likelihood and sampling of the resulting distribution. Built on top of
    an `MLP` whose output is split into per-component means, log standard deviations,
    and mixture logits.

    Args:
        in_features: Dimension of the input feature vector.
        event_dim: Dimension of the modelled (target) variable.
        config: Configuration for the head. If None, defaults are used.
    """

    def __init__(
        self,
        in_features: int,
        event_dim: int,
        config: MixtureDensityConfig | None = None,
    ):
        """Initialize the MixtureOfGaussians head.

        Args:
            in_features: Dimension of the input feature vector.
            event_dim: Dimension of the modelled (target) variable.
            config: Configuration for the head. If None, defaults are used.
        """
        super().__init__()
        self._config = config if exists(config) else MixtureDensityConfig()
        self._in_features = in_features
        self._event_dim = event_dim
        self._num_components = self._config.num_components
        # Per component: event_dim means + event_dim log-scales + 1 mixture logit.
        self._params_per_component = 2 * event_dim + 1
        self._net = MLP(
            in_features=in_features,
            out_features=self._num_components * self._params_per_component,
            config=self._config.mlp_config,
        )

    # Public methods
    def forward(
        self, x: jt.Float[th.Tensor, "... in_features"]
    ) -> thd.MixtureSameFamily:
        """Build the predicted mixture distribution for each input.

        Args:
            x: Input features of shape (..., in_features).

        Returns:
            A batched `MixtureSameFamily` distribution whose batch shape matches the
            leading dimensions of `x` and whose event shape is (event_dim,).
        """
        means, scales, logits = self._compute_parameters(x)
        components = thd.Independent(thd.Normal(means, scales), 1)
        mixture = thd.Categorical(logits=logits)
        return thd.MixtureSameFamily(mixture, components)

    def nll(
        self,
        x: jt.Float[th.Tensor, "... in_features"],
        target: jt.Float[th.Tensor, "... event_dim"],
    ) -> jt.Float[th.Tensor, "..."]:
        """Compute the negative log-likelihood of `target` under the predicted mixture.

        Args:
            x: Input features of shape (..., in_features).
            target: Target values of shape (..., event_dim).

        Returns:
            Negative log-likelihood of shape (...,) (one value per input).
        """
        return -self.forward(x).log_prob(target)

    def sample(
        self, x: jt.Float[th.Tensor, "... in_features"]
    ) -> jt.Float[th.Tensor, "... event_dim"]:
        """Draw a sample from the predicted mixture for each input.

        Args:
            x: Input features of shape (..., in_features).

        Returns:
            Samples of shape (..., event_dim).
        """
        return self.forward(x).sample()

    # Properties
    @property
    @override
    def in_features(self) -> int:
        return self._in_features

    @property
    @override
    def out_features(self) -> int:
        """The dimension of the modelled variable (event dimension)."""
        return self._event_dim

    @property
    def num_components(self) -> int:
        """The number of Gaussian mixture components."""
        return self._num_components

    # Private methods
    def _compute_parameters(
        self, x: jt.Float[th.Tensor, "... in_features"]
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """Split the network output into means, scales, and mixture logits."""
        raw = self._net(x)
        raw = raw.reshape(
            *x.shape[:-1], self._num_components, self._params_per_component
        )
        means = raw[..., : self._event_dim]
        log_scales = raw[..., self._event_dim : 2 * self._event_dim].clamp(
            min=self._config.min_log_scale, max=self._config.max_log_scale
        )
        logits = raw[..., -1]
        return means, log_scales.exp(), logits
