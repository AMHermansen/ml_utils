import math

import torch as th

from ml_utils.components.mixture_density import (
    MixtureDensityConfig,
    MixtureOfGaussians,
)


def _make_head(num_components=5, in_features=8, event_dim=3):
    th.manual_seed(0)
    return MixtureOfGaussians(
        in_features=in_features,
        event_dim=event_dim,
        config=MixtureDensityConfig(num_components=num_components),
    )


def test_nll_matches_manual_logsumexp():
    head = _make_head()
    x = th.randn(7, 8)
    target = th.randn(7, 3)

    means, scales, logits = head._compute_parameters(x)
    log_weights = th.log_softmax(logits, dim=-1)  # (7, K)
    log_normal = (
        -0.5 * ((target.unsqueeze(1) - means) / scales) ** 2
        - scales.log()
        - 0.5 * math.log(2 * math.pi)
    )  # (7, K, D)
    component_log_prob = log_normal.sum(dim=-1)  # (7, K)
    reference_log_prob = th.logsumexp(log_weights + component_log_prob, dim=-1)  # (7,)

    nll = head.nll(x, target)
    assert nll.shape == (7,)
    assert th.allclose(nll, -reference_log_prob, atol=1e-5)


def test_distribution_is_normalized_for_one_component():
    # With a single component the mixture reduces to a Gaussian whose density
    # integrates to one; check the NLL equals the plain Gaussian NLL.
    head = _make_head(num_components=1, event_dim=2)
    x = th.randn(4, 8)
    target = th.randn(4, 2)
    means, scales, _ = head._compute_parameters(x)
    gaussian = th.distributions.Independent(
        th.distributions.Normal(means.squeeze(1), scales.squeeze(1)), 1
    )
    assert th.allclose(head.nll(x, target), -gaussian.log_prob(target), atol=1e-6)


def test_sample_and_packed_shapes():
    head = _make_head(event_dim=3)
    packed = th.randn(11, 8)  # packed-sequence style input
    assert head.nll(packed, th.randn(11, 3)).shape == (11,)
    assert head.sample(packed).shape == (11, 3)
    assert head.out_features == 3
    assert head.in_features == 8
    assert head.num_components == 5
