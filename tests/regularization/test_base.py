from ml_utils.regularization import DistributionRegularizer


def test_distribution_regularizer_is_abstract() -> None:
    assert DistributionRegularizer.__abstractmethods__
