import unittest

import torch as th

from ml_utils.torch_utils.koleo import koleo_loss


class TestKoLeoLoss(unittest.TestCase):
    def test_finite_for_random_batch(self):
        embeddings = th.randn(16, 8)
        loss = koleo_loss(embeddings)
        assert th.isfinite(loss)

    def test_duplicate_rows_give_high_loss(self):
        collapsed = th.ones(16, 8).repeat(1, 1) + th.randn(16, 8) * 1e-6
        spread = th.randn(16, 8) * 10.0

        collapsed_loss = koleo_loss(collapsed)
        spread_loss = koleo_loss(spread)

        assert collapsed_loss > spread_loss

    def test_eps_prevents_inf_for_exact_duplicates(self):
        embeddings = th.ones(4, 4)
        loss = koleo_loss(embeddings)
        assert th.isfinite(loss)

    def test_scale_invariant_after_normalization(self):
        embeddings = th.randn(16, 8)
        loss_unit = koleo_loss(embeddings)
        loss_scaled = koleo_loss(embeddings * 1000.0)
        th.testing.assert_close(loss_unit, loss_scaled, atol=1e-4, rtol=1e-4)

    def test_gradient_flows_without_autograd_error(self) -> None:
        embeddings = th.randn(8, 8, requires_grad=True)

        loss = koleo_loss(embeddings)
        loss.backward()

        assert embeddings.grad is not None
        assert th.isfinite(embeddings.grad).all()
