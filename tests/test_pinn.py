import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestPINN(unittest.TestCase):
    def test_forward_shape(self):
        from pinn_burgers.model import PINN
        model = PINN(hidden_layers=2, hidden_units=16)
        out = model(torch.zeros(5, 2))
        self.assertEqual(tuple(out.shape), (5, 1))

    def test_pde_residual_finite_and_differentiable(self):
        from pinn_burgers.model import PINN, pde_residual
        model = PINN(hidden_layers=2, hidden_units=16)
        xt = torch.rand(32, 2, requires_grad=True)
        res = pde_residual(model, xt)
        self.assertEqual(tuple(res.shape), (32, 1))
        self.assertTrue(torch.all(torch.isfinite(res)))
        loss = torch.mean(res ** 2)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.all(torch.isfinite(g)) for g in grads))

    def test_sampling_shapes_and_bc(self):
        from pinn_burgers.model import sample_points
        rng = np.random.default_rng(0)
        coll, ic, ic_y, bc, bc_y = sample_points(100, 10, 10, rng)
        self.assertEqual(coll.shape, (100, 2))
        self.assertEqual(ic.shape, (10, 2))
        self.assertEqual(ic_y.shape, (10, 1))
        self.assertTrue(np.all(np.abs(bc[:, 0]) == 1.0))
        np.testing.assert_allclose(bc_y, 0.0)
        np.testing.assert_allclose(ic[:, 1], 0.0)

    def test_hard_constraints_exact(self):
        from pinn_burgers.model import PINN
        model = PINN(hidden_layers=2, hidden_units=16)
        x = torch.linspace(-1, 1, 21)
        ic = model(torch.column_stack([x, torch.zeros_like(x)])).ravel()
        torch.testing.assert_close(ic, -torch.sin(torch.pi * x), atol=1e-6, rtol=0)
        t = torch.linspace(0, 1, 11)
        for xb in (-1.0, 1.0):
            bc = model(torch.column_stack([torch.full_like(t, xb), t])).ravel()
            torch.testing.assert_close(bc, torch.zeros_like(t), atol=1e-6, rtol=0)

    def test_short_training_reduces_loss(self):
        from pinn_burgers.model import train_pinn
        _, history = train_pinn(seed=0, adam_epochs=300, lbfgs_iters=0,
                                n_collocation=1000, n_ic=64, n_bc=64,
                                hidden_layers=2, hidden_units=20,
                                log_every=100)
        self.assertLess(history[-1]["loss_total"], history[0]["loss_total"])


if __name__ == "__main__":
    unittest.main()
