import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_burgers.burgers import (
    NU, initial_condition, interpolate_to, reference_solution,
    relative_l2, rmse, solve_fdm,
)


class TestBurgersFDM(unittest.TestCase):
    def test_initial_condition(self):
        x = np.linspace(-1, 1, 11)
        np.testing.assert_allclose(initial_condition(x), -np.sin(np.pi * x))
        self.assertAlmostEqual(initial_condition(np.array([0.5]))[0], -1.0)

    def test_boundary_conditions_held(self):
        _, _, U = solve_fdm(nx=101)
        np.testing.assert_allclose(U[:, 0], 0.0)
        np.testing.assert_allclose(U[:, -1], 0.0)

    def test_solution_decays_and_stays_bounded(self):
        _, _, U = solve_fdm(nx=201)
        self.assertTrue(np.all(np.isfinite(U)))
        self.assertLessEqual(np.max(np.abs(U)), 1.0 + 1e-9)
        # Energy decays under viscosity.
        self.assertLess(np.mean(U[-1] ** 2), np.mean(U[0] ** 2))

    def test_grid_convergence(self):
        # Coarser grids approach the fine reference as nx grows.
        times = np.linspace(0, 1, 101)
        x_ref, _, U_ref = reference_solution(nx=801, snapshot_times=times)
        errors = []
        for nx in (101, 201, 401):
            x, _, U = solve_fdm(nx=nx, snapshot_times=times)
            errors.append(relative_l2(interpolate_to(U, x, x_ref), U_ref))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[2], 0.03)  # first-order upwind: slow convergence

    def test_metrics(self):
        a = np.ones((3, 3))
        self.assertEqual(relative_l2(a, a), 0.0)
        self.assertEqual(rmse(a, a), 0.0)
        self.assertAlmostEqual(rmse(a, a + 1.0), 1.0)

    def test_nu_value(self):
        self.assertAlmostEqual(NU, 0.01 / np.pi)


if __name__ == "__main__":
    unittest.main()
