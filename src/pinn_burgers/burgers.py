"""Viscous Burgers equation: reference and finite-difference solvers.

PDE:  u_t + u * u_x = nu * u_xx,   x in [-1, 1], t in [0, 1]
IC:   u(x, 0) = -sin(pi * x)
BC:   u(-1, t) = u(1, t) = 0
nu:   0.01 / pi  (the canonical Raissi et al. benchmark value)

The reference solution is a fine-grid explicit finite-difference solution
(nx=801). It is *not* an exact solution; the coarse FDM baseline and the
PINN are both scored against it, and that limitation is stated in the
README. Grid-convergence of the reference is checked in the test suite by
comparing nx=401 against nx=801.
"""
from __future__ import annotations

import numpy as np

NU = 0.01 / np.pi
X_MIN, X_MAX = -1.0, 1.0
T_MAX = 1.0


def initial_condition(x: np.ndarray) -> np.ndarray:
    return -np.sin(np.pi * x)


def solve_fdm(nx: int = 201, dt: float | None = None, nu: float = NU,
              t_max: float = T_MAX, snapshot_times: np.ndarray | None = None,
              scheme: str = "upwind"):
    """Finite-difference solver.

    scheme="upwind": explicit Euler, first-order upwind advection
    (the coarse baseline; numerically diffusive at the shock).
    scheme="central-rk4": method of lines, second-order central
    differences in space, classic RK4 in time (used for the fine-grid
    reference because it is far less diffusive).
    Returns (x, t_snapshots, U) where U[i, j] = u(x_j, t_i).
    """
    x = np.linspace(X_MIN, X_MAX, nx)
    dx = x[1] - x[0]
    if dt is None:
        # Stability: diffusion dt <= dx^2/(2 nu); advection dt <= dx/max|u|.
        dt = 0.4 * min(dx * dx / (2.0 * nu), dx / 1.0)
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps
    if snapshot_times is None:
        snapshot_times = np.linspace(0.0, t_max, 101)
    snap_steps = {int(round(t / dt)): i for i, t in enumerate(snapshot_times)}

    u = initial_condition(x)
    u[0] = u[-1] = 0.0
    U = np.empty((len(snapshot_times), nx))
    if 0 in snap_steps:
        U[snap_steps[0]] = u
    def rhs(v: np.ndarray) -> np.ndarray:
        dudx = (v[2:] - v[:-2]) / (2.0 * dx)
        d2udx2 = (v[2:] - 2.0 * v[1:-1] + v[:-2]) / (dx * dx)
        out = np.zeros_like(v)
        out[1:-1] = -v[1:-1] * dudx + nu * d2udx2
        return out

    for step in range(1, n_steps + 1):
        if scheme == "central-rk4":
            k1 = rhs(u); k2 = rhs(u + 0.5 * dt * k1)
            k3 = rhs(u + 0.5 * dt * k2); k4 = rhs(u + dt * k3)
            u = u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        elif scheme == "upwind":
            dudx_upwind = np.where(
                u[1:-1] >= 0,
                (u[1:-1] - u[:-2]) / dx,
                (u[2:] - u[1:-1]) / dx,
            )
            d2udx2 = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
            u_new = u.copy()
            u_new[1:-1] = u[1:-1] + dt * (-u[1:-1] * dudx_upwind + nu * d2udx2)
            u = u_new
        else:
            raise ValueError(f"unknown scheme: {scheme}")
        u[0] = u[-1] = 0.0
        if step in snap_steps:
            U[snap_steps[step]] = u
    return x, snapshot_times, U


def reference_solution(nx: int = 801, snapshot_times: np.ndarray | None = None):
    """Fine-grid FDM reference (not exact; see module docstring)."""
    return solve_fdm(nx=nx, snapshot_times=snapshot_times, scheme="central-rk4")


def relative_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - ref) ** 2)))


def interpolate_to(U: np.ndarray, x_from: np.ndarray, x_to: np.ndarray) -> np.ndarray:
    """Linear interpolation of each snapshot row onto a new x-grid."""
    return np.vstack([np.interp(x_to, x_from, row) for row in U])
