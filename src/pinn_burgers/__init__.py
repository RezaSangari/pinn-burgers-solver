"""PINN vs finite-difference baseline for the viscous Burgers equation."""
from .burgers import NU, reference_solution, relative_l2, rmse, solve_fdm

__all__ = ["NU", "reference_solution", "relative_l2", "rmse", "solve_fdm"]
__version__ = "0.1.0"
