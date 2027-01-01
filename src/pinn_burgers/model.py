"""PyTorch PINN for the viscous Burgers equation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .burgers import NU


class PINN(nn.Module):
    """MLP (x, t) -> u with tanh activations (smooth, twice differentiable)."""

    def __init__(self, hidden_layers: int = 4, hidden_units: int = 50):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, hidden_units), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_units, hidden_units), nn.Tanh()]
        layers += [nn.Linear(hidden_units, 1)]
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        # Hard-constraint ansatz: u = -sin(pi*x) + t*(1-x^2)*N(x, t)
        # satisfies the IC exactly at t=0 and BCs exactly at x=+/-1,
        # so training optimises the PDE residual only.
        x, t = xt[:, 0:1], xt[:, 1:2]
        return -torch.sin(torch.pi * x) + t * (1.0 - x ** 2) * self.net(xt)


def pde_residual(model: PINN, xt: torch.Tensor, nu: float = NU) -> torch.Tensor:
    """u_t + u*u_x - nu*u_xx at collocation points xt (requires_grad)."""
    u = model(xt)
    grads = torch.autograd.grad(u, xt, torch.ones_like(u), create_graph=True)[0]
    u_x, u_t = grads[:, 0:1], grads[:, 1:2]
    u_xx = torch.autograd.grad(u_x, xt, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    return u_t + u * u_x - nu * u_xx


def sample_points(n_collocation: int, n_ic: int, n_bc: int,
                  rng: np.random.Generator):
    """Latin-hypercube-free uniform sampling with a seeded RNG."""
    x_c = rng.uniform(-1.0, 1.0, n_collocation)
    t_c = rng.uniform(0.0, 1.0, n_collocation)
    collocation = np.column_stack([x_c, t_c]).astype(np.float32)

    x_ic = rng.uniform(-1.0, 1.0, n_ic)
    ic = np.column_stack([x_ic, np.zeros_like(x_ic)]).astype(np.float32)
    ic_target = (-np.sin(np.pi * x_ic)).astype(np.float32).reshape(-1, 1)

    t_bc = rng.uniform(0.0, 1.0, n_bc)
    x_bc = rng.choice([-1.0, 1.0], size=n_bc)
    bc = np.column_stack([x_bc, t_bc]).astype(np.float32)
    bc_target = np.zeros((n_bc, 1), dtype=np.float32)
    return collocation, ic, ic_target, bc, bc_target


def train_pinn(seed: int = 42, adam_epochs: int = 4000, lbfgs_iters: int = 500,
               n_collocation: int = 10000, n_ic: int = 256, n_bc: int = 256,
               hidden_layers: int = 4, hidden_units: int = 50,
               lr: float = 1e-3, log_every: int = 500):
    """Train with Adam then L-BFGS. Returns (model, history list of dicts)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PINN(hidden_layers, hidden_units)

    coll, ic, ic_y, bc, bc_y = sample_points(n_collocation, n_ic, n_bc, rng)
    xt_c = torch.tensor(coll, requires_grad=True)
    xt_ic, y_ic = torch.tensor(ic), torch.tensor(ic_y)
    xt_bc, y_bc = torch.tensor(bc), torch.tensor(bc_y)

    def losses():
        loss_pde = torch.mean(pde_residual(model, xt_c) ** 2)
        loss_ic = torch.mean((model(xt_ic) - y_ic) ** 2)
        loss_bc = torch.mean((model(xt_bc) - y_bc) ** 2)
        return loss_pde, loss_ic, loss_bc

    history = []
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
    for epoch in range(1, adam_epochs + 1):
        optimizer.zero_grad()
        loss_pde, loss_ic, loss_bc = losses()
        loss = loss_pde + loss_ic + loss_bc
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch % log_every == 0 or epoch == 1:
            history.append({
                "stage": "adam", "step": epoch,
                "loss_total": float(loss.detach()),
                "loss_pde": float(loss_pde.detach()),
                "loss_ic": float(loss_ic.detach()),
                "loss_bc": float(loss_bc.detach()),
            })

    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), max_iter=lbfgs_iters, max_eval=lbfgs_iters * 2,
            history_size=50, line_search_fn="strong_wolfe",
            tolerance_grad=1e-9, tolerance_change=1e-12,
        )
        step = {"n": 0}

        def closure():
            lbfgs.zero_grad()
            loss_pde, loss_ic, loss_bc = losses()
            loss = loss_pde + loss_ic + loss_bc
            loss.backward()
            step["n"] += 1
            if step["n"] % log_every == 0:
                history.append({
                    "stage": "lbfgs", "step": step["n"],
                    "loss_total": float(loss.detach()),
                    "loss_pde": float(loss_pde.detach()),
                    "loss_ic": float(loss_ic.detach()),
                    "loss_bc": float(loss_bc.detach()),
                })
            return loss

        lbfgs.step(closure)
        loss_pde, loss_ic, loss_bc = losses()
        history.append({
            "stage": "lbfgs_final", "step": step["n"],
            "loss_total": float((loss_pde + loss_ic + loss_bc).detach()),
            "loss_pde": float(loss_pde.detach()),
            "loss_ic": float(loss_ic.detach()),
            "loss_bc": float(loss_bc.detach()),
        })
    return model, history


@torch.no_grad()
def predict_grid(model: PINN, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Predict U[i, j] = u(x_j, t_i) on a tensor grid."""
    model.eval()
    xx, tt = np.meshgrid(x, t)
    xt = np.column_stack([xx.ravel(), tt.ravel()]).astype(np.float32)
    out = []
    for i in range(0, len(xt), 20000):
        out.append(model(torch.tensor(xt[i:i + 20000])).numpy().ravel())
    return np.concatenate(out).reshape(len(t), len(x))
