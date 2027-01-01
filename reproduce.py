#!/usr/bin/env python3
"""Reproduce the PINN vs FDM Burgers benchmark.

Usage:
    python reproduce.py --config configs/default.json

Writes results/summary.json, results/training_history.csv and
figures/comparison.png. Every number in the README comes from a run of
this script; nothing is hand-entered.

Scoring: both the PINN and the coarse FDM baseline (nx=201) are compared
against a fine-grid FDM reference (nx=801) on a 101 x 201 (t, x) grid.
The reference is itself numerical, not exact -- see README limitations.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np

from pinn_burgers.burgers import (
    NU, interpolate_to, reference_solution, relative_l2, rmse, solve_fdm,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--quick", action="store_true",
                    help="short smoke run (fewer epochs); numbers not for README")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.quick:
        cfg["adam_epochs"] = 200
        cfg["lbfgs_iters"] = 0
        cfg["n_collocation"] = 2000

    import torch
    from pinn_burgers.model import predict_grid, train_pinn

    torch.set_num_threads(cfg.get("torch_threads", 4))
    snapshot_times = np.linspace(0.0, 1.0, 101)

    # --- reference + FDM baseline -------------------------------------
    t0 = time.perf_counter()
    x_ref, _, U_ref = reference_solution(nx=cfg["reference_nx"],
                                         snapshot_times=snapshot_times)
    ref_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_fdm, _, U_fdm_coarse = solve_fdm(nx=cfg["fdm_nx"],
                                       snapshot_times=snapshot_times)
    fdm_seconds = time.perf_counter() - t0
    U_fdm = interpolate_to(U_fdm_coarse, x_fdm, x_ref)

    # Stronger classical comparator: second-order central + RK4, nx=401.
    t0 = time.perf_counter()
    x_c, _, U_c_coarse = solve_fdm(nx=401, snapshot_times=snapshot_times,
                                   scheme="central-rk4")
    central_seconds = time.perf_counter() - t0
    U_central = interpolate_to(U_c_coarse, x_c, x_ref)

    # --- PINN ----------------------------------------------------------
    t0 = time.perf_counter()
    model, history = train_pinn(
        seed=cfg["seed"], adam_epochs=cfg["adam_epochs"],
        lbfgs_iters=cfg["lbfgs_iters"], n_collocation=cfg["n_collocation"],
        n_ic=cfg["n_ic"], n_bc=cfg["n_bc"],
        hidden_layers=cfg["hidden_layers"], hidden_units=cfg["hidden_units"],
        lr=cfg["lr"],
    )
    pinn_train_seconds = time.perf_counter() - t0
    U_pinn = predict_grid(model, x_ref, snapshot_times)

    summary = {
        "problem": {
            "pde": "u_t + u*u_x = nu*u_xx",
            "nu": NU,
            "domain": "x in [-1, 1], t in [0, 1]",
            "ic": "u(x, 0) = -sin(pi*x)",
            "bc": "u(-1, t) = u(1, t) = 0",
            "reference": f"fine-grid FDM nx={cfg['reference_nx']} (numerical, not exact)",
            "eval_grid": f"{len(snapshot_times)} x {len(x_ref)} (t, x)",
        },
        "config": cfg,
        "quick_smoke_run": bool(args.quick),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "fdm_baseline": {
            "nx": cfg["fdm_nx"],
            "relative_l2": relative_l2(U_fdm, U_ref),
            "rmse": rmse(U_fdm, U_ref),
            "max_abs_error": float(np.max(np.abs(U_fdm - U_ref))),
            "wall_seconds": fdm_seconds,
        },
        "fdm_central_rk4": {
            "nx": 401,
            "relative_l2": relative_l2(U_central, U_ref),
            "rmse": rmse(U_central, U_ref),
            "max_abs_error": float(np.max(np.abs(U_central - U_ref))),
            "wall_seconds": central_seconds,
        },
        "pinn": {
            "relative_l2": relative_l2(U_pinn, U_ref),
            "rmse": rmse(U_pinn, U_ref),
            "max_abs_error": float(np.max(np.abs(U_pinn - U_ref))),
            "train_wall_seconds": pinn_train_seconds,
            "final_losses": history[-1] if history else None,
        },
        "reference_wall_seconds": ref_seconds,
    }

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open("results/training_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "step", "loss_total",
                                          "loss_pde", "loss_ic", "loss_bc"])
        w.writeheader()
        w.writerows(history)
    torch.save(model.state_dict(), "results/pinn_weights.pt")

    # --- figure --------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for ax, U, title in [
        (axes[0], U_ref, "Reference (FDM nx=801)"),
        (axes[1], U_pinn, "PINN"),
        (axes[2], np.abs(U_pinn - U_ref), "|PINN - reference|"),
    ]:
        im = ax.imshow(U, extent=[-1, 1, 0, 1], origin="lower",
                       aspect="auto", cmap="viridis" if "abs" not in title else "magma")
        ax.set_xlabel("x"); ax.set_ylabel("t"); ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.9)
    fig.savefig("figures/comparison.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for ti in [0.25, 0.5, 0.75, 1.0]:
        i = int(round(ti * 100))
        ax.plot(x_ref, U_ref[i], label=f"ref t={ti}")
        ax.plot(x_ref, U_pinn[i], "--", label=f"PINN t={ti}")
    ax.set_xlabel("x"); ax.set_ylabel("u(x, t)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Burgers profiles: reference vs PINN")
    fig.savefig("figures/profiles.png", dpi=150)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
