"""Experiment 1: Finite-Window Cyclic Arbitrage Dynamics and Arbitraged-Point Whitening.

Verifies:
- Weighted-markout norm descent along arbitrage rounds.
- Pointwise and aggregate descent identities.
- Square-summability bound.
- Whiteness and orthogonality of accumulated returns.

Runs under four configurations:
  (A) M=N=2, gamma=1.0  (complete info, full step)
  (B) M=N=2, gamma=0.5  (complete info, partial step)
  (C) M=4, N=2, gamma=1.0  (incomplete info, full step)
  (D) M=4, N=2, gamma=0.5  (incomplete info, partial step)
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core_model import ModelParams, build_initial_coefficients
from src.cyclic_arbitrage import run_arbitrage_rounds, extract_accumulation_point
from src.diagnostics import (
    check_descent_identity_pointwise,
    check_descent_identity_aggregate,
    check_square_summability,
    check_whiteness,
    check_orthogonality_to_fundamentals,
    compute_covariance_matrix,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Manifest of implementation conventions (paper gives no numerical calibration)
# ---------------------------------------------------------------------------
MANIFEST = {
    "T": 15,
    "lambda_": 2.0,
    "lambda_prime": 1.0,
    "kappa": 1.5,
    "kappa_prime": 0.8,
    "rho_L": 0.6,
    "filter_scale": 1.0,
    "num_rounds": 60,
    "d_0": 0,
}


def make_params(N: int, M: int, gamma: float) -> ModelParams:
    """Create ModelParams with symmetric fundamental variances."""
    sigma_total = 1.0
    sigma_each = sigma_total / np.sqrt(M)
    return ModelParams(
        T=MANIFEST["T"],
        N=N,
        M=M,
        d_0=MANIFEST["d_0"],
        lambda_=MANIFEST["lambda_"],
        lambda_prime=MANIFEST["lambda_prime"],
        gamma=gamma,
        kappa=MANIFEST["kappa"],
        kappa_prime=MANIFEST["kappa_prime"],
        sigma_y=[sigma_each] * M,
        rho_L=MANIFEST["rho_L"],
        filter_scale=MANIFEST["filter_scale"],
    )


def run_single_config(label: str, p: ModelParams, num_rounds: int) -> dict:
    """Run one configuration and collect all diagnostics."""
    print(f"\n{'='*60}")
    print(f"Configuration: {label}  (N={p.N}, M={p.M}, gamma={p.gamma})")
    print(f"rho_AC = {p.rho_AC:.4f}")

    X0 = build_initial_coefficients(p)
    result = run_arbitrage_rounds(p, num_rounds, X0)

    # ------- Descent identity checks on first few rounds -------
    Z_hist = result["Z_history"]
    V_hist = result["V_history"]

    ptwise_errors = []
    agg_errors = []
    for m in range(min(5, num_rounds)):
        Zm = Z_hist[m]
        Zm1 = Z_hist[m + 1]
        Vm = V_hist[m]
        pt = check_descent_identity_pointwise(Zm, Zm1, Vm, p.gamma)
        ag = check_descent_identity_aggregate(Zm, Zm1, p.gamma)
        ptwise_errors.append(pt["max_error"])
        agg_errors.append(ag["error"])

    # ------- Square-summability bound -------
    sq_sum = check_square_summability(result)

    # ------- Extract accumulation point (all residue classes) -------
    accum_results = {}
    for residue in range(p.N):
        X_star, Z_star = extract_accumulation_point(result, residue=residue)
        white = check_whiteness(X_star)
        orth = check_orthogonality_to_fundamentals(X_star, p)
        accum_results[residue] = {
            "whiteness_max_off_diag": white["max_off_diagonal"],
            "whiteness_passed": white["passed"],
            "orthogonality_num_violations": orth["num_violations"],
            "orthogonality_max_cov": orth["max_cov"],
            "orthogonality_passed": orth["passed"],
        }

    # ------- Norm sequences -------
    norms_Z = result["norms_Z"]
    norms_V = result["norms_V"]
    norms_step = result["norms_step"]

    is_monotone = bool(np.all(np.diff(norms_Z) <= 1e-10))
    V_trend = float(norms_V[-1]) < float(norms_V[0]) if len(norms_V) > 1 else True

    summary = {
        "label": label,
        "N": p.N, "M": p.M, "gamma": p.gamma, "T": p.T,
        "rho_AC": p.rho_AC,
        "max_pointwise_descent_error": float(max(ptwise_errors)),
        "max_aggregate_descent_error": float(max(agg_errors)),
        "descent_identity_passed": float(max(ptwise_errors)) < 1e-6,
        "square_summability_satisfied": sq_sum["satisfied"],
        "norm_Z_monotone": is_monotone,
        "forecast_energy_declining": V_trend,
        "norm_Z_initial": float(norms_Z[0]),
        "norm_Z_final": float(norms_Z[-1]),
        "accumulation_points": accum_results,
    }

    print(f"  norm_Z[0]={norms_Z[0]:.4f}, norm_Z[-1]={norms_Z[-1]:.6f}")
    print(f"  Monotone descent: {is_monotone}")
    print(f"  Descent identity max error (ptwise): {max(ptwise_errors):.2e}")
    print(f"  Square-summability: {sq_sum['satisfied']} "
          f"(sum_steps={sq_sum['sum_steps']:.4f}, bound={sq_sum['bound']:.4f})")
    for res, ar in accum_results.items():
        print(f"  Residue {res}: whiteness={ar['whiteness_max_off_diag']:.2e}, "
              f"orthog_violations={ar['orthogonality_num_violations']}")

    return {"summary": summary, "result": result, "params": p}


def plot_norm_trajectories(all_runs: list, save_path: str) -> None:
    """Plot ||Z^(m)||^2 and ||V^(m)||^2 for all configurations."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, run in zip(axes, all_runs):
        s = run["summary"]
        norms_Z = run["result"]["norms_Z"]
        norms_V = run["result"]["norms_V"]
        rounds = np.arange(1, len(norms_Z) + 1)

        ax.semilogy(rounds, norms_Z, "b-o", ms=3, label=r"$\|Z^{(m)}\|^2$")
        ax.semilogy(rounds, norms_V + 1e-20, "r--s", ms=3,
                    label=r"$\|V^{(m)}\|^2$ (forecast energy)")
        ax.set_title(f"{s['label']}\nN={s['N']}, M={s['M']}, γ={s['gamma']}", fontsize=9)
        ax.set_xlabel("Round m")
        ax.set_ylabel("Norm (log scale)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Exp 1: Weighted-Markout Norm and Forecast Energy Decay", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_covariance_heatmap(X_star: np.ndarray, label: str, save_path: str) -> None:
    """Plot the covariance matrix of the arbitraged returns."""
    C = compute_covariance_matrix(X_star)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(C, aspect="auto", cmap="RdBu_r",
                   vmin=-np.max(np.abs(C)), vmax=np.max(np.abs(C)))
    plt.colorbar(im, ax=ax)
    ax.set_title(f"Cov(x_t*, x_s*) — {label}", fontsize=10)
    ax.set_xlabel("Time s")
    ax.set_ylabel("Time t")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def main() -> dict:
    num_rounds = MANIFEST["num_rounds"]

    configs = [
        ("A_MN2_gamma1", 2, 2, 1.0),
        ("B_MN2_gamma05", 2, 2, 0.5),
        ("C_M4N2_gamma1", 2, 4, 1.0),
        ("D_M4N2_gamma05", 2, 4, 0.5),
    ]

    all_runs = []
    for label, N, M, gamma in configs:
        p = make_params(N, M, gamma)
        run = run_single_config(label, p, num_rounds)
        all_runs.append(run)

    # Plots
    plot_norm_trajectories(
        all_runs,
        os.path.join(RESULTS_DIR, "exp1_norm_trajectories.png"),
    )

    # Covariance heatmaps for M=N case
    for run in all_runs[:2]:  # first two are M=N
        X_star, _ = extract_accumulation_point(run["result"], residue=0)
        label = run["summary"]["label"]
        plot_covariance_heatmap(
            X_star, label,
            os.path.join(RESULTS_DIR, f"exp1_cov_{label}.png"),
        )

    # Collect results
    final = {
        "experiment": "exp_1",
        "manifest": MANIFEST,
        "configurations": [r["summary"] for r in all_runs],
    }
    return final


if __name__ == "__main__":
    res = main()
    print("\n--- Exp 1 Summary ---")
    for cfg in res["configurations"]:
        print(f"  {cfg['label']}: monotone={cfg['norm_Z_monotone']}, "
              f"whiteness_passed={cfg['accumulation_points'][0]['whiteness_passed']}, "
              f"orth_passed={cfg['accumulation_points'][0]['orthogonality_passed']}")
