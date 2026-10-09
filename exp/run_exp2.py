"""Experiment 2: Aggregate Informational Completeness and Elimination of Nuisance Channels.

Verifies that under M=N (complete information), the arbitraged returns decompose as
    x_t^* = y_t + j_t^*
with H_i^* = I for all i=1,...,N and j^* driven only by w and xi_0.

Also runs a distributed-information scaling study: increasing N with M=N and
sigma_i^2 = sigma_y^2/N shows individual share ~ 1/N while collective completeness holds.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core_model import ModelParams, build_initial_coefficients
from src.cyclic_arbitrage import run_arbitrage_rounds, extract_accumulation_point
from src.completeness import (
    extract_fundamental_loadings,
    check_H_equals_identity,
    extract_impact_component,
    check_impact_no_fundamental,
    compute_information_share,
)
from src.diagnostics import check_whiteness, compute_covariance_matrix

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MANIFEST = {
    "T": 12,
    "lambda_": 2.0,
    "lambda_prime": 1.0,
    "kappa": 1.5,
    "kappa_prime": 0.8,
    "rho_L": 0.5,
    "filter_scale": 1.0,
    "gamma": 0.7,
    "num_rounds": 80,
    "sigma_y_total": 1.0,
    "d_0": 0,
    "N_scaling_grid": [1, 2, 3, 4],
}


def make_params(N: int, M: int, d_0: int = 0) -> ModelParams:
    sigma_each = MANIFEST["sigma_y_total"] / np.sqrt(M)
    return ModelParams(
        T=MANIFEST["T"],
        N=N,
        M=M,
        d_0=d_0,
        lambda_=MANIFEST["lambda_"],
        lambda_prime=MANIFEST["lambda_prime"],
        gamma=MANIFEST["gamma"],
        kappa=MANIFEST["kappa"],
        kappa_prime=MANIFEST["kappa_prime"],
        sigma_y=[sigma_each] * M,
        rho_L=MANIFEST["rho_L"],
        filter_scale=MANIFEST["filter_scale"],
    )


def run_completeness_check(N: int, M: int, d_0: int = 0) -> dict:
    """Run the completeness analysis for one (N, M) pair."""
    label = f"N={N}_M={M}_d0={d_0}"
    print(f"\n  [{label}]")

    p = make_params(N, M, d_0)
    X0 = build_initial_coefficients(p)
    result = run_arbitrage_rounds(p, MANIFEST["num_rounds"], X0)

    # Use residue-0 accumulation point
    X_star, Z_star = extract_accumulation_point(result, residue=0)

    # Extract H_i^* coefficient matrices
    H = extract_fundamental_loadings(X_star, p)

    # Check H_i^* = I for i = 0,...,N-1 (complete info arm)
    H_check = check_H_equals_identity(H, N)

    # Impact component j^* = x^* - y
    J = extract_impact_component(X_star, p)

    # Check j^* has no y-dependence
    J_check = check_impact_no_fundamental(J, p)

    # Impact covariance diagonality
    Sigma_j = compute_covariance_matrix(J)
    T = p.T
    off_diag_vals = Sigma_j - np.diag(np.diag(Sigma_j))
    impact_cov_diag = float(np.max(np.abs(off_diag_vals)))

    # Information share
    share_info = compute_information_share(p)

    print(f"    H_i^*=I: {H_check['all_passed']} | "
          f"j^* y-free: {J_check['passed']} | "
          f"Impact cov off-diag: {impact_cov_diag:.2e}")
    print(f"    Info share (mean per agent): {share_info['mean_share']:.4f}")

    return {
        "label": label, "N": N, "M": M, "d_0": d_0,
        "H_equals_I_all": H_check["all_passed"],
        "H_per_agent": {
            i: {k: float(v) if not isinstance(v, bool) else v
                for k, v in r.items()}
            for i, r in H_check["per_agent"].items()
        },
        "impact_y_free": J_check["passed"],
        "impact_max_y_coeff": float(J_check["max_y_coefficient"]),
        "impact_cov_max_off_diag": float(impact_cov_diag),
        "info_share_per_agent": float(share_info["mean_share"]),
        "info_share_corr_sq": share_info["corr_sq"].tolist(),
    }


def plot_H_matrices(H: dict, N: int, label: str, save_path: str) -> None:
    """Plot H_i^* lower-triangular matrices for each agent."""
    fig, axes = plt.subplots(1, N, figsize=(4 * N, 4))
    if N == 1:
        axes = [axes]
    for i, ax in enumerate(axes[:N]):
        Hi = H[i]
        vmax = max(np.max(np.abs(Hi)), 1e-8)
        im = ax.imshow(Hi, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"H_{i}^* [{label}]", fontsize=9)
        ax.set_xlabel("lag τ")
        ax.set_ylabel("time t")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_scaling_study(results: list, save_path: str) -> None:
    """Plot information share vs N and H=I diagonal error vs N."""
    N_vals = [r["N"] for r in results]
    shares = [r["info_share_per_agent"] for r in results]
    H_errors = [
        max(r["H_per_agent"][i]["diagonal_error"]
            for i in range(r["N"]))
        for r in results
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(N_vals, shares, "bo-", ms=8)
    ax1.plot(N_vals, [1 / n for n in N_vals], "r--", label="1/N theory")
    ax1.set_xlabel("N (number of arbitrageurs)")
    ax1.set_ylabel("Corr²(y_t^(i), y_t)")
    ax1.set_title("Distributed Information: Individual Share ~ 1/N")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.semilogy(N_vals, [max(e, 1e-14) for e in H_errors], "gs-", ms=8)
    ax2.set_xlabel("N")
    ax2.set_ylabel("max diagonal error in H_i^* - I")
    ax2.set_title("H_i^* = I Verification Error vs N")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Exp 2: Distributed Information Scaling Study", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def main() -> dict:
    print("\n=== Experiment 2: Aggregate Informational Completeness ===")

    # --- Complete information arm: M=N ---
    complete_results = []
    for N in [2, 3]:
        res = run_completeness_check(N=N, M=N)
        complete_results.append(res)

        # Plot H matrices for this config
        p_tmp = make_params(N, N)
        X0_tmp = build_initial_coefficients(p_tmp)
        res_tmp = run_arbitrage_rounds(p_tmp, MANIFEST["num_rounds"], X0_tmp)
        X_star_tmp, _ = extract_accumulation_point(res_tmp, residue=0)
        H_tmp = extract_fundamental_loadings(X_star_tmp, p_tmp)
        plot_H_matrices(
            H_tmp, N,
            f"N=M={N}_complete",
            os.path.join(RESULTS_DIR, f"exp2_H_matrices_N{N}_complete.png"),
        )

    # --- Incomplete information control arm: M>N ---
    print("\n  [Incomplete info controls]")
    incomplete_results = []
    for N, M in [(2, 4), (2, 6)]:
        res = run_completeness_check(N=N, M=M)
        incomplete_results.append(res)

    # --- Distributed information scaling study ---
    print("\n  [Scaling study]")
    scaling_results = []
    for N in MANIFEST["N_scaling_grid"]:
        res = run_completeness_check(N=N, M=N)  # M=N always
        scaling_results.append(res)

    plot_scaling_study(
        scaling_results,
        os.path.join(RESULTS_DIR, "exp2_scaling_study.png"),
    )

    final = {
        "experiment": "exp_2",
        "manifest": MANIFEST,
        "complete_information": complete_results,
        "incomplete_information": incomplete_results,
        "scaling_study": scaling_results,
    }

    print("\n--- Exp 2 Summary ---")
    print("Complete info (M=N):")
    for r in complete_results:
        print(f"  {r['label']}: H=I: {r['H_equals_I_all']}, "
              f"j_y_free: {r['impact_y_free']}, "
              f"impact_cov_off: {r['impact_cov_max_off_diag']:.2e}")
    print("Incomplete info (M>N):")
    for r in incomplete_results:
        print(f"  {r['label']}: H=I: {r['H_equals_I_all']}, "
              f"j_y_free: {r['impact_y_free']}")

    return final


if __name__ == "__main__":
    main()
