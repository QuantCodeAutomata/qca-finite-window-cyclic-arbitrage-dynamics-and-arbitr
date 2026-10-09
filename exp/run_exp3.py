"""Experiment 3: Stationary-Limit Approximation and Verification of All-Pass Diffusive Impact.

Increases the finite window T and analyzes interior behavior of the impact kernel K^*.
Checks whether:
  - Interior of K^*[t,s] becomes approximately Toeplitz.
  - Impact covariance approaches diagonal with constant entries.
  - Normalized transfer function U = K^*/c approaches unit modulus.
  - Hankel matrix has rank <= d_0.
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
from src.completeness import extract_impact_component
from src.stationary import (
    extract_impact_kernel,
    check_toeplitz_structure,
    compute_impact_covariance,
    check_impact_covariance_diagonal,
    verify_allpass_property,
    compute_hankel_rank,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MANIFEST = {
    "T_grid": [10, 16, 22],
    "N": 2,
    "M": 2,
    "d_0": 1,
    "lambda_": 2.0,
    "lambda_prime": 1.0,
    "kappa": 1.5,
    "kappa_prime": 0.8,
    "rho_L": 0.5,
    "filter_scale": 1.0,
    "gamma": 0.8,
    "num_rounds": 80,
    "sigma_y_total": 1.0,
    "boundary": 2,
}


def make_params(T: int) -> ModelParams:
    N = MANIFEST["N"]
    M = MANIFEST["M"]
    sigma_each = MANIFEST["sigma_y_total"] / np.sqrt(M)
    return ModelParams(
        T=T,
        N=N,
        M=M,
        d_0=MANIFEST["d_0"],
        lambda_=MANIFEST["lambda_"],
        lambda_prime=MANIFEST["lambda_prime"],
        gamma=MANIFEST["gamma"],
        kappa=MANIFEST["kappa"],
        kappa_prime=MANIFEST["kappa_prime"],
        sigma_y=[sigma_each] * M,
        rho_L=MANIFEST["rho_L"],
        filter_scale=MANIFEST["filter_scale"],
    )


def run_for_horizon(T: int) -> dict:
    """Run experiment for a single horizon T and extract stationary diagnostics."""
    print(f"\n  [T={T}]")
    p = make_params(T)
    X0 = build_initial_coefficients(p)
    result = run_arbitrage_rounds(p, MANIFEST["num_rounds"], X0)

    # Use M=N so fundamentals cancel cleanly
    X_star, Z_star = extract_accumulation_point(result, residue=0)

    # Extract impact kernel K^* (lower triangular T x T) and R^* (T x d_0)
    K, R = extract_impact_kernel(X_star, p)

    # Toeplitz structure test
    boundary = min(MANIFEST["boundary"], T // 4)
    toeplitz_res = check_toeplitz_structure(K, boundary=boundary)

    # Impact covariance
    Sigma_j = compute_impact_covariance(K, R if p.d_0 > 0 else None)
    diag_res = check_impact_covariance_diagonal(Sigma_j, boundary=boundary)

    c_sq_est = diag_res.get("c_sq_estimate", float(np.mean(np.diag(Sigma_j))))
    c_est = float(np.sqrt(max(c_sq_est, 1e-20)))

    # All-pass verification on estimated stationary kernel
    k_kernel = toeplitz_res.get("estimated_kernel", np.array([]))
    allpass_res = {"passed": False, "max_modulus_error": np.nan}
    hankel_res = {"singular_values": np.array([]), "effective_rank_0.01": 0}
    if len(k_kernel) >= 3 and c_est > 1e-10:
        allpass_res = verify_allpass_property(k_kernel, c_est)
        hankel_res = compute_hankel_rank(k_kernel)

    # Normalization identity test (optional)
    rho_AC = p.rho_AC
    norm_identity_err = np.nan
    if len(k_kernel) >= 2 and c_est > 1e-10:
        # Evaluate K^*(rho_AC^{-1}) via causal power series evaluated at z=1/rho_AC
        z_val = 1.0 / rho_AC
        K_at_z = float(sum(k_kernel[k] * z_val**k for k in range(len(k_kernel))))
        # Compare c*U(1/rho_AC) vs ((lambda*kappa' - kappa*lambda')/(lambda-lambda'))*L(1/rho_AC)
        from src.core_model import compute_L_coeffs
        L_coeffs = compute_L_coeffs(p, len(k_kernel))
        L_at_z = float(sum(L_coeffs[k] * z_val**k for k in range(len(L_coeffs))))
        target = ((p.lambda_ * p.kappa_prime - p.kappa * p.lambda_prime) /
                  (p.lambda_ - p.lambda_prime)) * L_at_z
        # Left-hand side: K_at_z (this is c * U(1/rho_AC) since K=c*U in kernel form)
        norm_identity_err = float(abs(K_at_z - target))

    print(f"    Toeplitz mean_std={toeplitz_res['mean_std']:.4f}, "
          f"c_est={c_est:.4f}")
    print(f"    Cov diag check: passed={diag_res['passed']}, "
          f"max_off={diag_res['max_off_diagonal']:.4f}")
    print(f"    All-pass modulus error: {allpass_res['max_modulus_error']:.4f}")
    print(f"    Hankel eff rank (0.01): {hankel_res['effective_rank_0.01']}")

    return {
        "T": T,
        "c_estimate": c_est,
        "toeplitz_mean_std": float(toeplitz_res["mean_std"]) if not np.isnan(toeplitz_res["mean_std"]) else None,
        "estimated_kernel": k_kernel.tolist() if hasattr(k_kernel, "tolist") else [],
        "impact_cov_max_off_diag": float(diag_res["max_off_diagonal"]),
        "impact_cov_diag_std": float(diag_res["diagonal_std"]),
        "allpass_max_modulus_error": float(allpass_res["max_modulus_error"]) if not np.isnan(allpass_res["max_modulus_error"]) else None,
        "hankel_eff_rank_001": int(hankel_res["effective_rank_0.01"]),
        "d_0": p.d_0,
        "norm_identity_error": float(norm_identity_err) if not np.isnan(norm_identity_err) else None,
        "K_matrix": K,
        "Sigma_j": Sigma_j,
        "allpass_freqs": allpass_res.get("freqs", np.array([])),
        "allpass_modulus": allpass_res.get("modulus", np.array([])),
    }


def plot_toeplitz_convergence(horizon_results: list, save_path: str) -> None:
    """Plot Toeplitz deviation vs T."""
    T_vals = [r["T"] for r in horizon_results]
    std_vals = [r["toeplitz_mean_std"] or 0 for r in horizon_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(T_vals, std_vals, "bo-", ms=8)
    ax1.set_xlabel("Horizon T")
    ax1.set_ylabel("Mean per-lag std of K[t,t-ℓ]")
    ax1.set_title("Toeplitz Convergence of Interior K^*")
    ax1.grid(True, alpha=0.3)

    ax2.plot(T_vals, [r["impact_cov_max_off_diag"] for r in horizon_results], "rs-", ms=8)
    ax2.set_xlabel("Horizon T")
    ax2.set_ylabel("Max off-diagonal of Σ_j")
    ax2.set_title("Impact Covariance Diagonality vs T")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Exp 3: Stationary Limit Approximation", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_allpass_modulus(horizon_results: list, save_path: str) -> None:
    """Plot |U(e^{iω})| for each T."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.viridis(np.linspace(0, 1, len(horizon_results)))
    for r, col in zip(horizon_results, colors):
        freqs = r["allpass_freqs"]
        modulus = r["allpass_modulus"]
        if len(freqs) > 0 and len(modulus) > 0:
            ax.plot(freqs / np.pi, modulus, color=col, label=f"T={r['T']}")
    ax.axhline(1.0, color="k", linestyle="--", alpha=0.5, label="All-pass target")
    ax.set_xlabel("Normalized frequency ω/π")
    ax.set_ylabel("|U(e^{iω})|")
    ax.set_title("Exp 3: Normalized Impact Kernel Frequency Response")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_kernel_heatmap(K: np.ndarray, T: int, save_path: str) -> None:
    """Plot K^*[t,s] heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    vmax = max(np.max(np.abs(K)), 1e-8)
    im = ax.imshow(K, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax)
    ax.set_title(f"K^*[t,s] impact kernel (T={T})", fontsize=10)
    ax.set_xlabel("Time s (causal)")
    ax.set_ylabel("Time t")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def main() -> dict:
    print("\n=== Experiment 3: Stationary-Limit Approximation ===")
    horizon_results = []
    for T in MANIFEST["T_grid"]:
        res = run_for_horizon(T)
        # Save heatmap
        plot_kernel_heatmap(
            res["K_matrix"], T,
            os.path.join(RESULTS_DIR, f"exp3_K_kernel_T{T}.png"),
        )
        # Strip numpy arrays for JSON
        res_clean = {k: v for k, v in res.items()
                     if not isinstance(v, np.ndarray)}
        horizon_results.append(res_clean)

    # collect full results with arrays for plots
    full_results = []
    for T in MANIFEST["T_grid"]:
        res = run_for_horizon(T)
        full_results.append(res)

    plot_toeplitz_convergence(full_results,
                              os.path.join(RESULTS_DIR, "exp3_toeplitz_convergence.png"))
    plot_allpass_modulus(full_results,
                         os.path.join(RESULTS_DIR, "exp3_allpass_modulus.png"))

    final = {
        "experiment": "exp_3",
        "manifest": MANIFEST,
        "horizon_results": horizon_results,
    }

    print("\n--- Exp 3 Summary ---")
    for r in horizon_results:
        tpl = f"{r['toeplitz_mean_std']:.4f}" if r['toeplitz_mean_std'] is not None else "N/A"
        apm = f"{r['allpass_max_modulus_error']:.4f}" if r['allpass_max_modulus_error'] is not None else "N/A"
        print(f"  T={r['T']}: Toeplitz_std={tpl}, allpass_err={apm}, "
              f"Hankel_rank={r['hankel_eff_rank_001']}")

    return final


if __name__ == "__main__":
    main()
