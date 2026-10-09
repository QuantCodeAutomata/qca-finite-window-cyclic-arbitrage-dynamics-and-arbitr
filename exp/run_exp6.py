"""Experiment 6: Distorted All-Pass Tails and Restoration of Full Long-Run Relaxation.

Constructs distorted phases V = U - U(1)*H_{rhoLP} and W = (1-H_{rhoLP})*U from a
baseline causal all-pass U, and verifies:
  - V(1) = W(1) = 0 (full relaxation).
  - ||V-U||^2 = ||W-U||^2 = (1-rhoLP)/(1+rhoLP) (distortion norm).
  - tau_c = -1/log(rhoLP) crossover horizon.
  - Sum autocorrelation = 0 (long-run mean reversion).
  - Cumulative impact state variance ~ 1/(2*(1-rhoLP)).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distorted_allpass import (
    compute_H_rhoLP,
    compute_V_filter,
    compute_W_filter,
    eval_filter_at_z1,
    compute_h2_norm_sq,
    theoretical_distortion_norm,
    crossover_horizon,
    compute_autocorrelation,
    verify_zero_sum_autocorrelation,
    cumulative_state_variance,
    analyze_distorted_allpass,
)
from src.phase_economics import compute_first_order_allpass_ir

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MANIFEST = {
    "baseline_a": 0.7,          # First-order all-pass parameter (|a| < 1)
    "rhoLP_grid": [0.5, 0.7, 0.9, 0.95, 0.99],
    "ir_length": 600,
    "max_autocorr_lag": 150,
    "description": "Distorted all-pass analysis with V=U-U(1)H and W=(1-H)U",
}


def run_single_rhoLP(U: np.ndarray, rhoLP: float, ir_length: int) -> dict:
    """Run the full distorted all-pass analysis for one rhoLP value."""
    res = analyze_distorted_allpass(U, rhoLP, length=ir_length)

    print(f"  rhoLP={rhoLP}: V(1)={res['V_at_1']:.2e}, W(1)={res['W_at_1']:.2e}, "
          f"||V-U||^2={res['norm_VU']:.6f} (theory={res['theory_distortion']:.6f}), "
          f"tau_c={res['tau_c']:.2f}")

    return res


def plot_norm_vs_rhoLP(all_res: list, save_path: str) -> None:
    """Plot distortion norm and theoretical prediction vs rhoLP."""
    rho_vals = [r["rhoLP"] for r in all_res]
    norm_VU = [r["norm_VU"] for r in all_res]
    norm_WU = [r["norm_WU"] for r in all_res]
    theory = [r["theory_distortion"] for r in all_res]
    tau_c_vals = [r["tau_c"] for r in all_res]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].plot(rho_vals, norm_VU, "bo-", ms=7, label="||V-U||²")
    axes[0].plot(rho_vals, norm_WU, "rs--", ms=7, label="||W-U||²")
    axes[0].plot(rho_vals, theory, "g:", lw=2, label="(1-ρ)/(1+ρ) theory")
    axes[0].set_xlabel("ρ_LP")
    axes[0].set_ylabel("H² distortion norm")
    axes[0].set_title("Distortion Norm vs ρ_LP")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rho_vals, tau_c_vals, "mo-", ms=7)
    axes[1].set_xlabel("ρ_LP")
    axes[1].set_ylabel("τ_c = -1/log(ρ_LP)")
    axes[1].set_title("Crossover Horizon vs ρ_LP")
    axes[1].grid(True, alpha=0.3)

    # Cumulative impact variance vs (1-rhoLP)^{-1}
    cum_vars = [r["cum_var_V"] for r in all_res]
    theory_scale = [r["theoretical_cum_var_scaling"] for r in all_res]
    axes[2].loglog(rho_vals, cum_vars, "bo-", ms=7, label="Simulated Var(S_t)")
    axes[2].loglog(rho_vals, theory_scale, "g--", lw=2, label="0.5/(1-ρ_LP)")
    axes[2].set_xlabel("ρ_LP")
    axes[2].set_ylabel("Cumulative state variance")
    axes[2].set_title("Impact State Variance vs ρ_LP")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Exp 6: Distorted All-Pass Tails", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_filter_comparison(res: dict, save_path: str) -> None:
    """Plot U, V, W in time domain and frequency domain."""
    from scipy.signal import freqz
    U_ir = res["U_ir"]
    V_ir = res["V_ir"]
    W_ir = res["W_ir"]
    rhoLP = res["rhoLP"]

    plot_len = min(60, len(U_ir))
    t = np.arange(plot_len)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(t, U_ir[:plot_len], "b-o", ms=4, lw=1.5, label="U (all-pass)")
    axes[0].plot(t, V_ir[:plot_len], "r--s", ms=4, lw=1.5, label="V (distorted)")
    axes[0].plot(t, W_ir[:plot_len], "g:^", ms=4, lw=1.5, label="W (distorted)")
    axes[0].axvline(res["tau_c"], color="gray", linestyle=":", label=f"τ_c={res['tau_c']:.1f}")
    axes[0].set_xlabel("Time k")
    axes[0].set_ylabel("Impulse response")
    axes[0].set_title(f"Time Domain (ρ_LP={rhoLP})")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Frequency response
    trunc = min(300, len(U_ir))
    w_U, H_U = freqz(U_ir[:trunc], 1.0, worN=512)
    w_V, H_V = freqz(V_ir[:trunc], 1.0, worN=512)
    w_W, H_W = freqz(W_ir[:trunc], 1.0, worN=512)

    axes[1].plot(w_U / np.pi, np.abs(H_U), "b-", lw=2, label="|U|")
    axes[1].plot(w_V / np.pi, np.abs(H_V), "r--", lw=2, label="|V|")
    axes[1].plot(w_W / np.pi, np.abs(H_W), "g:", lw=2, label="|W|")
    axes[1].axhline(1.0, color="k", linestyle=":", alpha=0.4, label="All-pass ref.")
    axes[1].set_xlabel("Normalized frequency ω/π")
    axes[1].set_ylabel("Magnitude")
    axes[1].set_title(f"Frequency Domain (ρ_LP={rhoLP})")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"Exp 6: Filter Comparison (ρ_LP={rhoLP})", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_autocorrelation(all_res: list, save_path: str) -> None:
    """Plot autocorrelation of V-driven impact returns for different rhoLP."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_res)))

    for res, col in zip(all_res, colors):
        lags = np.arange(len(res["R_V"]))
        R_V = res["R_V"]
        if len(R_V) > 0:
            R_V_norm = R_V / (R_V[0] + 1e-20)
            axes[0].plot(lags, R_V_norm, color=col, lw=1.5,
                         label=f"ρ={res['rhoLP']}")
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xlabel("Lag h")
    axes[0].set_ylabel("Normalized autocorrelation R_V[h]/R_V[0]")
    axes[0].set_title("Autocorrelation of V-driven Impact Returns")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    # Cumulative sum showing zero-sum convergence
    for res, col in zip(all_res, colors):
        R_V = res["R_V"]
        if len(R_V) > 0:
            cumsum_R = np.cumsum(R_V)
            axes[1].plot(np.arange(len(cumsum_R)), cumsum_R, color=col,
                         lw=1.5, label=f"ρ={res['rhoLP']}")
    axes[1].axhline(0, color="k", lw=0.5, linestyle="--", label="Zero target")
    axes[1].set_xlabel("Lag h")
    axes[1].set_ylabel("Cumulative sum Σ R_V[0..h]")
    axes[1].set_title("Cumulative Autocorrelation Sum → 0")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Exp 6: Long-Run Mean Reversion Diagnostics", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def main() -> dict:
    print("\n=== Experiment 6: Distorted All-Pass Tails ===")

    a = MANIFEST["baseline_a"]
    ir_length = MANIFEST["ir_length"]
    U = compute_first_order_allpass_ir(a, ir_length)
    U_at_1 = eval_filter_at_z1(U)
    print(f"  Baseline all-pass a={a}, U(1)={U_at_1:.6f}")

    all_results = []
    for rhoLP in MANIFEST["rhoLP_grid"]:
        res = run_single_rhoLP(U, rhoLP, ir_length)
        all_results.append(res)

    # Verify bounds — use truncation-aware near_zero flags from analyze_distorted_allpass
    print("\n  Bound verification:")
    for res in all_results:
        norm_err = abs(res["norm_VU"] - res["theory_distortion"])
        v1_ok = res["V_at_1_near_zero"]
        w1_ok = res["W_at_1_near_zero"]
        print(f"    rhoLP={res['rhoLP']}: V(1)≈0:{v1_ok}, W(1)≈0:{w1_ok}, "
              f"norm_err={norm_err:.2e}")

    # Plots
    plot_norm_vs_rhoLP(
        all_results,
        os.path.join(RESULTS_DIR, "exp6_norm_vs_rhoLP.png"),
    )
    # Filter comparison for rhoLP=0.9
    for res in all_results:
        if abs(res["rhoLP"] - 0.9) < 1e-6:
            plot_filter_comparison(
                res,
                os.path.join(RESULTS_DIR, "exp6_filter_comparison_rho09.png"),
            )
    plot_autocorrelation(
        all_results,
        os.path.join(RESULTS_DIR, "exp6_autocorrelation.png"),
    )

    # Summary
    print("\n--- Exp 6 Summary ---")
    print(f"{'rhoLP':>7} {'V(1)~0':>8} {'W(1)~0':>8} {'norm_err':>12} "
          f"{'tau_c':>8} {'D/theory':>10}")
    for r in all_results:
        ratio = r["norm_VU"] / r["theory_distortion"] if r["theory_distortion"] > 1e-12 else 0
        print(f"{r['rhoLP']:>7.3f} {r['V_at_1_near_zero']:>8} {r['W_at_1_near_zero']:>8} "
              f"{abs(r['norm_VU']-r['theory_distortion']):>12.2e} "
              f"{r['tau_c']:>8.2f} {ratio:>10.4f}")

    final = {
        "experiment": "exp_6",
        "manifest": MANIFEST,
        "results": [
            {
                "rhoLP": r["rhoLP"],
                "V_at_1": float(r["V_at_1"]),
                "W_at_1": float(r["W_at_1"]),
                "V_at_1_near_zero": bool(r["V_at_1_near_zero"]),
                "W_at_1_near_zero": bool(r["W_at_1_near_zero"]),
                "norm_VU": float(r["norm_VU"]),
                "norm_WU": float(r["norm_WU"]),
                "theory_distortion": float(r["theory_distortion"]),
                "norm_error": float(abs(r["norm_VU"] - r["theory_distortion"])),
                "tau_c": float(r["tau_c"]),
                "cum_var_V": float(r["cum_var_V"]),
                "theoretical_cum_var_scaling": float(r["theoretical_cum_var_scaling"]),
            }
            for r in all_results
        ],
    }
    return final


if __name__ == "__main__":
    main()
