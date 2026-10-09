"""Experiment 4: Phase Economics — Positive Cost of Overlap-Maximizing All-Pass Impact.

Evaluates J[U] and C[U] for the trivial phase U=I and a family of first-order all-pass
candidates U_a(z)=(a-z^{-1})/(1-a z^{-1}), verifying C[I]=0, finding the overlap
maximizer U^*, and checking C[U^*] >= 0.5*J[U^*] >= 0.5*L[0] > 0.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.phase_economics import (
    compute_L_from_params,
    compute_Ltilde,
    compute_first_order_allpass_ir,
    overlap_functional,
    cost_functional,
    verify_allpass,
    optimize_first_order_allpass,
    evaluate_phase_candidates,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MANIFEST = {
    "rho_L": 0.6,
    "filter_scale": 1.0,
    "filter_length": 300,
    "ir_length": 300,
    "a_grid_n": 100,
    "L_description": "First-difference of geometric AR(1) Lbar with rho_L=0.6",
}


def run_phase_analysis(rho_L: float, filter_scale: float = 1.0) -> dict:
    """Full phase-economics analysis for one L specification."""
    length = MANIFEST["filter_length"]
    ir_len = MANIFEST["ir_length"]

    L = compute_L_from_params(rho_L, filter_scale, length)
    Ltilde = compute_Ltilde(L)
    L0 = float(L[0])

    # Trivial phase benchmark: U = I (delta function)
    U_trivial = np.zeros(ir_len)
    U_trivial[0] = 1.0
    J_trivial = overlap_functional(U_trivial, L)
    C_trivial = cost_functional(U_trivial, Ltilde)

    print(f"\n  Trivial phase U=I: J={J_trivial:.6f}, C={C_trivial:.2e}, "
          f"L[0]={L0:.6f}")
    assert abs(J_trivial - L0) < 1e-10, "J[I] should equal L[0]"
    assert abs(C_trivial) < 1e-8, "C[I] should be 0"

    # Candidate family: first-order all-pass U_a for a in [0, 0.99]
    a_candidates = np.linspace(0, 0.99, MANIFEST["a_grid_n"])
    candidate_results = evaluate_phase_candidates(L, Ltilde, list(a_candidates), ir_len)

    # Find overlap maximizer
    opt = optimize_first_order_allpass(L, Ltilde, ir_len)
    a_star = opt["a_star"]
    J_star = opt["J_star"]
    C_star = opt["C_star"]
    ratio = opt["ratio_C_over_J"]

    print(f"  Optimal a^*={a_star:.6f}, J[U^*]={J_star:.6f}, "
          f"C[U^*]={C_star:.6f}, C/J={ratio:.6f}")
    print(f"  Bound check: C >= 0.5*J: {C_star >= 0.5 * J_star - 1e-8}")
    print(f"  Bound check: J >= L[0]: {J_star >= L0 - 1e-8}")

    # Verify all-pass property of U^*
    U_star_ir = compute_first_order_allpass_ir(a_star, ir_len)
    ap_check = verify_allpass(U_star_ir, n_freq=1024, tol=1e-3)

    return {
        "rho_L": rho_L, "filter_scale": filter_scale,
        "L0": L0,
        "J_trivial": float(J_trivial),
        "C_trivial": float(C_trivial),
        "C_trivial_near_zero": abs(C_trivial) < 1e-6,
        "a_star": float(a_star),
        "J_star": float(J_star),
        "C_star": float(C_star),
        "ratio_C_over_J": float(ratio),
        "bound_C_geq_half_J": bool(C_star >= 0.5 * J_star - 1e-6),
        "bound_J_geq_L0": bool(J_star >= L0 - 1e-6),
        "allpass_max_modulus_error": float(ap_check["max_error"]),
        "candidate_results": candidate_results,
        "L_coeffs": L.tolist()[:20],
        "opt_a_grid": a_candidates.tolist(),
        "opt_J_grid": opt["J_grid"].tolist(),
    }


def plot_phase_landscape(res: dict, save_path: str) -> None:
    """Plot J[U_a] and C[U_a] as functions of the all-pass parameter a."""
    cands = res["candidate_results"]
    a_vals = [c["a"] for c in cands]
    J_vals = [c["J"] for c in cands]
    C_vals = [c["C"] for c in cands]
    ratio_vals = [c["ratio"] if c["ratio"] is not None and not np.isnan(c["ratio"]) else 0
                  for c in cands]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].plot(a_vals, J_vals, "b-")
    axes[0].axvline(res["a_star"], color="r", linestyle="--", label=f"a^*={res['a_star']:.3f}")
    axes[0].axhline(res["L0"], color="g", linestyle=":", label=f"L[0]={res['L0']:.3f}")
    axes[0].set_xlabel("a")
    axes[0].set_ylabel("J[U_a]")
    axes[0].set_title("Overlap Functional J[U_a]")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(a_vals, C_vals, "r-")
    axes[1].axvline(res["a_star"], color="r", linestyle="--")
    axes[1].axhline(0, color="k", linestyle=":")
    axes[1].set_xlabel("a")
    axes[1].set_ylabel("C[U_a]")
    axes[1].set_title("Cost Functional C[U_a]")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(a_vals, ratio_vals, "m-")
    axes[2].axvline(res["a_star"], color="r", linestyle="--",
                    label=f"a^*: C/J={res['ratio_C_over_J']:.3f}")
    axes[2].axhline(0.5, color="g", linestyle=":", label="Bound 1/2")
    axes[2].set_xlabel("a")
    axes[2].set_ylabel("C[U_a] / J[U_a]")
    axes[2].set_title("Cost Ratio C/J vs Phase Parameter a")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f"Exp 4: Phase Economics (ρ_L={res['rho_L']})", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def main() -> dict:
    print("\n=== Experiment 4: Phase Economics ===")

    # Run for two L specifications
    results = []
    for rho_L in [0.5, 0.7]:
        res = run_phase_analysis(rho_L=rho_L, filter_scale=1.0)
        results.append(res)
        plot_phase_landscape(
            res,
            os.path.join(RESULTS_DIR, f"exp4_phase_landscape_rhoL{int(rho_L*10)}.png"),
        )

    # Print summary table
    print("\n--- Exp 4 Summary ---")
    print(f"{'rho_L':>8} {'L[0]':>8} {'C[I]~0':>8} {'a*':>8} {'J*':>8} {'C*':>8} "
          f"{'C/J':>8} {'C>=0.5J':>9} {'J>=L0':>7}")
    for r in results:
        print(f"{r['rho_L']:>8.2f} {r['L0']:>8.4f} {r['C_trivial_near_zero']:>8} "
              f"{r['a_star']:>8.4f} {r['J_star']:>8.4f} {r['C_star']:>8.4f} "
              f"{r['ratio_C_over_J']:>8.4f} {r['bound_C_geq_half_J']:>9} "
              f"{r['bound_J_geq_L0']:>7}")

    final = {
        "experiment": "exp_4",
        "manifest": MANIFEST,
        "results": [
            {k: v for k, v in r.items() if k not in ("candidate_results",
                                                       "L_coeffs", "opt_a_grid",
                                                       "opt_J_grid")}
            for r in results
        ],
    }
    return final


if __name__ == "__main__":
    main()
