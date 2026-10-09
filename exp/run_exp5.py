"""Experiment 5: Closed-Form Biexponential Benchmark — Optimal All-Pass Phase and 50-60% Decay.

Replicates the biexponential benchmark:
  L[t] = (1-z1)*z1^t - (1-z2)*z2^t  for 0 < z1 < z2 < 1.

Verifies:
  - Closed-form a^* in (0, 1).
  - Decay ratio D = C/J in (0.5, 0.6) for all admissible pairs.
  - Plateau fraction P = 1 - D in (0.4, 0.5).
  - Cumulative conditional response peaks at H=0 and declines monotonically.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.biexponential import (
    biexponential_L,
    biexponential_L0,
    compute_optimal_a_star,
    compute_optimal_cost,
    compute_decay_ratio,
    benchmark_single_pair,
    compute_cumulative_response,
    parameter_grid_analysis,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MANIFEST = {
    "n_pts_grid": 20,
    "selected_pairs": [
        (0.2, 0.5),
        (0.3, 0.7),
        (0.1, 0.9),
        (0.4, 0.6),
    ],
    "kernel_length": 300,
    "horizon_range": 50,
    "description": "Biexponential benchmark with closed-form first-order all-pass optimizer",
}


def run_selected_pairs(pairs: list) -> list:
    """Run the benchmark for selected (z1, z2) pairs and print results."""
    print("\n  Selected pair analysis:")
    results = []
    for z1, z2 in pairs:
        res = benchmark_single_pair(z1, z2, length=MANIFEST["kernel_length"])
        print(f"    (z1={z1}, z2={z2}): a^*={res['a_star']:.4f}, "
              f"D={res['D']:.4f}, P={res['P']:.4f}, "
              f"valid_a={res['valid_a']}, valid_D={res['valid_D']}")
        assert res["valid_a"], f"a^* not in (0,1): {res['a_star']}"
        assert res["valid_D"], f"D not in (0.5,0.6): {res['D']}"
        results.append(res)
    return results


def plot_cumulative_responses(selected_results: list, save_path: str) -> None:
    """Plot cumulative conditional response curves for selected pairs."""
    horizons = np.arange(0, MANIFEST["horizon_range"])
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(selected_results)))

    for res, col in zip(selected_results, colors):
        z1, z2 = res["z1"], res["z2"]
        a_star, J, C, var_q = res["a_star"], res["J"], res["C"], res["var_q"]
        if var_q < 1e-12 or J is None or C is None:
            continue
        resp = compute_cumulative_response(z1, z2, a_star, J, C, var_q, horizons)
        plateau = (J - C) / var_q
        ax.plot(horizons, resp, color=col, lw=2,
                label=f"(z1={z1}, z2={z2}): D={res['D']:.3f}, P={res['P']:.3f}")
        ax.axhline(plateau, color=col, linestyle=":", alpha=0.6)

    ax.set_xlabel("Cumulative horizon H")
    ax.set_ylabel("Normalized cumulative response")
    ax.set_title("Exp 5: Biexponential Cumulative Conditional Impact Response")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def plot_grid_heatmaps(grid_res: dict, save_path: str) -> None:
    """Plot heatmaps of D and P over the (z1, z2) grid."""
    z1g = grid_res["z1_grid"]
    z2g = grid_res["z2_grid"]
    D_map = grid_res["D_map"]
    P_map = grid_res["P_map"]
    a_map = grid_res["a_star_map"]
    mask = grid_res["mask"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    n_pts = z1g.shape[0]

    for ax, data, title, vmin, vmax, cmap in [
        (axes[0], a_map, "Optimal a^*", 0, 1, "plasma"),
        (axes[1], D_map, "Decay ratio D = C/J", 0.45, 0.65, "coolwarm"),
        (axes[2], P_map, "Plateau fraction P = 1-D", 0.35, 0.55, "RdYlGn"),
    ]:
        data_masked = np.where(mask, data, np.nan)
        im = ax.imshow(data_masked, origin="lower", aspect="auto",
                       vmin=vmin, vmax=vmax, cmap=cmap,
                       extent=[0.05, 0.95, 0.05, 0.95])
        plt.colorbar(im, ax=ax)
        ax.set_xlabel("z1")
        ax.set_ylabel("z2")
        ax.set_title(title)
        # Annotation: draw D=0.5 and D=0.6 contours
        if "D" in title or "P" in title:
            z_vals = np.linspace(0.05, 0.95, n_pts)
            ax.contour(z_vals, z_vals, data_masked,
                       levels=[0.5, 0.6] if "D" in title else [0.4, 0.5],
                       colors=["white"], linewidths=1.5)

    plt.suptitle("Exp 5: Biexponential Benchmark Parameter Grid", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save_path}")


def verify_bounds_over_grid(grid_res: dict) -> dict:
    """Verify that 0.5 < D < 0.6 for all valid (z1,z2) pairs in the grid."""
    D_map = grid_res["D_map"]
    mask = grid_res["mask"]
    valid_D = D_map[mask]
    valid_D = valid_D[~np.isnan(valid_D)]
    D_min = float(np.min(valid_D))
    D_max = float(np.max(valid_D))
    all_in_band = bool(np.all(valid_D > 0.5) and np.all(valid_D < 0.6))
    print(f"  Grid D range: [{D_min:.4f}, {D_max:.4f}], all in (0.5, 0.6): {all_in_band}")
    return {"D_min": D_min, "D_max": D_max, "all_D_in_band": all_in_band}


def main() -> dict:
    print("\n=== Experiment 5: Closed-Form Biexponential Benchmark ===")

    # Selected pairs
    selected_results = run_selected_pairs(MANIFEST["selected_pairs"])

    # Grid analysis
    print("\n  Running parameter grid analysis...")
    grid_res = parameter_grid_analysis(n_pts=MANIFEST["n_pts_grid"])
    grid_bounds = verify_bounds_over_grid(grid_res)

    # Plots
    plot_cumulative_responses(
        selected_results,
        os.path.join(RESULTS_DIR, "exp5_cumulative_responses.png"),
    )
    plot_grid_heatmaps(
        grid_res,
        os.path.join(RESULTS_DIR, "exp5_grid_heatmaps.png"),
    )

    # Summary table
    print("\n--- Exp 5 Summary ---")
    print(f"{'z1':>6} {'z2':>6} {'L0':>7} {'a*':>7} {'D':>7} {'P':>7} "
          f"{'D in (0.5,0.6)':>16}")
    for r in selected_results:
        print(f"{r['z1']:>6.2f} {r['z2']:>6.2f} {r['L0']:>7.4f} "
              f"{r['a_star']:>7.4f} {r['D']:>7.4f} {r['P']:>7.4f} "
              f"{r['valid_D']:>16}")

    final = {
        "experiment": "exp_5",
        "manifest": MANIFEST,
        "selected_pairs": [
            {k: v for k, v in r.items() if k not in ("var_q",)}
            for r in selected_results
        ],
        "grid_bounds": grid_bounds,
    }
    return final


if __name__ == "__main__":
    main()
