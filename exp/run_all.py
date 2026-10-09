"""Master runner: executes all six experiments and saves aggregated results to RESULTS.md."""

import os
import sys
import json
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exp.run_exp1 import main as run_exp1
from exp.run_exp2 import main as run_exp2
from exp.run_exp3 import main as run_exp3
from exp.run_exp4 import main as run_exp4
from exp.run_exp5 import main as run_exp5
from exp.run_exp6 import main as run_exp6

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_with_timing(label: str, runner):
    """Execute one experiment with timing and error handling."""
    print(f"\n{'#'*70}")
    print(f"# Running {label}")
    print(f"{'#'*70}")
    t0 = time.time()
    try:
        result = runner()
        elapsed = time.time() - t0
        print(f"\n  [{label}] completed in {elapsed:.1f}s")
        return result, elapsed, None
    except Exception as e:
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        print(f"\n  [{label}] FAILED after {elapsed:.1f}s: {e}")
        print(tb)
        return None, elapsed, str(e)


def serialize(obj):
    """JSON-safe serializer for numpy types."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Not serializable: {type(obj)}")


def build_results_md(all_results: dict) -> str:
    """Build RESULTS.md content from all experiment results."""
    lines = [
        "# Experiment Results: Finite-Window Cyclic Arbitrage Dynamics\n",
        "All experiments use coefficient-space linear algebra (no Monte Carlo).\n",
    ]

    # Exp 1
    e1 = all_results.get("exp_1")
    lines.append("## Experiment 1: Finite-Window Cyclic Arbitrage Dynamics\n")
    if e1 and "configurations" in e1:
        lines.append("| Config | Monotone | Descent err | Sq-sum | Whiteness | Orthog |")
        lines.append("|--------|----------|-------------|--------|-----------|--------|")
        for cfg in e1["configurations"]:
            ap = cfg.get("accumulation_points", {}).get(0, {})
            lines.append(
                f"| {cfg['label']} | {cfg['norm_Z_monotone']} "
                f"| {cfg['max_pointwise_descent_error']:.2e} "
                f"| {cfg['square_summability_satisfied']} "
                f"| {ap.get('whiteness_max_off_diag', 'N/A'):.2e} "
                f"| {ap.get('orthogonality_passed', 'N/A')} |"
            )
        lines.append("")

    # Exp 2
    e2 = all_results.get("exp_2")
    lines.append("## Experiment 2: Aggregate Informational Completeness\n")
    if e2:
        lines.append("### Complete Information (M=N)\n")
        lines.append("| Config | H=I | j* y-free | Impact cov off-diag |")
        lines.append("|--------|-----|-----------|---------------------|")
        for r in e2.get("complete_information", []):
            lines.append(
                f"| {r['label']} | {r['H_equals_I_all']} | {r['impact_y_free']} "
                f"| {r['impact_cov_max_off_diag']:.2e} |"
            )
        lines.append("")
        lines.append("### Incomplete Information (M>N)\n")
        lines.append("| Config | H=I | j* y-free |")
        lines.append("|--------|-----|-----------|")
        for r in e2.get("incomplete_information", []):
            lines.append(f"| {r['label']} | {r['H_equals_I_all']} | {r['impact_y_free']} |")
        lines.append("")
        lines.append("### Scaling Study\n")
        lines.append("| N | Info share (theory 1/N) | Info share (actual) | H=I |")
        lines.append("|---|------------------------|---------------------|-----|")
        for r in e2.get("scaling_study", []):
            lines.append(
                f"| {r['N']} | {1/r['N']:.4f} | {r['info_share_per_agent']:.4f} "
                f"| {r['H_equals_I_all']} |"
            )
        lines.append("")

    # Exp 3
    e3 = all_results.get("exp_3")
    lines.append("## Experiment 3: Stationary-Limit Approximation\n")
    if e3:
        lines.append("| T | Toeplitz std | Cov off-diag | All-pass err | Hankel rank |")
        lines.append("|---|-------------|--------------|--------------|-------------|")
        for r in e3.get("horizon_results", []):
            tp = r.get("toeplitz_mean_std", None)
            ap = r.get("allpass_max_modulus_error", None)
            tp_s = f"{tp:.4f}" if tp is not None else "N/A"
            ap_s = f"{ap:.4f}" if ap is not None else "N/A"
            lines.append(
                f"| {r['T']} | {tp_s} "
                f"| {r['impact_cov_max_off_diag']:.4f} "
                f"| {ap_s} "
                f"| {r['hankel_eff_rank_001']} |"
            )
        lines.append("")

    # Exp 4
    e4 = all_results.get("exp_4")
    lines.append("## Experiment 4: Phase Economics\n")
    if e4:
        lines.append("| rho_L | C[I]≈0 | a* | J* | C* | C/J | C≥0.5J | J≥L0 |")
        lines.append("|-------|--------|----|----|----|----|--------|------|")
        for r in e4.get("results", []):
            lines.append(
                f"| {r['rho_L']:.2f} | {r['C_trivial_near_zero']} "
                f"| {r['a_star']:.4f} | {r['J_star']:.4f} | {r['C_star']:.4f} "
                f"| {r['ratio_C_over_J']:.4f} | {r['bound_C_geq_half_J']} "
                f"| {r['bound_J_geq_L0']} |"
            )
        lines.append("")

    # Exp 5
    e5 = all_results.get("exp_5")
    lines.append("## Experiment 5: Biexponential Benchmark\n")
    if e5:
        lines.append("| (z1,z2) | a* | D | P | D in (0.5,0.6) |")
        lines.append("|---------|----|----|---|----------------|")
        for r in e5.get("selected_pairs", []):
            lines.append(
                f"| ({r['z1']},{r['z2']}) | {r['a_star']:.4f} | {r['D']:.4f} "
                f"| {r['P']:.4f} | {r['valid_D']} |"
            )
        gb = e5.get("grid_bounds", {})
        lines.append(f"\n**Grid D range:** [{gb.get('D_min',0):.4f}, "
                     f"{gb.get('D_max',0):.4f}], "
                     f"all in (0.5,0.6): {gb.get('all_D_in_band', False)}\n")

    # Exp 6
    e6 = all_results.get("exp_6")
    lines.append("## Experiment 6: Distorted All-Pass Tails\n")
    if e6:
        lines.append("| rhoLP | V(1)≈0 | W(1)≈0 | norm error | tau_c |")
        lines.append("|-------|--------|--------|------------|-------|")
        for r in e6.get("results", []):
            lines.append(
                f"| {r['rhoLP']:.3f} | {r['V_at_1_near_zero']} "
                f"| {r['W_at_1_near_zero']} | {r['norm_error']:.2e} "
                f"| {r['tau_c']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main():
    experiments = [
        ("exp_1", run_exp1),
        ("exp_2", run_exp2),
        ("exp_3", run_exp3),
        ("exp_4", run_exp4),
        ("exp_5", run_exp5),
        ("exp_6", run_exp6),
    ]

    all_results = {}
    timings = {}
    errors = {}

    for key, runner in experiments:
        result, elapsed, err = run_with_timing(key, runner)
        all_results[key] = result
        timings[key] = elapsed
        if err:
            errors[key] = err

    # Save JSON
    json_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=serialize)
    print(f"\n[saved] {json_path}")

    # Save RESULTS.md
    md_content = build_results_md(all_results)
    timing_lines = ["\n## Experiment Timings\n"]
    for k, t in timings.items():
        timing_lines.append(f"- {k}: {t:.1f}s")
    if errors:
        timing_lines.append("\n## Errors\n")
        for k, e in errors.items():
            timing_lines.append(f"- {k}: {e[:200]}")
    md_content += "\n".join(timing_lines)

    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(md_path, "w") as f:
        f.write(md_content)
    print(f"[saved] {md_path}")

    print("\n=== All experiments complete ===")
    if errors:
        print(f"Errors in: {list(errors.keys())}")
    return all_results


if __name__ == "__main__":
    main()
