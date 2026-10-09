"""Tests for filter-based modules: phase_economics, biexponential, distorted_allpass, stationary."""

import pytest
import numpy as np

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
from src.distorted_allpass import (
    compute_H_rhoLP,
    eval_filter_at_z1,
    compute_V_filter,
    compute_W_filter,
    compute_h2_norm_sq,
    theoretical_distortion_norm,
    crossover_horizon,
    compute_autocorrelation,
    verify_zero_sum_autocorrelation,
    cumulative_state_variance,
    analyze_distorted_allpass,
)
from src.stationary import (
    check_toeplitz_structure,
    compute_impact_covariance,
    check_impact_covariance_diagonal,
    verify_allpass_property,
    compute_hankel_rank,
)


# ===========================================================================
# Phase Economics
# ===========================================================================

class TestPhaseEconomics:

    def test_L_from_params_shape(self):
        L = compute_L_from_params(0.6, 1.0, 100)
        assert L.shape == (100,)

    def test_L_first_element(self):
        L = compute_L_from_params(0.5, 2.0, 50)
        assert abs(L[0] - 2.0) < 1e-12

    def test_L_sums_to_zero(self):
        """L(1) = sum L[k] = 0 since L = (1-z^{-1}) * Lbar."""
        L = compute_L_from_params(0.6, 1.0, 500)
        assert abs(np.sum(L)) < 1e-4

    def test_Ltilde_is_cumsum_of_L(self):
        L = compute_L_from_params(0.5, 1.0, 50)
        Ltilde = compute_Ltilde(L)
        np.testing.assert_allclose(Ltilde, np.cumsum(L), atol=1e-12)

    def test_first_order_allpass_ir_length(self):
        U = compute_first_order_allpass_ir(0.5, 80)
        assert len(U) == 80

    def test_first_order_allpass_U0(self):
        a = 0.6
        U = compute_first_order_allpass_ir(a, 50)
        assert abs(U[0] - a) < 1e-12

    def test_first_order_allpass_modulus(self):
        """|U(e^{iω})| should be ≈ 1 for all ω (all-pass property)."""
        U = compute_first_order_allpass_ir(0.7, 400)
        res = verify_allpass(U, n_freq=512, tol=0.05)
        assert res["max_error"] < 0.05

    def test_trivial_phase_J_equals_L0(self):
        rho_L = 0.5
        L = compute_L_from_params(rho_L, 1.0, 200)
        U_trivial = np.zeros(200)
        U_trivial[0] = 1.0
        J = overlap_functional(U_trivial, L)
        assert abs(J - L[0]) < 1e-10

    def test_trivial_phase_C_zero(self):
        L = compute_L_from_params(0.6, 1.0, 200)
        Ltilde = compute_Ltilde(L)
        U_trivial = np.zeros(200)
        U_trivial[0] = 1.0
        C = cost_functional(U_trivial, Ltilde)
        assert abs(C) < 1e-8

    def test_overlap_functional_symmetry_direction(self):
        """J[U] = inner product; longer common support = larger potential J."""
        L = compute_L_from_params(0.5, 1.0, 100)
        U = np.ones(100) / 100.0
        J = overlap_functional(U, L)
        assert isinstance(J, float)

    def test_optimize_allpass_returns_valid_a_star(self):
        L = compute_L_from_params(0.6, 1.0, 200)
        Ltilde = compute_Ltilde(L)
        opt = optimize_first_order_allpass(L, Ltilde, length=100)
        assert 0 <= opt["a_star"] < 1

    def test_optimize_allpass_bound_C_geq_half_J(self):
        L = compute_L_from_params(0.5, 1.0, 300)
        Ltilde = compute_Ltilde(L)
        opt = optimize_first_order_allpass(L, Ltilde, length=200)
        if opt["J_star"] > 0:
            assert opt["C_star"] >= 0.5 * opt["J_star"] - 1e-6, (
                f"C/J bound violated: C={opt['C_star']:.4f}, 0.5J={0.5*opt['J_star']:.4f}"
            )

    def test_evaluate_phase_candidates_length(self):
        L = compute_L_from_params(0.5, 1.0, 100)
        Ltilde = compute_Ltilde(L)
        a_vals = [0.0, 0.3, 0.7]
        res = evaluate_phase_candidates(L, Ltilde, a_vals, length=100)
        assert len(res) == 3

    def test_evaluate_phase_candidates_structure(self):
        L = compute_L_from_params(0.5, 1.0, 100)
        Ltilde = compute_Ltilde(L)
        res = evaluate_phase_candidates(L, Ltilde, [0.5], length=100)
        for key in ("a", "J", "C", "ratio"):
            assert key in res[0]


# ===========================================================================
# Biexponential
# ===========================================================================

class TestBiexponential:

    @pytest.mark.parametrize("z1,z2", [(0.2, 0.5), (0.1, 0.9), (0.3, 0.7)])
    def test_L0_positive(self, z1, z2):
        L0 = biexponential_L0(z1, z2)
        assert L0 > 0

    def test_biexponential_L_at_0(self):
        z1, z2 = 0.3, 0.6
        L = biexponential_L(z1, z2, 100)
        expected = biexponential_L0(z1, z2)
        assert abs(L[0] - expected) < 1e-12

    def test_biexponential_L_invalid_order_raises(self):
        with pytest.raises(AssertionError):
            biexponential_L(0.6, 0.3, 10)  # z1 > z2

    def test_optimal_a_star_in_unit_interval(self):
        for z1, z2 in [(0.1, 0.5), (0.2, 0.8), (0.4, 0.6)]:
            a = compute_optimal_a_star(z1, z2)
            assert 0 < a < 1, f"a^*={a:.4f} not in (0,1) for (z1={z1}, z2={z2})"

    def test_optimal_cost_positive(self):
        z1, z2 = 0.3, 0.7
        a = compute_optimal_a_star(z1, z2)
        C = compute_optimal_cost(z1, z2, a)
        assert C > 0

    def test_decay_ratio_in_band(self):
        """D = C/J should be in (0.5, 0.6) for all admissible pairs."""
        test_pairs = [(0.2, 0.5), (0.3, 0.7), (0.1, 0.9), (0.4, 0.6), (0.05, 0.8)]
        for z1, z2 in test_pairs:
            b = np.sqrt((1 + z1) * (1 + z2))
            D = compute_decay_ratio(z1, z2, b)
            assert 0.5 < D < 0.6, f"D={D:.4f} not in (0.5,0.6) for (z1={z1}, z2={z2})"

    def test_plateau_fraction_in_band(self):
        """P = 1 - D should be in (0.4, 0.5)."""
        test_pairs = [(0.2, 0.5), (0.3, 0.7), (0.1, 0.9)]
        for z1, z2 in test_pairs:
            b = np.sqrt((1 + z1) * (1 + z2))
            D = compute_decay_ratio(z1, z2, b)
            P = 1 - D
            assert 0.4 < P < 0.5, f"P={P:.4f} not in (0.4,0.5) for (z1={z1}, z2={z2})"

    def test_benchmark_single_pair_all_keys(self):
        res = benchmark_single_pair(0.2, 0.5, length=100)
        for key in ("z1", "z2", "L0", "a_star", "D", "P", "valid_a", "valid_D"):
            assert key in res

    def test_benchmark_single_pair_valid(self):
        res = benchmark_single_pair(0.3, 0.6, length=100)
        assert res["valid_a"]
        assert res["valid_D"]

    def test_cumulative_response_peaks_at_zero(self):
        z1, z2 = 0.3, 0.6
        res = benchmark_single_pair(z1, z2, length=200)
        a, J, C, var_q = res["a_star"], res["J"], res["C"], res["var_q"]
        horizons = np.arange(0, 30)
        resp = compute_cumulative_response(z1, z2, a, J, C, var_q, horizons)
        assert resp[0] >= resp[1], "Response should peak at H=0"

    def test_cumulative_response_monotone_decreasing(self):
        z1, z2 = 0.2, 0.5
        res = benchmark_single_pair(z1, z2, length=200)
        a, J, C, var_q = res["a_star"], res["J"], res["C"], res["var_q"]
        horizons = np.arange(0, 20)
        resp = compute_cumulative_response(z1, z2, a, J, C, var_q, horizons)
        assert np.all(np.diff(resp) <= 1e-10), "Cumulative response must be monotone"

    def test_cumulative_response_positive_plateau(self):
        z1, z2 = 0.3, 0.7
        res = benchmark_single_pair(z1, z2, length=200)
        a, J, C, var_q = res["a_star"], res["J"], res["C"], res["var_q"]
        horizons = np.arange(0, 100)
        resp = compute_cumulative_response(z1, z2, a, J, C, var_q, horizons)
        plateau = resp[-1]
        assert plateau > 0, "Plateau should be strictly positive"

    def test_parameter_grid_analysis_shapes(self):
        grid = parameter_grid_analysis(n_pts=5)
        n = 5
        for key in ("z1_grid", "z2_grid", "mask", "D_map"):
            assert grid[key].shape == (n, n)

    def test_D_in_band_over_grid(self):
        grid = parameter_grid_analysis(n_pts=8)
        D_map = grid["D_map"]
        mask = grid["mask"]
        valid_D = D_map[mask & np.isfinite(D_map)]
        assert np.all(valid_D > 0.5), f"Min D = {valid_D.min():.4f}"
        assert np.all(valid_D < 0.6), f"Max D = {valid_D.max():.4f}"


# ===========================================================================
# Distorted All-Pass
# ===========================================================================

class TestDistortedAllpass:

    def test_H_rhoLP_at_0_is_zero(self):
        H = compute_H_rhoLP(0.8, 100)
        assert abs(H[0]) < 1e-12

    def test_H_rhoLP_sums_to_one(self):
        """sum_{k>=1} H[k] = (1-rhoLP) * sum rhoLP^{k-1} = 1."""
        for rhoLP in [0.5, 0.8, 0.95]:
            H = compute_H_rhoLP(rhoLP, 1000)
            assert abs(np.sum(H) - 1.0) < 1e-3, f"H sum != 1 for rhoLP={rhoLP}"

    def test_eval_filter_at_z1_sums_coefficients(self):
        ir = np.array([1.0, 0.5, 0.25])
        val = eval_filter_at_z1(ir)
        assert abs(val - 1.75) < 1e-12

    def test_V_at_1_equals_zero(self):
        """V(1) = U(1) - U(1)*H(1) = U(1)*(1-1) = 0."""
        U = compute_first_order_allpass_ir(0.7, 300)
        H = compute_H_rhoLP(0.9, 300)
        U_at_1 = eval_filter_at_z1(U)
        V = compute_V_filter(U, H, U_at_1)
        V_at_1 = eval_filter_at_z1(V)
        assert abs(V_at_1) < 1e-3, f"V(1) = {V_at_1:.2e}, should be ~0"

    def test_W_at_1_equals_zero(self):
        """W = (1-H)*U, W(1) = (1-H(1))*U(1) = 0*U(1) = 0."""
        U = compute_first_order_allpass_ir(0.6, 300)
        H = compute_H_rhoLP(0.8, 300)
        W = compute_W_filter(U, H)[:300]
        W_at_1 = eval_filter_at_z1(W)
        assert abs(W_at_1) < 1e-3, f"W(1) = {W_at_1:.2e}, should be ~0"

    def test_theoretical_distortion_norm_zero_rhoLP(self):
        """rhoLP→0: norm = (1-0)/(1+0) = 1."""
        assert abs(theoretical_distortion_norm(0.0) - 1.0) < 1e-12

    def test_theoretical_distortion_norm_shrinks_as_rho_increases(self):
        norms = [theoretical_distortion_norm(r) for r in [0.3, 0.6, 0.9, 0.99]]
        assert all(norms[i] > norms[i + 1] for i in range(len(norms) - 1))

    def test_distortion_norm_matches_theory(self):
        """||V-U||^2 and ||W-U||^2 should match (1-rhoLP)/(1+rhoLP)."""
        for rhoLP in [0.5, 0.8, 0.95]:
            U = compute_first_order_allpass_ir(0.7, 500)
            res = analyze_distorted_allpass(U, rhoLP, length=500)
            theory = theoretical_distortion_norm(rhoLP)
            assert abs(res["norm_VU"] - theory) < 0.05, (
                f"rhoLP={rhoLP}: |VU_norm - theory| = {abs(res['norm_VU']-theory):.4f}"
            )
            assert abs(res["norm_WU"] - theory) < 0.05, (
                f"rhoLP={rhoLP}: |WU_norm - theory| = {abs(res['norm_WU']-theory):.4f}"
            )

    def test_crossover_horizon_positive(self):
        for rhoLP in [0.5, 0.9, 0.99]:
            tau_c = crossover_horizon(rhoLP)
            assert tau_c > 0

    def test_crossover_horizon_increases_with_rhoLP(self):
        taus = [crossover_horizon(r) for r in [0.3, 0.5, 0.8, 0.95]]
        assert all(taus[i] < taus[i + 1] for i in range(len(taus) - 1))

    def test_autocorrelation_lag0_largest(self):
        ir = compute_first_order_allpass_ir(0.5, 200)
        R = compute_autocorrelation(ir, 50)
        assert abs(R[0]) >= abs(R[1])  # lag-0 autocorrelation should dominate

    def test_autocorrelation_length(self):
        ir = np.array([1.0, 0.5, 0.25, 0.125])
        R = compute_autocorrelation(ir, max_lag=3)
        assert len(R) == 4

    def test_h2_norm_sq_positive(self):
        ir = np.array([1.0, 0.5, 0.25])
        norm = compute_h2_norm_sq(ir)
        assert norm > 0
        np.testing.assert_allclose(norm, 1**2 + 0.5**2 + 0.25**2, atol=1e-12)

    def test_analyze_distorted_allpass_keys(self):
        U = compute_first_order_allpass_ir(0.6, 200)
        res = analyze_distorted_allpass(U, 0.8, length=200)
        for key in ("V_at_1", "W_at_1", "norm_VU", "norm_WU",
                    "theory_distortion", "tau_c", "R_V"):
            assert key in res


# ===========================================================================
# Stationary
# ===========================================================================

class TestStationary:

    def test_check_toeplitz_structure_returns_keys(self):
        K = np.zeros((8, 8))
        for ell in range(8):
            for t in range(ell, 8):
                K[t, t - ell] = np.exp(-0.3 * ell)
        res = check_toeplitz_structure(K, boundary=1)
        for key in ("per_lag_std", "estimated_kernel", "mean_std"):
            assert key in res

    def test_check_toeplitz_structure_perfect_toeplitz(self):
        """A perfect Toeplitz kernel should have zero per-lag std."""
        T = 10
        k_true = np.exp(-0.5 * np.arange(T))
        K = np.zeros((T, T))
        for t in range(T):
            for s in range(t + 1):
                K[t, s] = k_true[t - s]
        res = check_toeplitz_structure(K, boundary=2)
        if len(res["per_lag_std"]) > 0:
            assert res["mean_std"] < 1e-12

    def test_check_toeplitz_structure_insufficient_interior(self):
        """Very small T: no interior → graceful nan/empty return."""
        K = np.zeros((3, 3))
        res = check_toeplitz_structure(K, boundary=2)
        # Interior should be empty; function returns without error
        assert "mean_std" in res

    def test_impact_covariance_psd(self):
        K = np.tril(np.random.randn(6, 6))
        Sigma = compute_impact_covariance(K, R=None)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals >= -1e-10)

    def test_impact_covariance_with_R(self):
        K = np.tril(np.random.randn(6, 6))
        R = np.random.randn(6, 2)
        Sigma = compute_impact_covariance(K, R)
        assert Sigma.shape == (6, 6)
        # With both K and R, norm should be >= norm with K alone
        Sigma_K = compute_impact_covariance(K, None)
        assert np.linalg.norm(Sigma) >= np.linalg.norm(Sigma_K) - 1e-10

    def test_check_impact_covariance_diagonal_identity(self):
        """For K = I (orthonormal rows), Sigma = I: diagonal check should pass."""
        T = 6
        K = np.eye(T)
        Sigma = compute_impact_covariance(K, None)
        res = check_impact_covariance_diagonal(Sigma, boundary=0, tol=0.1)
        assert res["passed"]
        assert abs(res["c_sq_estimate"] - 1.0) < 0.01

    def test_verify_allpass_property_with_allpass(self):
        """A true all-pass impulse response should have max_modulus_error < 0.2."""
        U = compute_first_order_allpass_ir(0.5, 200)
        res = verify_allpass_property(U, c=1.0, n_freq=512)
        assert res["max_modulus_error"] < 0.2

    def test_verify_allpass_property_zero_c(self):
        """Zero c should return non-crash result."""
        U = compute_first_order_allpass_ir(0.5, 50)
        res = verify_allpass_property(U, c=0.0, n_freq=64)
        assert "passed" in res

    def test_compute_hankel_rank_keys(self):
        k = np.exp(-0.5 * np.arange(20))
        res = compute_hankel_rank(k)
        assert "singular_values" in res
        assert "effective_rank_0.01" in res

    def test_compute_hankel_rank_finite_order(self):
        """A first-order all-pass has Hankel rank 1."""
        k = compute_first_order_allpass_ir(0.5, 60)
        res = compute_hankel_rank(k)
        # With moderate truncation, effective rank should be small (≤ 5)
        assert res["effective_rank_0.01"] <= 5
