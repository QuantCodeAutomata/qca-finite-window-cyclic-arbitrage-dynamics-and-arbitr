"""Tests for src/diagnostics.py: descent identities, covariance structure checks."""

import pytest
import numpy as np
from src.core_model import ModelParams, basis_size, build_initial_coefficients
from src.cyclic_arbitrage import (
    compute_weighted_markout,
    run_arbitrage_rounds,
    extract_accumulation_point,
)
from src.diagnostics import (
    check_descent_identity_pointwise,
    check_descent_identity_aggregate,
    check_square_summability,
    compute_covariance_matrix,
    check_whiteness,
    check_orthogonality_to_fundamentals,
    summarise_convergence,
)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def p2():
    return ModelParams(
        T=5, N=2, M=2, d_0=0,
        lambda_=2.0, lambda_prime=1.0,
        gamma=0.8, kappa=1.5, kappa_prime=0.8,
        sigma_y=[1.0, 1.0], rho_L=0.5,
    )


@pytest.fixture
def arb_result(p2):
    X0 = build_initial_coefficients(p2)
    return run_arbitrage_rounds(p2, num_rounds=30, initial_X=X0)


# ---------------------------------------------------------------------------
# Descent identity – pointwise
# ---------------------------------------------------------------------------

def test_pointwise_descent_all_rounds(arb_result, p2):
    Z_hist = arb_result["Z_history"]
    V_hist = arb_result["V_history"]
    gamma = p2.gamma
    for m in range(len(V_hist)):
        r = check_descent_identity_pointwise(Z_hist[m], Z_hist[m + 1], V_hist[m], gamma)
        assert r["max_error"] < 1e-8, f"Round {m}: max_error={r['max_error']:.2e}"


def test_pointwise_descent_per_t_shape(arb_result, p2):
    Z_hist = arb_result["Z_history"]
    V_hist = arb_result["V_history"]
    r = check_descent_identity_pointwise(Z_hist[0], Z_hist[1], V_hist[0], p2.gamma)
    assert r["per_t_error"].shape == (p2.T,)


def test_pointwise_descent_passed_flag(arb_result, p2):
    Z_hist = arb_result["Z_history"]
    V_hist = arb_result["V_history"]
    r = check_descent_identity_pointwise(Z_hist[0], Z_hist[1], V_hist[0], p2.gamma)
    assert r["passed"] == (r["max_error"] < 1e-8)


def test_pointwise_descent_when_V_zero(p2):
    """If V=0 (no update), Z_new = Z_old, identity is trivially satisfied."""
    B = basis_size(p2)
    Z = np.random.randn(p2.T, B)
    V = np.zeros_like(Z)
    r = check_descent_identity_pointwise(Z, Z, V, p2.gamma)
    assert r["max_error"] < 1e-12


# ---------------------------------------------------------------------------
# Descent identity – aggregate
# ---------------------------------------------------------------------------

def test_aggregate_descent_all_rounds(arb_result, p2):
    Z_hist = arb_result["Z_history"]
    gamma = p2.gamma
    for m in range(len(arb_result["V_history"])):
        r = check_descent_identity_aggregate(Z_hist[m], Z_hist[m + 1], gamma)
        assert r["error"] < 1e-8, f"Round {m}: error={r['error']:.2e}"


def test_aggregate_descent_lhs_rhs_keys(arb_result, p2):
    Z_hist = arb_result["Z_history"]
    r = check_descent_identity_aggregate(Z_hist[0], Z_hist[1], p2.gamma)
    for key in ("lhs", "rhs", "error", "passed"):
        assert key in r


def test_aggregate_descent_zero_step(p2):
    """No update: Z_new = Z_old gives error = 0."""
    B = basis_size(p2)
    Z = np.random.randn(p2.T, B)
    r = check_descent_identity_aggregate(Z, Z, p2.gamma)
    assert r["error"] < 1e-12


# ---------------------------------------------------------------------------
# Square summability
# ---------------------------------------------------------------------------

def test_square_summability_satisfied(arb_result):
    sq = check_square_summability(arb_result)
    assert sq["satisfied"]


def test_square_summability_bound_positive(arb_result):
    sq = check_square_summability(arb_result)
    assert sq["bound"] >= 0
    assert sq["sum_steps"] >= 0


def test_square_summability_keys(arb_result):
    sq = check_square_summability(arb_result)
    for key in ("sum_steps", "bound", "satisfied"):
        assert key in sq


# ---------------------------------------------------------------------------
# Covariance matrix
# ---------------------------------------------------------------------------

def test_covariance_matrix_shape(p2):
    B = basis_size(p2)
    X = np.random.randn(p2.T, B)
    C = compute_covariance_matrix(X)
    assert C.shape == (p2.T, p2.T)


def test_covariance_matrix_symmetric(p2):
    B = basis_size(p2)
    X = np.random.randn(p2.T, B)
    C = compute_covariance_matrix(X)
    np.testing.assert_allclose(C, C.T, atol=1e-12)


def test_covariance_matrix_psd(p2):
    """Covariance = X @ X^T is always PSD."""
    B = basis_size(p2)
    X = np.random.randn(p2.T, B)
    C = compute_covariance_matrix(X)
    eigvals = np.linalg.eigvalsh(C)
    assert np.all(eigvals >= -1e-10)


def test_covariance_identity_for_orthonormal_rows():
    """If rows of X are orthonormal, Cov = I."""
    T = 4
    X = np.eye(T, T + 2)  # orthonormal rows
    C = compute_covariance_matrix(X)
    np.testing.assert_allclose(C, np.eye(T), atol=1e-12)


# ---------------------------------------------------------------------------
# Whiteness check
# ---------------------------------------------------------------------------

def test_whiteness_diagonal_X(p2):
    """Diagonal-in-basis coefficient matrix gives diagonal covariance."""
    T = p2.T
    B = basis_size(p2)
    X = np.zeros((T, B))
    for t in range(T):
        X[t, t] = 1.0  # orthogonal rows
    res = check_whiteness(X, tol=1e-8)
    assert res["passed"]
    assert res["max_off_diagonal"] < 1e-12


def test_whiteness_non_diagonal(p2):
    """Non-diagonal coefficient matrix: off-diagonal covariance should be non-zero."""
    T = p2.T
    B = basis_size(p2)
    X = np.ones((T, B))  # all rows identical → big off-diagonal cov
    res = check_whiteness(X, tol=1e-8)
    assert not res["passed"]
    assert res["max_off_diagonal"] > 0.1


def test_whiteness_returns_cov_matrix(p2):
    B = basis_size(p2)
    X = np.random.randn(p2.T, B)
    res = check_whiteness(X)
    assert res["cov_matrix"].shape == (p2.T, p2.T)


# ---------------------------------------------------------------------------
# Orthogonality check
# ---------------------------------------------------------------------------

def test_orthogonality_check_returns_well_formed_result(p2):
    """orthogonality check should return well-structured dict at accumulation point."""
    X0 = build_initial_coefficients(p2)
    result = run_arbitrage_rounds(p2, num_rounds=40, initial_X=X0)
    X_star, _ = extract_accumulation_point(result, residue=0)
    res = check_orthogonality_to_fundamentals(X_star, p2)
    # Verify the result is well-formed with numeric values
    assert np.isfinite(res["max_cov"])
    assert isinstance(res["num_violations"], int)
    assert isinstance(res["passed"], bool)


def test_orthogonality_no_lag_means_no_violation():
    """T=1 means no tau < t exists, so there can be no violations."""
    p = ModelParams(T=1, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)
    X = build_initial_coefficients(p)
    res = check_orthogonality_to_fundamentals(X, p)
    assert res["num_violations"] == 0
    assert res["passed"]


def test_orthogonality_result_keys(p2):
    X0 = build_initial_coefficients(p2)
    result = run_arbitrage_rounds(p2, num_rounds=5, initial_X=X0)
    X_star, _ = extract_accumulation_point(result, residue=0)
    res = check_orthogonality_to_fundamentals(X_star, p2)
    for key in ("num_violations", "max_cov", "passed", "violations"):
        assert key in res


# ---------------------------------------------------------------------------
# Summarise convergence
# ---------------------------------------------------------------------------

def test_summarise_convergence_keys(arb_result):
    summary = summarise_convergence(arb_result)
    for key in ("descent_errors_pointwise", "descent_errors_aggregate",
                "norm_Z_sequence", "square_summability"):
        assert key in summary


def test_summarise_convergence_length(arb_result):
    summary = summarise_convergence(arb_result)
    n = len(arb_result["V_history"])
    assert len(summary["descent_errors_pointwise"]) == n
    assert len(summary["descent_errors_aggregate"]) == n
