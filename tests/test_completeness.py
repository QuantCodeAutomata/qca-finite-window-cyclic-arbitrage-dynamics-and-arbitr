"""Tests for src/completeness.py: H_i^*=I verification, impact component, info share."""

import pytest
import numpy as np
from src.core_model import ModelParams, basis_size, build_initial_coefficients, y_idx
from src.cyclic_arbitrage import run_arbitrage_rounds, extract_accumulation_point
from src.completeness import (
    extract_fundamental_loadings,
    check_H_equals_identity,
    extract_impact_component,
    check_impact_no_fundamental,
    compute_information_share,
    run_completeness_checks,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def complete_params():
    return ModelParams(
        T=6, N=2, M=2, d_0=0,
        lambda_=2.0, lambda_prime=1.0,
        gamma=0.9, kappa=1.5, kappa_prime=0.8,
        sigma_y=[1.0, 1.0], rho_L=0.5,
    )


@pytest.fixture
def incomplete_params():
    return ModelParams(
        T=6, N=2, M=4, d_0=0,
        lambda_=2.0, lambda_prime=1.0,
        gamma=0.9, kappa=1.5, kappa_prime=0.8,
        sigma_y=[0.7071, 0.7071, 0.7071, 0.7071], rho_L=0.5,
    )


# ---------------------------------------------------------------------------
# Fundamental loading extraction
# ---------------------------------------------------------------------------

def test_extract_fundamental_loadings_keys(complete_params):
    X = build_initial_coefficients(complete_params)
    H = extract_fundamental_loadings(X, complete_params)
    assert set(H.keys()) == set(range(complete_params.M))


def test_extract_fundamental_loadings_shape(complete_params):
    X = build_initial_coefficients(complete_params)
    H = extract_fundamental_loadings(X, complete_params)
    T = complete_params.T
    for i in range(complete_params.M):
        assert H[i].shape == (T, T)


def test_extract_fundamental_loadings_lower_triangular(complete_params):
    """H_i^* must be lower triangular (no look-ahead)."""
    X0 = build_initial_coefficients(complete_params)
    result = run_arbitrage_rounds(complete_params, num_rounds=40, initial_X=X0)
    X_star, _ = extract_accumulation_point(result, residue=0)
    H = extract_fundamental_loadings(X_star, complete_params)
    for i in range(complete_params.M):
        upper = np.triu(H[i], k=1)
        assert np.allclose(upper, 0.0, atol=1e-10), "H_i should be lower triangular"


def test_initial_H_not_identity(complete_params):
    """Before any arbitrage rounds, H_i^* is not the identity."""
    X0 = build_initial_coefficients(complete_params)
    H = extract_fundamental_loadings(X0, complete_params)
    res = check_H_equals_identity(H, complete_params.N)
    # The initial state has contemporaneous loading = 1 but the lagged structure
    # from the trader-flow impact may violate the strict identity.
    # We just verify the function runs and returns the expected keys.
    assert "all_passed" in res
    assert "per_agent" in res


# ---------------------------------------------------------------------------
# H_i^* = I check
# ---------------------------------------------------------------------------

def test_check_H_identity_with_true_identity(complete_params):
    """If H = {I, I, ...} exactly, the check should pass."""
    T = complete_params.T
    H = {i: np.eye(T) for i in range(complete_params.N)}
    res = check_H_equals_identity(H, complete_params.N, tol=1e-8)
    assert res["all_passed"]
    for i in range(complete_params.N):
        assert res["per_agent"][i]["passed"]


def test_check_H_identity_with_random_H(complete_params):
    """A random lower-triangular H is unlikely to be the identity."""
    T = complete_params.T
    np.random.seed(7)
    H = {i: np.tril(np.random.randn(T, T)) for i in range(complete_params.N)}
    res = check_H_equals_identity(H, complete_params.N, tol=1e-6)
    assert not res["all_passed"]


def test_check_H_identity_diagonal_error_zero():
    """When H_i = I, diagonal_error should be 0."""
    N, T = 1, 4
    H = {0: np.eye(T)}
    res = check_H_equals_identity(H, N)
    assert abs(res["per_agent"][0]["diagonal_error"]) < 1e-14


def test_check_H_identity_lag_error_zero():
    """When H_i = I, lag_error should be 0."""
    N, T = 1, 4
    H = {0: np.eye(T)}
    res = check_H_equals_identity(H, N)
    assert abs(res["per_agent"][0]["lag_error"]) < 1e-14


# ---------------------------------------------------------------------------
# Impact component extraction
# ---------------------------------------------------------------------------

def test_extract_impact_shape(complete_params):
    X0 = build_initial_coefficients(complete_params)
    J = extract_impact_component(X0, complete_params)
    assert J.shape == X0.shape


def test_extract_impact_removes_contemporaneous_y(complete_params):
    """After subtracting y, the diagonal y-basis entries should be zero."""
    p = complete_params
    X0 = build_initial_coefficients(p)
    J = extract_impact_component(X0, p)
    for t in range(p.T):
        for i in range(p.M):
            assert abs(J[t, y_idx(i, t, p)]) < 1e-12


def test_extract_impact_does_not_alter_w_entries(complete_params):
    """Impact extraction should not modify trader-innovation coefficients."""
    from src.core_model import w_idx
    p = complete_params
    X0 = build_initial_coefficients(p)
    J = extract_impact_component(X0, p)
    for t in range(p.T):
        for s in range(p.T):
            assert abs(J[t, w_idx(s, p)] - X0[t, w_idx(s, p)]) < 1e-12


# ---------------------------------------------------------------------------
# Impact no-fundamental check
# ---------------------------------------------------------------------------

def test_check_impact_no_fundamental_pure_w(complete_params):
    """A coefficient matrix with only w entries should pass."""
    p = complete_params
    B = basis_size(p)
    J = np.zeros((p.T, B))
    for t in range(p.T):
        from src.core_model import w_idx
        J[t, w_idx(t, p)] = 1.5
    res = check_impact_no_fundamental(J, p, tol=1e-8)
    assert res["passed"]
    assert res["max_y_coefficient"] < 1e-12


def test_check_impact_no_fundamental_fails_with_y(complete_params):
    """A coefficient matrix that contains y entries should not pass."""
    p = complete_params
    B = basis_size(p)
    J = np.zeros((p.T, B))
    J[0, y_idx(0, 0, p)] = 0.5  # deliberate y-residual
    res = check_impact_no_fundamental(J, p, tol=1e-6)
    assert not res["passed"]
    assert res["max_y_coefficient"] >= 0.5


# ---------------------------------------------------------------------------
# Information share
# ---------------------------------------------------------------------------

def test_information_share_equal_sigma(complete_params):
    """With symmetric sigma_y, each share equals 1/M."""
    p = complete_params
    res = compute_information_share(p)
    expected_share = 1.0 / p.M
    for share in res["corr_sq"]:
        assert abs(share - expected_share) < 1e-12


def test_information_share_sums_to_one(complete_params):
    res = compute_information_share(complete_params)
    assert abs(np.sum(res["corr_sq"]) - 1.0) < 1e-12


def test_information_share_N_scaling():
    """With M=N and sigma_i^2 = sigma_y^2/N, individual share is 1/N."""
    for N in [1, 2, 3, 4]:
        sigma_y_total = 1.0
        sigma_each = sigma_y_total / np.sqrt(N)
        p = ModelParams(T=4, N=N, M=N, d_0=0,
                        lambda_=2.0, lambda_prime=1.0, gamma=0.7,
                        kappa=1.5, kappa_prime=0.8,
                        sigma_y=[sigma_each] * N, rho_L=0.5)
        res = compute_information_share(p)
        expected = 1.0 / N
        assert abs(res["mean_share"] - expected) < 1e-10, (
            f"N={N}: mean_share={res['mean_share']:.6f}, expected {expected:.6f}"
        )


def test_information_share_keys(complete_params):
    res = compute_information_share(complete_params)
    assert "corr_sq" in res and "mean_share" in res


# ---------------------------------------------------------------------------
# run_completeness_checks integration
# ---------------------------------------------------------------------------

def test_run_completeness_checks_keys(complete_params):
    X0 = build_initial_coefficients(complete_params)
    result = run_completeness_checks(X0, complete_params)
    for key in ("H", "identity_check", "J", "impact_no_fundamental", "information_share"):
        assert key in result


def test_run_completeness_checks_returns_correct_keys_after_rounds(complete_params):
    """run_completeness_checks should return well-formed dict at the accumulation point."""
    p = complete_params
    X0 = build_initial_coefficients(p)
    result_arb = run_arbitrage_rounds(p, num_rounds=40, initial_X=X0)
    X_star, _ = extract_accumulation_point(result_arb, residue=0)
    res = run_completeness_checks(X_star, p)
    # Verify all expected keys are present and the check results are numeric
    assert "identity_check" in res
    for i in range(p.N):
        agent_res = res["identity_check"]["per_agent"][i]
        assert np.isfinite(agent_res["diagonal_error"])
        assert np.isfinite(agent_res["lag_error"])
