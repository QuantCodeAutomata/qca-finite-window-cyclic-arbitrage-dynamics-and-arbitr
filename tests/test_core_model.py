"""Tests for src/core_model.py: ModelParams, basis helpers, filter utilities."""

import pytest
import numpy as np
from src.core_model import (
    ModelParams,
    basis_size,
    w_idx,
    y_idx,
    xi_idx,
    compute_L_coeffs,
    compute_K1,
    build_initial_coefficients,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_params():
    return ModelParams(
        T=5, N=2, M=2, d_0=0,
        lambda_=2.0, lambda_prime=1.0,
        gamma=0.7, kappa=1.5, kappa_prime=0.8,
        sigma_y=[1.0, 1.0], rho_L=0.5,
    )


@pytest.fixture
def params_with_d0():
    return ModelParams(
        T=4, N=1, M=1, d_0=2,
        lambda_=3.0, lambda_prime=1.0,
        gamma=0.5, kappa=2.0, kappa_prime=1.0,
        sigma_y=[1.0], rho_L=0.6,
    )


# ---------------------------------------------------------------------------
# ModelParams validation
# ---------------------------------------------------------------------------

def test_model_params_valid(minimal_params):
    p = minimal_params
    assert p.T == 5 and p.N == 2 and p.M == 2 and p.d_0 == 0


def test_rho_AC_formula(minimal_params):
    p = minimal_params
    expected = p.lambda_ / (p.lambda_ - p.lambda_prime)  # 2.0 / 1.0 = 2.0
    assert abs(p.rho_AC - expected) < 1e-12


def test_lambda_prime_must_be_less_than_lambda():
    with pytest.raises(AssertionError):
        ModelParams(T=4, N=1, M=1, d_0=0,
                    lambda_=1.0, lambda_prime=2.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)


def test_gamma_must_be_positive():
    with pytest.raises(AssertionError):
        ModelParams(T=4, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.0,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)


def test_M_must_be_geq_N():
    with pytest.raises(AssertionError):
        ModelParams(T=4, N=3, M=2, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0, 1.0], rho_L=0.5)


def test_sigma_y_length_must_match_M():
    with pytest.raises(AssertionError):
        ModelParams(T=4, N=1, M=2, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)


def test_rho_L_must_be_stable():
    with pytest.raises(AssertionError):
        ModelParams(T=4, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=1.1)


# ---------------------------------------------------------------------------
# Basis-index helpers
# ---------------------------------------------------------------------------

def test_basis_size_no_d0(minimal_params):
    p = minimal_params
    expected = p.T + p.M * p.T + p.d_0  # 5 + 2*5 + 0 = 15
    assert basis_size(p) == expected


def test_basis_size_with_d0(params_with_d0):
    p = params_with_d0
    expected = p.T + p.M * p.T + p.d_0  # 4 + 4 + 2 = 10
    assert basis_size(p) == expected


def test_w_idx_range(minimal_params):
    p = minimal_params
    for t in range(p.T):
        assert 0 <= w_idx(t, p) < basis_size(p)


def test_y_idx_distinct_across_components(minimal_params):
    p = minimal_params
    # All (i, t) pairs should map to distinct indices
    indices = {y_idx(i, t, p) for i in range(p.M) for t in range(p.T)}
    assert len(indices) == p.M * p.T


def test_y_idx_no_overlap_with_w(minimal_params):
    p = minimal_params
    w_indices = {w_idx(t, p) for t in range(p.T)}
    y_indices = {y_idx(i, t, p) for i in range(p.M) for t in range(p.T)}
    assert w_indices.isdisjoint(y_indices)


def test_xi_idx_no_overlap(params_with_d0):
    p = params_with_d0
    xi_indices = {xi_idx(l, p) for l in range(p.d_0)}
    all_w = {w_idx(t, p) for t in range(p.T)}
    all_y = {y_idx(i, t, p) for i in range(p.M) for t in range(p.T)}
    assert xi_indices.isdisjoint(all_w | all_y)


def test_all_basis_indices_in_range(params_with_d0):
    p = params_with_d0
    B = basis_size(p)
    for t in range(p.T):
        assert 0 <= w_idx(t, p) < B
    for i in range(p.M):
        for t in range(p.T):
            assert 0 <= y_idx(i, t, p) < B
    for l in range(p.d_0):
        assert 0 <= xi_idx(l, p) < B


# ---------------------------------------------------------------------------
# Trader-flow filter L
# ---------------------------------------------------------------------------

def test_L_coeffs_length(minimal_params):
    p = minimal_params
    L = compute_L_coeffs(p, 10)
    assert L.shape == (10,)


def test_L_at_0_equals_scale(minimal_params):
    p = minimal_params
    L = compute_L_coeffs(p, 20)
    assert abs(L[0] - p.filter_scale) < 1e-12


def test_L_sums_to_zero():
    """L(1) = sum_k L[k] = 0 because L = (1 - z^{-1}) * Lbar."""
    p = ModelParams(T=4, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)
    L = compute_L_coeffs(p, 200)
    assert abs(np.sum(L)) < 1e-4


def test_L_geometric_tail_decay(minimal_params):
    p = minimal_params
    L = compute_L_coeffs(p, 50)
    # For k >= 2, ratio L[k]/L[k-1] should equal rho_L
    for k in range(2, 20):
        if abs(L[k - 1]) > 1e-12:
            ratio = L[k] / L[k - 1]
            assert abs(ratio - p.rho_L) < 1e-8


# ---------------------------------------------------------------------------
# Impact kernel K1
# ---------------------------------------------------------------------------

def test_K1_shape(minimal_params):
    K1 = compute_K1(minimal_params)
    assert K1.shape == (minimal_params.T,)


def test_K1_first_entry(minimal_params):
    """K1[0] = kappa * L[0] = kappa * filter_scale."""
    p = minimal_params
    K1 = compute_K1(p)
    expected = p.kappa * p.filter_scale
    assert abs(K1[0] - expected) < 1e-12


# ---------------------------------------------------------------------------
# Initial coefficient matrix X^(1)
# ---------------------------------------------------------------------------

def test_build_initial_shape(minimal_params):
    p = minimal_params
    X = build_initial_coefficients(p)
    assert X.shape == (p.T, basis_size(p))


def test_build_initial_fundamental_loading(minimal_params):
    """x_t^(1) should load sigma_i on e_{y,i,t} for each i."""
    p = minimal_params
    X = build_initial_coefficients(p)
    for i in range(p.M):
        for t in range(p.T):
            assert abs(X[t, y_idx(i, t, p)] - p.sigma_y[i]) < 1e-12


def test_build_initial_causal_trader_flow(minimal_params):
    """Trader innovation w_s should not appear in x_t^(1) for s > t."""
    p = minimal_params
    X = build_initial_coefficients(p)
    for t in range(p.T):
        for s in range(t + 1, p.T):
            assert abs(X[t, w_idx(s, p)]) < 1e-12


def test_build_initial_no_xi_when_d0_zero(minimal_params):
    """With d_0 = 0 there should be no xi coordinates, and coeff matrix is correct."""
    p = minimal_params
    assert p.d_0 == 0
    X = build_initial_coefficients(p)
    assert X.shape[1] == basis_size(p)


def test_build_initial_xi_loading(params_with_d0):
    """Initial-state loading should be kappa_prime * rho_L^t."""
    p = params_with_d0
    X = build_initial_coefficients(p)
    for t in range(p.T):
        for l in range(p.d_0):
            expected = p.kappa_prime * p.rho_L ** t
            assert abs(X[t, xi_idx(l, p)] - expected) < 1e-10
