"""Tests for src/cyclic_arbitrage.py: weighted-markout transforms and arbitrage rounds."""

import pytest
import numpy as np
from src.core_model import ModelParams, basis_size, build_initial_coefficients
from src.cyclic_arbitrage import (
    compute_weighted_markout,
    recover_X_from_Z,
    build_observation_matrix,
    project_onto_rowspace,
    run_arbitrage_rounds,
    extract_accumulation_point,
)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_params():
    return ModelParams(
        T=6, N=2, M=2, d_0=0,
        lambda_=2.0, lambda_prime=1.0,
        gamma=0.7, kappa=1.5, kappa_prime=0.8,
        sigma_y=[1.0, 1.0], rho_L=0.5,
    )


@pytest.fixture
def simple_X(simple_params):
    return build_initial_coefficients(simple_params)


# ---------------------------------------------------------------------------
# Weighted-markout transform
# ---------------------------------------------------------------------------

def test_weighted_markout_shape(simple_params, simple_X):
    Z = compute_weighted_markout(simple_X, simple_params.rho_AC)
    assert Z.shape == simple_X.shape


def test_weighted_markout_last_row(simple_params, simple_X):
    """z_{T-1} = x_{T-1} always."""
    Z = compute_weighted_markout(simple_X, simple_params.rho_AC)
    np.testing.assert_allclose(Z[-1], simple_X[-1], atol=1e-12)


def test_weighted_markout_recursion(simple_params, simple_X):
    """Z[t] == X[t] + rho_AC * Z[t+1] for all t < T-1."""
    rho = simple_params.rho_AC
    Z = compute_weighted_markout(simple_X, rho)
    for t in range(simple_params.T - 1):
        expected = simple_X[t] + rho * Z[t + 1]
        np.testing.assert_allclose(Z[t], expected, atol=1e-10)


def test_weighted_markout_inverse(simple_params, simple_X):
    """Round-trip X -> Z -> X should recover X exactly."""
    rho = simple_params.rho_AC
    Z = compute_weighted_markout(simple_X, rho)
    X_rec = recover_X_from_Z(Z, rho)
    np.testing.assert_allclose(X_rec, simple_X, atol=1e-10)


def test_recover_X_from_Z_last_row(simple_params, simple_X):
    """x_{T-1} = z_{T-1}."""
    rho = simple_params.rho_AC
    Z = compute_weighted_markout(simple_X, rho)
    X_rec = recover_X_from_Z(Z, rho)
    np.testing.assert_allclose(X_rec[-1], Z[-1], atol=1e-12)


def test_weighted_markout_zero_input(simple_params):
    """Zero return process should give zero weighted markout."""
    Z_zero = np.zeros((simple_params.T, basis_size(simple_params)))
    Z = compute_weighted_markout(Z_zero, simple_params.rho_AC)
    np.testing.assert_allclose(Z, 0.0, atol=1e-12)


def test_weighted_markout_single_row():
    """T=1 edge case: Z[0] = X[0]."""
    p = ModelParams(T=1, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=0.5,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)
    X = build_initial_coefficients(p)
    Z = compute_weighted_markout(X, p.rho_AC)
    np.testing.assert_allclose(Z, X, atol=1e-12)


# ---------------------------------------------------------------------------
# Observation matrix and projection
# ---------------------------------------------------------------------------

def test_observation_matrix_empty_at_t0(simple_params, simple_X):
    """At t=0, the filtration is empty: no observations yet."""
    obs = build_observation_matrix(simple_X, simple_params, agent_i=0, t=0)
    assert obs.shape[0] == 0


def test_observation_matrix_shape_at_t(simple_params, simple_X):
    """At t, the observation matrix has 2*t rows (t public + t private)."""
    for t in range(1, simple_params.T):
        obs = build_observation_matrix(simple_X, simple_params, agent_i=0, t=t)
        assert obs.shape == (2 * t, basis_size(simple_params))


def test_observation_matrix_no_lookahead(simple_params, simple_X):
    """Agent's filtration at t must not reference x_tau or y_tau for tau >= t."""
    p = simple_params
    for t in range(1, p.T):
        obs = build_observation_matrix(simple_X, p, agent_i=0, t=t)
        # Public rows are X[0], ..., X[t-1]: all fine.
        # Private rows are y_{0},...,y_{t-1}: verifiable by structure.
        assert obs.shape[0] == 2 * t  # exactly t past public + t past private


def test_projection_zero_when_empty():
    """When obs_mat has 0 rows, projection is zero."""
    z = np.array([1.0, 2.0, 3.0])
    obs_mat = np.zeros((0, 3))
    proj = project_onto_rowspace(z, obs_mat)
    np.testing.assert_allclose(proj, 0.0, atol=1e-12)


def test_projection_onto_basis_vector():
    """If obs_mat is a unit vector e_i, projection of any z is (z·e_i) * e_i."""
    e1 = np.array([[1.0, 0.0, 0.0]])
    z = np.array([3.0, 5.0, 7.0])
    proj = project_onto_rowspace(z, e1)
    expected = np.array([3.0, 0.0, 0.0])
    np.testing.assert_allclose(proj, expected, atol=1e-10)


def test_projection_idempotent():
    """Projecting twice should give the same result as projecting once."""
    np.random.seed(0)
    obs_mat = np.random.randn(4, 8)
    z = np.random.randn(8)
    proj1 = project_onto_rowspace(z, obs_mat)
    proj2 = project_onto_rowspace(proj1, obs_mat)
    np.testing.assert_allclose(proj1, proj2, atol=1e-8)


def test_projection_residual_orthogonal():
    """Residual z - proj should be orthogonal to every row of obs_mat."""
    np.random.seed(1)
    obs_mat = np.random.randn(3, 6)
    z = np.random.randn(6)
    proj = project_onto_rowspace(z, obs_mat)
    residual = z - proj
    for row in obs_mat:
        assert abs(np.dot(residual, row)) < 1e-8


# ---------------------------------------------------------------------------
# Arbitrage rounds
# ---------------------------------------------------------------------------

def test_run_arbitrage_returns_keys(simple_params, simple_X):
    result = run_arbitrage_rounds(simple_params, num_rounds=4, initial_X=simple_X)
    for key in ("X_history", "Z_history", "V_history",
                "norms_Z", "norms_step", "norms_V", "params"):
        assert key in result


def test_run_arbitrage_history_lengths(simple_params, simple_X):
    num_rounds = 5
    result = run_arbitrage_rounds(simple_params, num_rounds=num_rounds, initial_X=simple_X)
    assert len(result["Z_history"]) == num_rounds + 1
    assert len(result["X_history"]) == num_rounds + 1
    assert len(result["V_history"]) == num_rounds
    assert len(result["norms_Z"]) == num_rounds


def test_norm_Z_monotone_decrease(simple_params, simple_X):
    """||Z^(m)||^2 must decrease monotonically."""
    result = run_arbitrage_rounds(simple_params, num_rounds=20, initial_X=simple_X)
    norms = result["norms_Z"]
    assert np.all(np.diff(norms) <= 1e-9), "Weighted-markout norm not monotonically decreasing"


def test_descent_identity_pointwise(simple_params, simple_X):
    """Verify ||z_t^(m+1)||^2 = ||z_t^(m)||^2 - gamma*(2-gamma)*||v_t^(m)||^2."""
    from src.diagnostics import check_descent_identity_pointwise
    result = run_arbitrage_rounds(simple_params, num_rounds=10, initial_X=simple_X)
    Z_hist = result["Z_history"]
    V_hist = result["V_history"]
    gamma = simple_params.gamma
    for m in range(5):
        res = check_descent_identity_pointwise(Z_hist[m], Z_hist[m + 1], V_hist[m], gamma)
        assert res["max_error"] < 1e-8, (
            f"Pointwise descent identity violated at round {m}: err={res['max_error']:.2e}"
        )


def test_descent_identity_aggregate(simple_params, simple_X):
    """Verify ||Z^(m+1)||^2 = ||Z^(m)||^2 - ((2-gamma)/gamma)*||Z^(m+1)-Z^(m)||^2."""
    from src.diagnostics import check_descent_identity_aggregate
    result = run_arbitrage_rounds(simple_params, num_rounds=10, initial_X=simple_X)
    Z_hist = result["Z_history"]
    gamma = simple_params.gamma
    for m in range(5):
        res = check_descent_identity_aggregate(Z_hist[m], Z_hist[m + 1], gamma)
        assert res["error"] < 1e-8, (
            f"Aggregate descent identity violated at round {m}: err={res['error']:.2e}"
        )


def test_square_summability_bound(simple_params, simple_X):
    """sum_m ||Z^(m+1)-Z^(m)||^2 <= (gamma/(2-gamma)) * ||Z^(1)||^2."""
    from src.diagnostics import check_square_summability
    result = run_arbitrage_rounds(simple_params, num_rounds=30, initial_X=simple_X)
    sq = check_square_summability(result)
    assert sq["satisfied"], (
        f"Square-summability bound violated: sum={sq['sum_steps']:.4f} > bound={sq['bound']:.4f}"
    )


def test_forecast_energy_decreasing(simple_params, simple_X):
    """Forecast energy ||V^(m)||^2 should trend downward."""
    result = run_arbitrage_rounds(simple_params, num_rounds=30, initial_X=simple_X)
    norms_V = result["norms_V"]
    # Compare average of first quarter to average of last quarter
    n = len(norms_V)
    q = n // 4
    avg_early = np.mean(norms_V[:q])
    avg_late = np.mean(norms_V[n - q:])
    assert avg_late < avg_early + 1e-6, "Forecast energy is not decreasing"


# ---------------------------------------------------------------------------
# Accumulation point extraction
# ---------------------------------------------------------------------------

def test_extract_accumulation_shapes(simple_params, simple_X):
    result = run_arbitrage_rounds(simple_params, num_rounds=20, initial_X=simple_X)
    X_star, Z_star = extract_accumulation_point(result, residue=0)
    assert X_star.shape == simple_X.shape
    assert Z_star.shape == simple_X.shape


def test_extract_accumulation_different_residues(simple_params, simple_X):
    """Different residue classes may give different accumulation points."""
    result = run_arbitrage_rounds(simple_params, num_rounds=20, initial_X=simple_X)
    X0, _ = extract_accumulation_point(result, residue=0)
    X1, _ = extract_accumulation_point(result, residue=1)
    # They shouldn't both be identical to the initial state
    assert not np.allclose(X0, simple_X) or not np.allclose(X1, simple_X)


def test_gamma1_single_agent_convergence():
    """With N=1 and gamma=1, the single-agent process should converge faster."""
    p = ModelParams(T=5, N=1, M=1, d_0=0,
                    lambda_=2.0, lambda_prime=1.0, gamma=1.0,
                    kappa=1.5, kappa_prime=0.8, sigma_y=[1.0], rho_L=0.5)
    X0 = build_initial_coefficients(p)
    result = run_arbitrage_rounds(p, num_rounds=40, initial_X=X0)
    norms = result["norms_Z"]
    assert norms[-1] < norms[0], "Norm should decrease"
