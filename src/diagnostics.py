"""Verification and diagnostic functions for the cyclic arbitrage experiment.

All checks operate in coefficient space using exact linear algebra.
No Monte Carlo simulation is performed.

Key identities verified
-----------------------
Pointwise descent  : ||z_t^(m+1)||^2 = ||z_t^(m)||^2 - gamma*(2-gamma)*||v_t^(m)||^2
Aggregate descent  : ||Z^(m+1)||^2   = ||Z^(m)||^2   - ((2-gamma)/gamma)*||Z^(m+1)-Z^(m)||^2
Square summability : sum_m ||Z^(m+1)-Z^(m)||^2 <= (gamma/(2-gamma)) * ||Z^(1)||^2
Whiteness          : Cov(x_t^*, x_s^*) = 0 for s != t
Orthogonality      : Cov(x_t^*, y_tau^(i)) = 0 for tau < t, i <= N
"""

import numpy as np
from typing import Dict, List, Tuple

from .core_model import ModelParams, basis_size, y_idx
from .cyclic_arbitrage import compute_weighted_markout


# ---------------------------------------------------------------------------
# Descent identity checks
# ---------------------------------------------------------------------------

def check_descent_identity_pointwise(
    Z_m: np.ndarray,
    Z_m1: np.ndarray,
    V_m: np.ndarray,
    gamma: float,
    tol: float = 1e-8,
) -> Dict:
    """Verify the per-time-step descent identity.

    For each t the identity reads:
        ||z_t^(m+1)||^2 = ||z_t^(m)||^2 - gamma*(2-gamma)*||v_t^(m)||^2.

    This follows directly from the update z_t^(m+1) = z_t^(m) - gamma*v_t^(m)
    and the fact that (z_t^(m) - v_t^(m)) ⊥ v_t^(m) (projection residual).

    Parameters
    ----------
    Z_m  : np.ndarray, shape (T, basis_size) — weighted markout before update
    Z_m1 : np.ndarray, shape (T, basis_size) — weighted markout after update
    V_m  : np.ndarray, shape (T, basis_size) — conditional expectations
    gamma : float
    tol   : float — absolute error tolerance

    Returns
    -------
    dict with keys:
        max_error  : float
        mean_error : float
        passed     : bool
        per_t_error: np.ndarray, shape (T,)
    """
    T = Z_m.shape[0]
    errors = np.zeros(T)
    for t in range(T):
        lhs = np.dot(Z_m1[t], Z_m1[t])
        rhs = np.dot(Z_m[t], Z_m[t]) - gamma * (2 - gamma) * np.dot(V_m[t], V_m[t])
        errors[t] = abs(lhs - rhs)
    return {
        'max_error': float(np.max(errors)),
        'mean_error': float(np.mean(errors)),
        'passed': bool(np.max(errors) < tol),
        'per_t_error': errors,
    }


def check_descent_identity_aggregate(
    Z_m: np.ndarray,
    Z_m1: np.ndarray,
    gamma: float,
    tol: float = 1e-8,
) -> Dict:
    """Verify the aggregate descent identity.

    The identity reads:
        ||Z^(m+1)||^2 = ||Z^(m)||^2 - ((2-gamma)/gamma) * ||Z^(m+1) - Z^(m)||^2.

    This is a direct consequence of summing the pointwise identity over t,
    together with the relation ||step||^2 = gamma^2 * ||V^(m)||^2.

    Parameters
    ----------
    Z_m  : np.ndarray, shape (T, basis_size)
    Z_m1 : np.ndarray, shape (T, basis_size)
    gamma : float
    tol   : float

    Returns
    -------
    dict with keys:
        lhs    : float  — ||Z^(m+1)||^2
        rhs    : float  — right-hand side
        error  : float  — |lhs - rhs|
        passed : bool
    """
    norm_m = float(np.sum(Z_m ** 2))
    norm_m1 = float(np.sum(Z_m1 ** 2))
    step_norm = float(np.sum((Z_m1 - Z_m) ** 2))
    rhs = norm_m - ((2 - gamma) / gamma) * step_norm
    error = abs(norm_m1 - rhs)
    return {
        'lhs': norm_m1,
        'rhs': rhs,
        'error': error,
        'passed': bool(error < tol),
    }


def check_square_summability(result: Dict) -> Dict:
    """Verify the square-summability bound on step sizes.

    The telescoping argument from the descent identity gives:
        sum_{m=1}^{M} ||Z^(m+1) - Z^(m)||^2
            <= (gamma / (2-gamma)) * ||Z^(1)||^2.

    This is the key bound that guarantees convergence of the iterates.

    Parameters
    ----------
    result : dict — output of :func:`run_arbitrage_rounds`

    Returns
    -------
    dict with keys:
        sum_steps : float  — left-hand side
        bound     : float  — right-hand side
        satisfied : bool
    """
    gamma = result['params'].gamma
    norms_step = result['norms_step']
    Z_init = result['Z_history'][0]
    norm_Z1_sq = float(np.sum(Z_init ** 2))
    sum_steps = float(np.sum(norms_step))
    bound = (gamma / (2 - gamma)) * norm_Z1_sq
    return {
        'sum_steps': sum_steps,
        'bound': bound,
        'satisfied': bool(sum_steps <= bound + 1e-8),
    }


# ---------------------------------------------------------------------------
# Covariance-structure checks on the accumulation point
# ---------------------------------------------------------------------------

def compute_covariance_matrix(X_coeff: np.ndarray) -> np.ndarray:
    """Compute the exact (T, T) covariance matrix of the return process.

    Since Cov(x_t, x_s) = c_{x_t} · c_{x_s} (dot product of coefficient
    vectors), the full matrix is simply X_coeff @ X_coeff^T.

    Parameters
    ----------
    X_coeff : np.ndarray, shape (T, basis_size)

    Returns
    -------
    C : np.ndarray, shape (T, T)
    """
    return X_coeff @ X_coeff.T


def check_whiteness(X_star: np.ndarray, tol: float = 1e-6) -> Dict:
    """Check that the accumulation-point return process has uncorrelated increments.

    Whiteness requires Cov(x_t^*, x_s^*) = 0 for all s != t.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    tol    : float — maximum tolerable off-diagonal covariance magnitude

    Returns
    -------
    dict with keys:
        cov_matrix       : np.ndarray, shape (T, T)
        max_off_diagonal : float
        passed           : bool
    """
    C = compute_covariance_matrix(X_star)
    off_diag = C - np.diag(np.diag(C))
    max_off = float(np.max(np.abs(off_diag)))
    return {
        'cov_matrix': C,
        'max_off_diagonal': max_off,
        'passed': bool(max_off < tol),
    }


def check_orthogonality_to_fundamentals(
    X_star: np.ndarray, p: ModelParams, tol: float = 1e-6
) -> Dict:
    """Check that x_t^* is uncorrelated with past private signals.

    The equilibrium condition requires:
        Cov(x_t^*, y_tau^(i)) = 0  for all i = 0,...,N-1 and tau < t.

    In coefficient space this becomes:
        X_star[t, y_idx(i, tau, p)] * sigma_y[i] = 0.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    p      : ModelParams
    tol    : float

    Returns
    -------
    dict with keys:
        num_violations : int
        max_cov        : float
        passed         : bool
        violations     : list of (t, i, tau, cov) tuples (up to 10)
    """
    violations: List[Tuple] = []
    for t in range(p.T):
        for i in range(p.N):
            for tau in range(t):  # tau < t
                cov = float(X_star[t, y_idx(i, tau, p)]) * p.sigma_y[i]
                if abs(cov) > tol:
                    violations.append((t, i, tau, cov))

    max_cov = max((abs(v[3]) for v in violations), default=0.0)
    return {
        'num_violations': len(violations),
        'max_cov': max_cov,
        'passed': len(violations) == 0,
        'violations': violations[:10],
    }


# ---------------------------------------------------------------------------
# Convergence summary
# ---------------------------------------------------------------------------

def summarise_convergence(result: Dict) -> Dict:
    """Produce a convergence summary across all rounds.

    Returns per-round descent-identity errors and the monotone decrease
    of ||Z^(m)||^2.

    Parameters
    ----------
    result : dict — output of :func:`run_arbitrage_rounds`

    Returns
    -------
    dict with keys:
        descent_errors_pointwise : list of dicts (one per round)
        descent_errors_aggregate : list of dicts (one per round)
        norm_Z_sequence          : np.ndarray, shape (num_rounds,)
        square_summability       : dict
    """
    gamma = result['params'].gamma
    Z_hist = result['Z_history']
    V_hist = result['V_history']
    num_rounds = len(V_hist)

    pw_checks = []
    agg_checks = []
    for m in range(num_rounds):
        pw_checks.append(
            check_descent_identity_pointwise(
                Z_hist[m], Z_hist[m + 1], V_hist[m], gamma
            )
        )
        agg_checks.append(
            check_descent_identity_aggregate(Z_hist[m], Z_hist[m + 1], gamma)
        )

    return {
        'descent_errors_pointwise': pw_checks,
        'descent_errors_aggregate': agg_checks,
        'norm_Z_sequence': result['norms_Z'],
        'square_summability': check_square_summability(result),
    }
