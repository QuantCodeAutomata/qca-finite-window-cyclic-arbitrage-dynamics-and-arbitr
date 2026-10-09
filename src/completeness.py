"""Completeness verification for the cyclic arbitrage accumulation point.

In the complete-information case (M = N), each arbitrageur i observes the
full fundamental y^(i) contemporaneously.  At the accumulation point x^*,
the fundamental-loading matrices H_i^* should equal the identity — meaning
x_t^* loads exactly on y_t^(i) with weight 1 (and zero on all lagged values).

All operations are exact linear algebra in coefficient space.
"""

import numpy as np
from typing import Dict, List

from .core_model import ModelParams, basis_size, y_idx, w_idx, xi_idx


# ---------------------------------------------------------------------------
# Fundamental-loading extraction
# ---------------------------------------------------------------------------

def extract_fundamental_loadings(
    X_star: np.ndarray, p: ModelParams
) -> Dict[int, np.ndarray]:
    """Extract the fundamental-loading matrices H_i^* from the accumulation point.

    Defined as:
        H_i^*[t, tau] = X_star[t, y_idx(i, tau, p)] / sigma_y[i]
    for tau <= t (lower-triangular region); entries for tau > t are zero.

    The full (T, T) matrix H_i^* is returned for each component i.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    p      : ModelParams

    Returns
    -------
    H : dict mapping i (0-indexed, 0 <= i < M) -> np.ndarray of shape (T, T)
    """
    T = p.T
    H: Dict[int, np.ndarray] = {}
    for i in range(p.M):
        Hi = np.zeros((T, T))
        for t in range(T):
            for tau in range(t + 1):
                if p.sigma_y[i] > 0:
                    Hi[t, tau] = X_star[t, y_idx(i, tau, p)] / p.sigma_y[i]
        H[i] = Hi
    return H


# ---------------------------------------------------------------------------
# Identity check (complete-information case)
# ---------------------------------------------------------------------------

def check_H_equals_identity(
    H: Dict[int, np.ndarray], N: int, tol: float = 1e-6
) -> Dict:
    """Verify that H_i^* = I for every arbitrageur i = 0, ..., N-1.

    The identity matrix condition means:
        H_i^*[t, t]   = 1   for all t  (diagonal entries)
        H_i^*[t, tau] = 0   for tau < t (sub-diagonal entries)

    This confirms that x_t^* fully incorporates the contemporaneous signal
    y_t^(i) with no lag contamination.

    Parameters
    ----------
    H : dict from :func:`extract_fundamental_loadings`
    N : int — number of arbitrageurs
    tol : float

    Returns
    -------
    dict with keys:
        per_agent : dict mapping i -> {diagonal_error, lag_error, passed}
        all_passed : bool
    """
    per_agent: Dict[int, Dict] = {}
    for i in range(N):
        Hi = H[i]
        diag_error = float(np.max(np.abs(np.diag(Hi) - 1.0)))
        off_diag = Hi - np.diag(np.diag(Hi))
        lag_error = float(np.max(np.abs(off_diag)))
        per_agent[i] = {
            'diagonal_error': diag_error,
            'lag_error': lag_error,
            'passed': bool(diag_error < tol and lag_error < tol),
        }
    all_passed = all(r['passed'] for r in per_agent.values())
    return {'per_agent': per_agent, 'all_passed': all_passed}


# ---------------------------------------------------------------------------
# Impact-component isolation
# ---------------------------------------------------------------------------

def extract_impact_component(
    X_star: np.ndarray, p: ModelParams
) -> np.ndarray:
    """Isolate the impact component j^* = x^* - y from the accumulation point.

    The contemporaneous fundamental contribution y satisfies:
        y_t = sum_{i=0}^{M-1} sigma_i * e_{y,i,t}.

    Subtracting gives the pure impact component:
        j_t^* = x_t^* - y_t.

    Operationally this zeros out the diagonal y-basis entries of X_star.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    p      : ModelParams

    Returns
    -------
    J : np.ndarray, shape (T, basis_size)
        Coefficient matrix of j^*; all contemporaneous y-basis entries removed.
    """
    J = X_star.copy()
    for t in range(p.T):
        for i in range(p.M):
            J[t, y_idx(i, t, p)] -= p.sigma_y[i]
    return J


def check_impact_no_fundamental(
    J: np.ndarray, p: ModelParams, tol: float = 1e-6
) -> Dict:
    """Verify that the impact component j^* has no residual fundamental dependence.

    After removing the contemporaneous loading, the remaining coefficient matrix
    J should have zero entries at all y-basis positions (both contemporaneous
    and lagged), confirming that the impact component is driven solely by
    trader innovations and initial state.

    Parameters
    ----------
    J  : np.ndarray, shape (T, basis_size) — output of :func:`extract_impact_component`
    p  : ModelParams
    tol : float

    Returns
    -------
    dict with keys:
        max_y_coefficient : float — largest absolute y-basis coefficient in J
        passed            : bool
    """
    max_y_coeff = 0.0
    for t in range(p.T):
        for i in range(p.M):
            for tau in range(p.T):
                val = abs(float(J[t, y_idx(i, tau, p)]))
                if val > max_y_coeff:
                    max_y_coeff = val
    return {
        'max_y_coefficient': max_y_coeff,
        'passed': bool(max_y_coeff < tol),
    }


# ---------------------------------------------------------------------------
# Information-share decomposition
# ---------------------------------------------------------------------------

def compute_information_share(p: ModelParams) -> Dict:
    """Compute each fundamental component's share of total signal variance.

    The information share of component i is:
        IS_i = sigma_i^2 / (sum_j sigma_j^2).

    For the complete case (M = N) with equal sigma, all shares equal 1/N.

    Parameters
    ----------
    p : ModelParams

    Returns
    -------
    dict with keys:
        corr_sq    : np.ndarray, shape (M,) — IS_i for i = 0,...,M-1
        mean_share : float — mean IS over arbitrageur components i=0,...,N-1
    """
    sigma_sq = np.array([s ** 2 for s in p.sigma_y])
    sigma_total_sq = float(np.sum(sigma_sq))
    if sigma_total_sq > 0:
        shares = sigma_sq / sigma_total_sq
    else:
        shares = np.zeros(p.M)
    return {
        'corr_sq': shares,
        'mean_share': float(np.mean(shares[: p.N])),
    }


# ---------------------------------------------------------------------------
# Complete-information consistency check
# ---------------------------------------------------------------------------

def run_completeness_checks(
    X_star: np.ndarray, p: ModelParams, tol: float = 1e-6
) -> Dict:
    """Run the full suite of completeness checks on the accumulation point.

    Applies :func:`extract_fundamental_loadings`, :func:`check_H_equals_identity`,
    :func:`extract_impact_component`, and :func:`check_impact_no_fundamental`.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    p      : ModelParams
    tol    : float

    Returns
    -------
    dict with keys:
        H                    : fundamental-loading matrices
        identity_check       : result of H = I test
        J                    : impact component coefficient matrix
        impact_no_fundamental: result of zero-y-basis test for J
        information_share    : result of :func:`compute_information_share`
    """
    H = extract_fundamental_loadings(X_star, p)
    identity_check = check_H_equals_identity(H, p.N, tol=tol)
    J = extract_impact_component(X_star, p)
    impact_check = check_impact_no_fundamental(J, p, tol=tol)
    info_share = compute_information_share(p)
    return {
        'H': H,
        'identity_check': identity_check,
        'J': J,
        'impact_no_fundamental': impact_check,
        'information_share': info_share,
    }
