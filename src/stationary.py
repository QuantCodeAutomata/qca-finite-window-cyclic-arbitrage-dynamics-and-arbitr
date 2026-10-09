"""Stationary-limit analysis for the finite-window cyclic arbitrage experiment.

As T → ∞, the accumulation-point kernel K^* is expected to converge to a
stationary (Toeplitz) convolution kernel.  This module extracts the kernel
from the finite-window coefficient matrix and performs:

    • Toeplitz-structure test (diagonal deviation across interior rows)
    • Diagonal-covariance test (impact covariance Σ_j = c^2 * I interior)
    • All-pass property: |K^*(e^{iω})| / c = 1 for all ω
    • Hankel rank of the estimated stationary kernel

All computations are exact linear algebra; no simulation is used.
"""

import numpy as np
from scipy.linalg import svd
from scipy.signal import freqz
from typing import Dict, Tuple

from .core_model import ModelParams, basis_size, y_idx, w_idx, xi_idx


# ---------------------------------------------------------------------------
# Kernel extraction
# ---------------------------------------------------------------------------

def extract_impact_kernel(
    X_star: np.ndarray, p: ModelParams
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the impact kernel K^* and initial-state loading R^* from X_star.

    For the return process x_t^* expressed in the innovation basis:
        x_t^* = sum_{s=0}^{t} K^*[t, s] * w_s  +  sum_{l} R^*[t, l] * xi_0[l]
                + (fundamental terms)

    In the stationary limit K^*[t, s] = k^*(t-s) (Toeplitz), so K is lower-
    triangular.

    Parameters
    ----------
    X_star : np.ndarray, shape (T, basis_size)
    p      : ModelParams

    Returns
    -------
    K : np.ndarray, shape (T, T) — lower-triangular impact kernel matrix
    R : np.ndarray, shape (T, d_0) — initial-state loading matrix
    """
    T = p.T
    K = np.zeros((T, T))
    for t in range(T):
        for s in range(t + 1):
            K[t, s] = X_star[t, w_idx(s, p)]

    R = np.zeros((T, p.d_0))
    for t in range(T):
        for l in range(p.d_0):
            R[t, l] = X_star[t, xi_idx(l, p)]

    return K, R


# ---------------------------------------------------------------------------
# Toeplitz-structure test
# ---------------------------------------------------------------------------

def check_toeplitz_structure(K: np.ndarray, boundary: int = 3) -> Dict:
    """Measure how close the interior of K is to Toeplitz (shift-invariant).

    For each lag ℓ = 0, 1, ..., we collect the diagonal values K[t, t-ℓ]
    over interior rows t ∈ [boundary, T-boundary) and compute their standard
    deviation.  A small standard deviation indicates that the kernel depends
    only on the lag, not on absolute time.

    Parameters
    ----------
    K        : np.ndarray, shape (T, T) — lower-triangular kernel matrix
    boundary : int — number of boundary rows to exclude on each side

    Returns
    -------
    dict with keys:
        per_lag_std      : np.ndarray — std dev of K[t, t-ℓ] over interior t
        estimated_kernel : np.ndarray — mean K[t, t-ℓ] over interior t (lag-0, 1, ...)
        mean_std         : float — mean of per_lag_std
        passed           : bool  — mean_std < 0.1
    """
    T = K.shape[0]
    interior = list(range(boundary, T - boundary))
    if not interior:
        return {
            'per_lag_std': np.array([]),
            'estimated_kernel': np.array([]),
            'mean_std': float('nan'),
            'passed': False,
        }

    max_lag = T - 2 * boundary
    devs: list = []
    kernels: list = []

    for ell in range(max_lag):
        vals = [K[t, t - ell] for t in interior if t - ell >= 0]
        if len(vals) > 1:
            devs.append(float(np.std(vals)))
        if vals:
            kernels.append(float(np.mean(vals)))

    mean_dev = float(np.mean(devs)) if devs else float('nan')
    return {
        'per_lag_std': np.array(devs),
        'estimated_kernel': np.array(kernels),
        'mean_std': mean_dev,
        'passed': bool(mean_dev < 0.1),
    }


# ---------------------------------------------------------------------------
# Impact covariance
# ---------------------------------------------------------------------------

def compute_impact_covariance(
    K: np.ndarray, R: np.ndarray = None
) -> np.ndarray:
    """Compute the impact covariance matrix Σ_j = K K^T + R R^T.

    For a stationary all-pass kernel K^*(z) = c * U(z) with |U(e^{iω})| = 1,
    the interior of Σ_j should equal c^2 * I.

    Parameters
    ----------
    K : np.ndarray, shape (T, T)
    R : np.ndarray, shape (T, d_0) or None

    Returns
    -------
    Sigma : np.ndarray, shape (T, T)
    """
    Sigma = K @ K.T
    if R is not None and R.ndim == 2 and R.shape[1] > 0:
        Sigma += R @ R.T
    return Sigma


def check_impact_covariance_diagonal(
    Sigma: np.ndarray, boundary: int = 3, tol: float = 0.1
) -> Dict:
    """Check that the interior of the impact covariance is approximately diagonal.

    For an all-pass impact kernel, Σ_j[t, s] → c^2 * δ_{ts} in the interior.

    Parameters
    ----------
    Sigma    : np.ndarray, shape (T, T)
    boundary : int — boundary rows/columns to exclude
    tol      : float — off-diagonal tolerance relative to diagonal scale

    Returns
    -------
    dict with keys:
        max_off_diagonal : float
        diagonal_std     : float — std dev of interior diagonal entries
        c_sq_estimate    : float — mean of interior diagonal entries
        passed           : bool  — max_off < tol * c_sq + tol
    """
    T = Sigma.shape[0]
    interior = list(range(boundary, T - boundary))
    if not interior:
        return {
            'max_off_diagonal': float('nan'),
            'diagonal_std': float('nan'),
            'c_sq_estimate': float('nan'),
            'passed': False,
        }

    sub = Sigma[np.ix_(interior, interior)]
    diag_vals = np.diag(sub)
    off = sub - np.diag(diag_vals)
    max_off = float(np.max(np.abs(off)))
    diag_std = float(np.std(diag_vals))
    c_sq = float(np.mean(diag_vals))
    return {
        'max_off_diagonal': max_off,
        'diagonal_std': diag_std,
        'c_sq_estimate': c_sq,
        'passed': bool(max_off < tol * c_sq + tol),
    }


# ---------------------------------------------------------------------------
# All-pass property
# ---------------------------------------------------------------------------

def verify_allpass_property(
    k_kernel: np.ndarray, c: float, n_freq: int = 512
) -> Dict:
    """Verify that the normalised impact kernel U = K^*/c is all-pass.

    An all-pass filter satisfies |U(e^{iω})| = 1 for all ω.  We compute the
    discrete-time frequency response via scipy.signal.freqz and measure the
    maximum deviation of the modulus from unity.

    The check is lenient (threshold 0.2) to account for finite-window boundary
    distortions in the estimated kernel.

    Parameters
    ----------
    k_kernel : np.ndarray, shape (L,) — estimated stationary kernel (lag-0 first)
    c        : float — scale factor (sqrt of mean diagonal of Σ_j)
    n_freq   : int — number of frequency points for freqz evaluation

    Returns
    -------
    dict with keys:
        freqs            : np.ndarray — angular frequencies in [0, π]
        modulus          : np.ndarray — |U(e^{iω})|
        max_modulus_error: float — max ||U(e^{iω})| - 1|
        passed           : bool  — max_modulus_error < 0.2
    """
    if c == 0:
        return {
            'freqs': np.array([]),
            'modulus': np.array([]),
            'max_modulus_error': float('nan'),
            'passed': False,
        }
    U_kernel = k_kernel / c
    w, H = freqz(U_kernel, 1.0, worN=n_freq)
    modulus = np.abs(H)
    max_err = float(np.max(np.abs(modulus - 1.0)))
    return {
        'freqs': w,
        'modulus': modulus,
        'max_modulus_error': max_err,
        'passed': bool(max_err < 0.2),
    }


# ---------------------------------------------------------------------------
# Hankel rank
# ---------------------------------------------------------------------------

def compute_hankel_rank(k_kernel: np.ndarray, max_rank: int = None) -> Dict:
    """Compute the numerical rank of the Hankel matrix built from k_kernel.

    The Hankel matrix has entries H[t, s] = k_{t+s+1} (anti-causal off-diagonal
    part of the convolution kernel).  Its rank characterises the complexity
    (McMillan degree) of the underlying rational transfer function.

    Parameters
    ----------
    k_kernel : np.ndarray, shape (L,) — estimated stationary kernel
    max_rank : int or None — unused (kept for API compatibility)

    Returns
    -------
    dict with keys:
        singular_values       : np.ndarray — all singular values of H
        effective_rank_0.01   : int — number of SVs > 1% of largest
        effective_rank_0.001  : int — number of SVs > 0.1% of largest
    """
    n = len(k_kernel)
    H_size = n // 2
    H = np.zeros((H_size, H_size))
    for t in range(H_size):
        for s in range(H_size):
            idx = t + s + 1
            if idx < n:
                H[t, s] = k_kernel[idx]

    _, sv, _ = svd(H)
    return {
        'singular_values': sv,
        'effective_rank_0.01': int(np.sum(sv > 0.01 * sv[0])),
        'effective_rank_0.001': int(np.sum(sv > 0.001 * sv[0])),
    }


# ---------------------------------------------------------------------------
# Convenience: run all stationary checks
# ---------------------------------------------------------------------------

def run_stationary_checks(
    X_star: np.ndarray, p: ModelParams, boundary: int = 3
) -> Dict:
    """Run the complete suite of stationary-limit checks on the accumulation point.

    Parameters
    ----------
    X_star   : np.ndarray, shape (T, basis_size)
    p        : ModelParams
    boundary : int — rows to exclude at each temporal boundary

    Returns
    -------
    dict with keys:
        K                : (T, T) impact kernel matrix
        R                : (T, d_0) initial-state loading
        toeplitz         : result of :func:`check_toeplitz_structure`
        Sigma            : (T, T) impact covariance
        diagonal_check   : result of :func:`check_impact_covariance_diagonal`
        allpass          : result of :func:`verify_allpass_property`
        hankel           : result of :func:`compute_hankel_rank`
    """
    K, R = extract_impact_kernel(X_star, p)
    toeplitz_result = check_toeplitz_structure(K, boundary=boundary)
    Sigma = compute_impact_covariance(K, R)
    diag_check = check_impact_covariance_diagonal(Sigma, boundary=boundary)

    k_kernel = toeplitz_result['estimated_kernel']
    c_sq = diag_check['c_sq_estimate']
    c = float(np.sqrt(max(c_sq, 0.0))) if np.isfinite(c_sq) else 0.0

    allpass_result = verify_allpass_property(k_kernel, c) if len(k_kernel) > 0 else {
        'freqs': np.array([]),
        'modulus': np.array([]),
        'max_modulus_error': float('nan'),
        'passed': False,
    }
    hankel_result = compute_hankel_rank(k_kernel) if len(k_kernel) > 0 else {
        'singular_values': np.array([]),
        'effective_rank_0.01': 0,
        'effective_rank_0.001': 0,
    }

    return {
        'K': K,
        'R': R,
        'toeplitz': toeplitz_result,
        'Sigma': Sigma,
        'diagonal_check': diag_check,
        'allpass': allpass_result,
        'hankel': hankel_result,
    }
