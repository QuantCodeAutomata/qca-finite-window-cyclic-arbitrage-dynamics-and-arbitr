import numpy as np
from scipy.signal import freqz, lfilter
from scipy.optimize import minimize_scalar
from typing import Tuple, Dict, List, Optional

def compute_L_from_params(rho_L: float, scale: float, length: int) -> np.ndarray:
    """Compute trader-flow filter L = (1-z^{-1}) * Lbar, Lbar[k] = scale * rho_L^k.
    L[0] = scale, L[k] = scale * rho_L^{k-1} * (rho_L - 1) for k >= 1."""
    L = np.zeros(length)
    L[0] = scale
    for k in range(1, length):
        L[k] = scale * rho_L**(k-1) * (rho_L - 1)
    return L

def compute_Ltilde(L: np.ndarray) -> np.ndarray:
    """Factor L = (1 - z^{-1}) * Ltilde by polynomial long division.
    Ltilde[k] = sum_{j=0}^{k} L[j] (causal integration of L)."""
    return np.cumsum(L)

def compute_first_order_allpass_ir(a: float, length: int) -> np.ndarray:
    """Impulse response of U_a(z) = (a - z^{-1}) / (1 - a*z^{-1}).
    Coefficients: U[0] = a, U[k] = (a^2 - 1) * a^{k-1} for k >= 1.
    For |a| < 1, this is stable."""
    U = np.zeros(length)
    U[0] = a
    for k in range(1, length):
        U[k] = (a**2 - 1) * a**(k-1)
    return U

def overlap_functional(U: np.ndarray, L: np.ndarray) -> float:
    """J[U] = sum_{k>=0} U[k] * L[k] (inner product of filter coefficients)."""
    min_len = min(len(U), len(L))
    return float(np.dot(U[:min_len], L[:min_len]))

def cost_functional(U: np.ndarray, Ltilde: np.ndarray) -> float:
    """C[U] = -sum_{k>=0} Ltilde[k] * U[k+1].
    Implements equation: C[U] = -<Ltilde, U_shifted_by_1>."""
    # U_shifted: U[k+1] for k=0,1,...
    min_len = min(len(Ltilde), len(U) - 1)
    return -float(np.dot(Ltilde[:min_len], U[1:min_len+1]))

def verify_allpass(U: np.ndarray, n_freq: int = 512, tol: float = 1e-6) -> Dict:
    """Check |U(e^{iw})| = 1 for all w."""
    w, H = freqz(U, 1.0, worN=n_freq)
    modulus = np.abs(H)
    max_err = np.max(np.abs(modulus - 1.0))
    return {'max_error': max_err, 'passed': max_err < tol}

def optimize_first_order_allpass(L: np.ndarray, Ltilde: np.ndarray, length: int = 200) -> Dict:
    """Find a* in [0,1) maximizing J[U_a] by grid search + golden section."""
    def neg_J(a):
        U = compute_first_order_allpass_ir(a, length)
        return -overlap_functional(U, L)

    # Grid search
    a_grid = np.linspace(0, 0.99, 200)
    J_grid = np.array([-neg_J(a) for a in a_grid])
    best_idx = np.argmax(J_grid)

    # Refine with golden section
    a_lo = max(0, a_grid[best_idx] - 0.05)
    a_hi = min(0.9999, a_grid[best_idx] + 0.05)
    result = minimize_scalar(neg_J, bounds=(a_lo, a_hi), method='bounded')
    a_star = result.x
    U_star = compute_first_order_allpass_ir(a_star, length)
    J_star = overlap_functional(U_star, L)
    C_star = cost_functional(U_star, Ltilde)

    return {
        'a_star': a_star,
        'J_star': J_star,
        'C_star': C_star,
        'ratio_C_over_J': C_star / J_star if J_star != 0 else np.nan,
        'J_grid': J_grid,
        'a_grid': a_grid,
    }

def evaluate_phase_candidates(
    L: np.ndarray, Ltilde: np.ndarray,
    a_values: List[float], length: int = 200
) -> List[Dict]:
    """Evaluate J, C, and C/J for each first-order all-pass candidate."""
    results = []
    L0 = L[0]
    for a in a_values:
        U = compute_first_order_allpass_ir(a, length)
        J = overlap_functional(U, L)
        C = cost_functional(U, Ltilde)
        ratio = C / J if abs(J) > 1e-12 else np.nan
        allpass_check = verify_allpass(U, tol=1e-4)
        results.append({
            'a': a, 'J': J, 'C': C, 'ratio': ratio,
            'allpass_max_err': allpass_check['max_error'],
            'L0': L0,
        })
    return results
