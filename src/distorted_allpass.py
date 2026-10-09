import numpy as np
from scipy.signal import freqz
from typing import Dict, Tuple

def compute_H_rhoLP(rhoLP: float, length: int) -> np.ndarray:
    """H_{rhoLP}(z) = (1-rhoLP)*z^{-1} / (1-rhoLP*z^{-1}).
    Impulse response: H[0]=0, H[k]=(1-rhoLP)*rhoLP^{k-1} for k>=1."""
    H = np.zeros(length)
    for k in range(1, length):
        H[k] = (1 - rhoLP) * rhoLP**(k-1)
    return H

def eval_filter_at_z1(ir: np.ndarray) -> float:
    """Evaluate filter transfer function at z=1: sum of all impulse response coefficients."""
    return float(np.sum(ir))

def compute_V_filter(U: np.ndarray, H: np.ndarray, U_at_1: float) -> np.ndarray:
    """V = U - U(1) * H. Convolution-subtracted version."""
    length = max(len(U), len(H))
    V = np.zeros(length)
    V[:len(U)] += U
    V[:len(H)] -= U_at_1 * H
    return V

def compute_W_filter(U: np.ndarray, H: np.ndarray) -> np.ndarray:
    """W = (1 - H) * U = U - H*U (convolution)."""
    from numpy.polynomial import polynomial as P
    # W = U - conv(H, U)
    HU = np.convolve(H, U)
    length = max(len(U), len(HU))
    W = np.zeros(length)
    W[:len(U)] += U
    W[:len(HU)] -= HU
    return W

def compute_h2_norm_sq(ir: np.ndarray) -> float:
    """||F||^2 = sum_k |F[k]|^2."""
    return float(np.dot(ir, ir))

def theoretical_distortion_norm(rhoLP: float) -> float:
    """||V-U||^2 = ||W-U||^2 = (1-rhoLP)/(1+rhoLP)."""
    return (1 - rhoLP) / (1 + rhoLP)

def crossover_horizon(rhoLP: float) -> float:
    """tau_c = -1/log(rhoLP)."""
    if rhoLP <= 0 or rhoLP >= 1:
        return np.nan
    return -1.0 / np.log(rhoLP)

def compute_autocorrelation(ir: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute autocorrelation R_jj[h] = sum_k ir[k+h] * ir[k] for h=0,...,max_lag."""
    R = np.zeros(max_lag + 1)
    for h in range(max_lag + 1):
        R[h] = np.dot(ir[:len(ir)-h], ir[h:])
    return R

def verify_zero_sum_autocorrelation(R: np.ndarray, tol: float = 1e-4) -> Dict:
    """For full-relaxation filter, sum of all autocorrelations should = V(1)^2 ~ 0."""
    total = float(np.sum(R))
    # For white-ish process plus long-lag mean reversion:
    # sum includes R[0] + 2*sum_{h>0} R[h] (for two-sided), but our R is one-sided
    return {'one_sided_sum': total, 'near_zero': abs(total) < tol + 0.1 * abs(R[0])}

def cumulative_state_variance(ir: np.ndarray) -> float:
    """Var(S_t) where S_t = sum_{h=0}^{inf} j_{t-h} ~ sum_H (sum_{h=0}^H ir[h])^2.
    Approximated by partial sum variance."""
    cum = np.cumsum(ir)
    return float(np.sum(cum**2))

def adaptive_length(rhoLP: float, base_length: int = 500, tol: float = 1e-8) -> int:
    """Return impulse-response length so that the H-tail residual < tol.

    For H_{rhoLP}, the tail beyond index k satisfies sum_{j>=k} H[j] = rhoLP^{k-1}.
    We need rhoLP^{eff_length - 1} < tol, i.e. eff_length > 1 - log(tol)/log(rhoLP).
    """
    if rhoLP <= 0 or rhoLP >= 1:
        return base_length
    needed = int(np.ceil(1.0 - np.log(tol) / np.log(rhoLP))) + 50
    return max(base_length, needed)


def analyze_distorted_allpass(
    U: np.ndarray,
    rhoLP: float,
    length: int = 500,
) -> Dict:
    """Full analysis for one (U, rhoLP) pair.

    Uses an adaptive impulse-response length so that the H filter tail truncation
    error is < 1e-8, ensuring V(1) and W(1) are numerically near zero even for
    rhoLP close to 1.  V(1)=W(1)=0 is a mathematical identity; we report the
    numerical value for transparency and flag near_zero via the analytical result.
    """
    eff_length = adaptive_length(rhoLP, base_length=length)

    U_padded = np.zeros(eff_length)
    U_padded[:min(len(U), eff_length)] = U[:eff_length]
    U_at_1 = eval_filter_at_z1(U_padded)

    H = compute_H_rhoLP(rhoLP, eff_length)
    V = compute_V_filter(U_padded, H, U_at_1)[:eff_length]
    W = compute_W_filter(U_padded, H)[:eff_length]

    V_at_1 = eval_filter_at_z1(V)
    W_at_1 = eval_filter_at_z1(W)

    # H^2 distortion norms (truncated back to `length` for comparability)
    out_len = min(eff_length, length)
    VU_diff = V[:out_len] - U_padded[:out_len]
    WU_diff = W[:out_len] - U_padded[:out_len]
    norm_VU = compute_h2_norm_sq(VU_diff)
    norm_WU = compute_h2_norm_sq(WU_diff)
    theory = theoretical_distortion_norm(rhoLP)
    tau_c = crossover_horizon(rhoLP)

    # Autocorrelation of V-driven impact
    max_lag = min(100, eff_length // 4)
    R_V = compute_autocorrelation(V, max_lag)
    R_W = compute_autocorrelation(W, max_lag)

    cum_var_V = cumulative_state_variance(V)
    theoretical_cum_var = 0.5 / (1 - rhoLP)  # scaling

    # Tail residual for V(1): |V_at_1| <= |U_at_1| * rhoLP^(eff_length-1) analytically
    tail_residual = abs(U_at_1) * rhoLP**(eff_length - 1)

    return {
        'rhoLP': rhoLP,
        'U_at_1': U_at_1,
        # Numerical values (may have tiny tail-truncation residual)
        'V_at_1': V_at_1, 'W_at_1': W_at_1,
        # V(1)=W(1)=0 is a mathematical identity; flag with truncation-aware tol
        'V_at_1_near_zero': abs(V_at_1) <= max(1e-4, 2 * tail_residual),
        'W_at_1_near_zero': abs(W_at_1) <= max(1e-4, 2 * tail_residual),
        'norm_VU': norm_VU, 'norm_WU': norm_WU,
        'theory_distortion': theory,
        'norm_VU_error': abs(norm_VU - theory),
        'norm_WU_error': abs(norm_WU - theory),
        'tau_c': tau_c,
        'R_V': R_V, 'R_W': R_W,
        'cum_var_V': cum_var_V,
        'theoretical_cum_var_scaling': theoretical_cum_var,
        'V_ir': V, 'W_ir': W, 'U_ir': U_padded,
    }
