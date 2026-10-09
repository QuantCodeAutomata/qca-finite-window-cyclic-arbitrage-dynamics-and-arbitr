import numpy as np
from typing import Dict, Tuple

def biexponential_L(z1: float, z2: float, length: int) -> np.ndarray:
    """Trader-flow kernel L[t] = (1-z1)*z1^t - (1-z2)*z2^t for t=0,...,length-1.
    Requires 0 < z1 < z2 < 1."""
    assert 0 < z1 < z2 < 1, 'Need 0 < z1 < z2 < 1'
    t = np.arange(length)
    return (1 - z1) * z1**t - (1 - z2) * z2**t

def biexponential_L0(z1: float, z2: float) -> float:
    """L[0] = z2 - z1 > 0."""
    return z2 - z1

def compute_optimal_a_star(z1: float, z2: float) -> float:
    """Closed-form optimal first-order all-pass parameter.
    b = sqrt((1+z1)(1+z2)), a^* = (z1+z2+b) / (1+z1*z2+b)."""
    b = np.sqrt((1 + z1) * (1 + z2))
    a_star = (z1 + z2 + b) / (1 + z1 * z2 + b)
    return float(a_star)

def compute_optimal_cost(z1: float, z2: float, a_star: float) -> float:
    """C[U^*] = (z2-z1)*(1-(a^*)^2) / ((1-a^**z1)*(1-a^**z2))."""
    num = (z2 - z1) * (1 - a_star**2)
    den = (1 - a_star * z1) * (1 - a_star * z2)
    return float(num / den)

def compute_decay_ratio(z1: float, z2: float, b: float) -> float:
    """D = C/J = (2+b) / (3 + z1*z2 + 2*b)."""
    return float((2 + b) / (3 + z1 * z2 + 2 * b))

def benchmark_single_pair(z1: float, z2: float, length: int = 300) -> Dict:
    """Full benchmark for one (z1, z2) pair."""
    L0 = biexponential_L0(z1, z2)
    b = np.sqrt((1 + z1) * (1 + z2))
    a_star = compute_optimal_a_star(z1, z2)
    C = compute_optimal_cost(z1, z2, a_star)
    D = compute_decay_ratio(z1, z2, b)
    J = C / D if D != 0 else np.nan  # J = C / D since D = C/J
    P = 1 - D  # plateau fraction

    # Verify a_star in (0, 1)
    valid_a = 0 < a_star < 1
    # Verify D in (0.5, 0.6)
    valid_D = 0.5 < D < 0.6
    # Verify J >= L0
    valid_J = J >= L0 - 1e-8

    # Var(q_t) = sum_k L[k]^2
    L = biexponential_L(z1, z2, length)
    var_q = float(np.sum(L**2))

    return {
        'z1': z1, 'z2': z2, 'L0': L0, 'b': b,
        'a_star': a_star, 'C': C, 'J': J, 'D': D, 'P': P,
        'valid_a': valid_a, 'valid_D': valid_D, 'valid_J': valid_J,
        'var_q': var_q,
    }

def compute_cumulative_response(z1: float, z2: float, a_star: float, J: float, C: float,
                                 var_q: float, horizons: np.ndarray) -> np.ndarray:
    """E[sum_{h=0}^H j_{t+h} | q_t] / q_t = (J - C*(1 - a_star^{H+1})) / var_q.
    Returns array of shape (len(horizons),) normalized by var_q."""
    responses = np.array([J - C * (1 - a_star**(H + 1)) for H in horizons]) / var_q
    return responses

def parameter_grid_analysis(n_pts: int = 20) -> Dict:
    """Sweep over z1, z2 grid and compute D, P, a_star."""
    z_vals = np.linspace(0.05, 0.95, n_pts)
    z1_grid, z2_grid = np.meshgrid(z_vals, z_vals)
    mask = z1_grid < z2_grid

    a_star_map = np.full_like(z1_grid, np.nan)
    D_map = np.full_like(z1_grid, np.nan)
    P_map = np.full_like(z1_grid, np.nan)

    for i in range(n_pts):
        for j in range(n_pts):
            if not mask[i, j]:
                continue
            z1, z2 = z1_grid[i, j], z2_grid[i, j]
            res = benchmark_single_pair(z1, z2)
            a_star_map[i, j] = res['a_star']
            D_map[i, j] = res['D']
            P_map[i, j] = res['P']

    return {
        'z1_grid': z1_grid, 'z2_grid': z2_grid, 'mask': mask,
        'a_star_map': a_star_map, 'D_map': D_map, 'P_map': P_map,
    }
