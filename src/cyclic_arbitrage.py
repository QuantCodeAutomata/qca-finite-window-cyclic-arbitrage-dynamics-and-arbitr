"""Cyclic arbitrage protocol in coefficient space.

Each round m assigns one arbitrageur (agent m mod N) who updates the
shared return process x^(m) by subtracting their conditional expectation
of the weighted markout z_t^(m).  The update is performed in Z-space and
x is recovered via the inverse transform.

All computations are exact linear-algebraic operations on coefficient
vectors; no Monte Carlo sampling is used.
"""

import numpy as np
from scipy.linalg import lstsq
from typing import Dict, List, Tuple

from .core_model import ModelParams, basis_size, w_idx, y_idx, xi_idx


# ---------------------------------------------------------------------------
# Weighted-markout transforms
# ---------------------------------------------------------------------------

def compute_weighted_markout(X: np.ndarray, rho_AC: float) -> np.ndarray:
    """Compute the weighted markout Z from the return process X.

    The transform is defined by the backward recursion:
        z_{T-1} = x_{T-1},
        z_t     = x_t + rho_AC * z_{t+1},  t = T-2, ..., 0.

    Equivalently z_t = sum_{h=0}^{T-1-t} rho_AC^h * x_{t+h}.

    Parameters
    ----------
    X : np.ndarray, shape (T, basis_size)
        Coefficient matrix for the return process.
    rho_AC : float
        Weighted-markout discount factor (lambda_ / (lambda_ - lambda_prime)).

    Returns
    -------
    Z : np.ndarray, shape (T, basis_size)
    """
    T = X.shape[0]
    Z = np.zeros_like(X)
    Z[T - 1] = X[T - 1]
    for t in range(T - 2, -1, -1):
        Z[t] = X[t] + rho_AC * Z[t + 1]
    return Z


def recover_X_from_Z(Z: np.ndarray, rho_AC: float) -> np.ndarray:
    """Recover the return process X from its weighted markout Z.

    Inverse of :func:`compute_weighted_markout`:
        x_{T-1} = z_{T-1},
        x_t     = z_t - rho_AC * z_{t+1},  t = T-2, ..., 0.

    Parameters
    ----------
    Z : np.ndarray, shape (T, basis_size)
    rho_AC : float

    Returns
    -------
    X : np.ndarray, shape (T, basis_size)
    """
    T = Z.shape[0]
    X = np.zeros_like(Z)
    X[T - 1] = Z[T - 1]
    for t in range(T - 2, -1, -1):
        X[t] = Z[t] - rho_AC * Z[t + 1]
    return X


# ---------------------------------------------------------------------------
# Information set and projection
# ---------------------------------------------------------------------------

def build_observation_matrix(
    X: np.ndarray, p: ModelParams, agent_i: int, t: int
) -> np.ndarray:
    """Construct the observation matrix for agent agent_i's filtration at time t.

    The filtration F_t^(agent_i) contains:
        • x_tau^(m)    for tau = 0, ..., t-1   (public return observations)
        • y_tau^(i)    for tau = 0, ..., t-1   (private fundamental signals)

    Each row is a coefficient vector of length basis_size(p).

    Parameters
    ----------
    X : np.ndarray, shape (T, basis_size)
        Current coefficient matrix of the return process x^(m).
    p : ModelParams
    agent_i : int
        Agent index (0-indexed, cycles through 0, ..., N-1).
    t : int
        Current time step; observations are for tau < t.

    Returns
    -------
    obs_mat : np.ndarray, shape (2*t, basis_size)   (empty (0, B) if t == 0)
    """
    B = basis_size(p)
    if t == 0:
        return np.zeros((0, B))

    rows: List[np.ndarray] = []

    # Public observations: x_tau^(m) for tau < t
    for tau in range(t):
        rows.append(X[tau, :].copy())

    # Private observations: y_tau^(i) for tau < t
    # The coefficient vector of y_tau^(i) = sigma_i * e_{y,i,tau}
    for tau in range(t):
        row = np.zeros(B)
        row[y_idx(agent_i, tau, p)] = p.sigma_y[agent_i]
        rows.append(row)

    return np.array(rows)  # shape (2*t, B)


def project_onto_rowspace(z: np.ndarray, obs_mat: np.ndarray) -> np.ndarray:
    """Orthogonally project coefficient vector z onto the row-space of obs_mat.

    The row-space of obs_mat equals the column-space of obs_mat^T.  We solve
        min_w  ||obs_mat^T @ w - z||_2
    and return obs_mat^T @ w, which is the orthogonal projection of z onto
    col(obs_mat^T) = row(obs_mat).

    Parameters
    ----------
    z : np.ndarray, shape (basis_size,)
    obs_mat : np.ndarray, shape (n_obs, basis_size)

    Returns
    -------
    proj : np.ndarray, shape (basis_size,)
    """
    if obs_mat.shape[0] == 0:
        return np.zeros_like(z)
    w, _, _, _ = lstsq(obs_mat.T, z, cond=1e-10)
    return obs_mat.T @ w


# ---------------------------------------------------------------------------
# Main arbitrage loop
# ---------------------------------------------------------------------------

def run_arbitrage_rounds(
    p: ModelParams,
    num_rounds: int,
    initial_X: np.ndarray,
) -> Dict:
    """Execute cyclic arbitrage rounds in coefficient space.

    At each round m:
    1. Compute Z^(m) = weighted-markout of X^(m).
    2. For each time t, project Z^(m)[t] onto agent (m mod N)'s filtration
       to obtain the conditional expectation V^(m)[t].
    3. Update: Z^(m+1) = Z^(m) - gamma * V^(m).
    4. Recover X^(m+1) = inverse weighted-markout of Z^(m+1).

    The descent identity guarantees
        ||Z^(m+1)||^2 = ||Z^(m)||^2 - gamma*(2-gamma)*||V^(m)||^2,
    ensuring monotone decrease of ||Z^(m)||^2.

    Parameters
    ----------
    p : ModelParams
    num_rounds : int
        Total number of update rounds to perform.
    initial_X : np.ndarray, shape (T, basis_size(p))
        Starting coefficient matrix X^(0).

    Returns
    -------
    result : dict with keys:
        X_history  : list of (T, B) arrays, length num_rounds + 1
        Z_history  : list of (T, B) arrays, length num_rounds + 1
        V_history  : list of (T, B) arrays, length num_rounds
        norms_Z    : np.ndarray, shape (num_rounds,)  — ||Z^(m)||^2
        norms_step : np.ndarray, shape (num_rounds,)  — ||Z^(m+1)-Z^(m)||^2
        norms_V    : np.ndarray, shape (num_rounds,)  — ||V^(m)||^2
        params     : ModelParams
    """
    X = initial_X.copy()
    rho = p.rho_AC
    T = p.T

    Z_history: List[np.ndarray] = []
    X_history: List[np.ndarray] = []
    V_history: List[np.ndarray] = []
    norms_Z: List[float] = []
    norms_step: List[float] = []
    norms_V: List[float] = []

    for m in range(num_rounds):
        agent_i = m % p.N  # 0-indexed cyclic agent

        Z = compute_weighted_markout(X, rho)
        Z_history.append(Z.copy())
        X_history.append(X.copy())

        # Conditional expectations V^(m)[t] = E[z_t^(m) | F_t^(agent_i)]
        V = np.zeros_like(Z)
        for t in range(T):
            obs_mat = build_observation_matrix(X, p, agent_i, t)
            V[t] = project_onto_rowspace(Z[t], obs_mat)

        V_history.append(V.copy())

        # Z-space update: subtract gamma-scaled conditional expectation
        Z_new = Z - p.gamma * V

        # Recover return process from updated weighted markout
        X = recover_X_from_Z(Z_new, rho)

        norms_Z.append(float(np.sum(Z ** 2)))
        norms_step.append(float(np.sum((Z_new - Z) ** 2)))
        norms_V.append(float(np.sum(V ** 2)))

    # Append final state
    Z_final = compute_weighted_markout(X, rho)
    Z_history.append(Z_final.copy())
    X_history.append(X.copy())

    return {
        'X_history': X_history,
        'Z_history': Z_history,
        'V_history': V_history,
        'norms_Z': np.array(norms_Z),
        'norms_step': np.array(norms_step),
        'norms_V': np.array(norms_V),
        'params': p,
    }


def extract_accumulation_point(
    result: Dict, residue: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the accumulation point from a phase-aligned subsequence.

    Selects the last round index m with m mod N == residue, which gives the
    phase-aligned iterate within the N-cycle.

    Parameters
    ----------
    result : dict
        Output of :func:`run_arbitrage_rounds`.
    residue : int
        Target residue class (0 <= residue < N).

    Returns
    -------
    X_star : np.ndarray, shape (T, basis_size)
    Z_star : np.ndarray, shape (T, basis_size)
    """
    N = result['params'].N
    Z_hist = result['Z_history']
    X_hist = result['X_history']

    indices = [m for m in range(len(Z_hist) - 1) if m % N == residue]
    if not indices:
        return X_hist[-1], Z_hist[-1]

    last_idx = indices[-1]
    return X_hist[last_idx], Z_hist[last_idx]
