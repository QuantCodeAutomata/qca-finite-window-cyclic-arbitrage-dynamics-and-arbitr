"""Core model definitions for the finite-window cyclic arbitrage experiment.

All random variables are represented as coefficient vectors over an orthonormal
Gaussian basis.  Covariances are computed as dot products; conditional
expectations are orthogonal projections via least-squares.

Basis layout
------------
Indices  0 … T-1            : w_t  (trader innovations, iid N(0,1))
Indices  T + i*T … T+i*T+T-1: y_t^(i) stored as sigma_i * e_{y,i,t}  (i 0-indexed)
Indices  T+M*T … T+M*T+d_0-1: xi_0[l]  (initial-state components)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelParams:
    """Parameters for the finite-window cyclic arbitrage model.

    Attributes
    ----------
    T : int
        Time horizon (number of periods).
    N : int
        Number of arbitrageurs participating in the cyclic protocol.
    M : int
        Number of fundamental signal components (must satisfy M >= N).
    d_0 : int
        Dimension of the initial latent state xi_0.
    lambda_ : float
        Primary price-impact parameter.
    lambda_prime : float
        Secondary price-impact parameter (0 < lambda_prime < lambda_).
    gamma : float
        Gradient-descent step size / damping factor, in (0, 1].
    kappa : float
        Kernel amplitude at lag 0.
    kappa_prime : float
        Kernel amplitude at lag 1 (determines G filter).
    sigma_y : List[float]
        Standard deviations of the M fundamental components (length M).
    rho_L : float
        AR coefficient for the trader-flow filter Lbar (|rho_L| < 1).
    filter_scale : float
        Overall scale of the Lbar filter (default 1.0).
    """

    T: int
    N: int
    M: int
    d_0: int
    lambda_: float
    lambda_prime: float
    gamma: float
    kappa: float
    kappa_prime: float
    sigma_y: List[float]
    rho_L: float
    filter_scale: float = 1.0

    @property
    def rho_AC(self) -> float:
        """Autocorrelation coefficient derived from impact parameters."""
        return self.lambda_ / (self.lambda_ - self.lambda_prime)

    def __post_init__(self):
        assert 0 < self.lambda_prime < self.lambda_, \
            "Need 0 < lambda_prime < lambda_"
        assert 0 < self.gamma <= 1, \
            "Damping gamma must be in (0, 1]"
        assert abs(self.lambda_ * self.kappa_prime - self.kappa * self.lambda_prime) > 1e-10, \
            "Admissibility condition violated"
        assert self.T >= 1 and self.N >= 1 and self.M >= self.N, \
            "Need T>=1, N>=1, M>=N"
        assert len(self.sigma_y) == self.M, \
            "sigma_y must have length M"
        assert abs(self.rho_L) < 1, \
            "Need |rho_L| < 1 for stability"


# ---------------------------------------------------------------------------
# Basis-index helpers
# ---------------------------------------------------------------------------

def basis_size(p: ModelParams) -> int:
    """Total number of independent Gaussian basis elements.

    Layout: T (trader innovations) + M*T (fundamentals) + d_0 (initial state).
    """
    return p.T + p.M * p.T + p.d_0


def w_idx(t: int, p: ModelParams) -> int:
    """Basis index for trader innovation w_t (0-indexed time t)."""
    return t


def y_idx(i: int, t: int, p: ModelParams) -> int:
    """Basis index for the normalised fundamental basis element e_{y,i,t}.

    Parameters
    ----------
    i : int
        Fundamental component index (0-indexed, 0 <= i < M).
    t : int
        Time index (0 <= t < T).
    """
    return p.T + i * p.T + t


def xi_idx(l: int, p: ModelParams) -> int:
    """Basis index for initial-state component xi_0[l] (0-indexed l)."""
    return p.T + p.M * p.T + l


# ---------------------------------------------------------------------------
# Filter and kernel helpers
# ---------------------------------------------------------------------------

def compute_L_coeffs(p: ModelParams, length: int) -> np.ndarray:
    """Impulse response of the trader-flow filter L = (1 - z^{-1}) * Lbar.

    Lbar is the AR(1) filter with coefficient rho_L and scale filter_scale:
        Lbar[k] = filter_scale * rho_L^k.

    The first-difference gives:
        L[0]  = filter_scale
        L[k]  = filter_scale * rho_L^{k-1} * (rho_L - 1),  k >= 1.

    Parameters
    ----------
    p : ModelParams
    length : int
        Number of coefficients to compute.

    Returns
    -------
    L : np.ndarray, shape (length,)
    """
    c = p.filter_scale
    r = p.rho_L
    L = np.zeros(length)
    L[0] = c
    for k in range(1, length):
        L[k] = c * r ** (k - 1) * (r - 1)
    return L


def compute_K1(p: ModelParams) -> np.ndarray:
    """Compute the causal convolution K1 = G * L.

    The G filter has the two-tap impulse response
        G[0] = kappa,  G[1] = -(kappa - kappa'),  G[k] = 0 for k > 1,
    so the convolution yields:
        K1[k] = kappa * L[k] - (kappa - kappa') * L[k-1],  with L[-1] = 0.

    Returns
    -------
    K1 : np.ndarray, shape (T,)
    """
    L = compute_L_coeffs(p, p.T)
    K1 = np.zeros(p.T)
    K1[0] = p.kappa * L[0]
    for k in range(1, p.T):
        K1[k] = p.kappa * L[k] - (p.kappa - p.kappa_prime) * L[k - 1]
    return K1


# ---------------------------------------------------------------------------
# Initial coefficient matrix
# ---------------------------------------------------------------------------

def build_initial_coefficients(p: ModelParams) -> np.ndarray:
    """Build the coefficient matrix X1 of shape (T, basis_size) for x^(1).

    Each row X1[t, :] is the coefficient vector of x_t^(1) in the orthonormal
    Gaussian basis.  The decomposition is:

        x_t^(1) = sum_{i=0}^{M-1} sigma_i * e_{y,i,t}         (fundamentals)
                  + sum_{tau=0}^{t} K1[t-tau] * e_{w,tau}      (trader-flow impact)
                  + sum_{l=0}^{d_0-1} R1[t,l] * xi_0[l]        (initial state)

    where R1[t, l] = kappa_prime * rho_L^t (decaying initial-state loading).

    Returns
    -------
    X : np.ndarray, shape (T, basis_size(p))
    """
    B = basis_size(p)
    K1 = compute_K1(p)
    X = np.zeros((p.T, B))

    for t in range(p.T):
        # --- Fundamental components -------------------------------------------
        for i in range(p.M):
            # sigma_i coefficient on the normalised basis element e_{y,i,t}
            X[t, y_idx(i, t, p)] = p.sigma_y[i]

        # --- Trader-flow impact -----------------------------------------------
        for tau in range(t + 1):
            X[t, w_idx(tau, p)] += K1[t - tau]

        # --- Initial-state loading --------------------------------------------
        for l in range(p.d_0):
            X[t, xi_idx(l, p)] = p.kappa_prime * p.rho_L ** t

    return X
