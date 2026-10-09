# Finite-Window Cyclic Arbitrage — Agent Memory

## Project purpose
Exact (no Monte Carlo) simulation of a cyclic arbitrage protocol in which N
arbitrageurs take turns removing their conditional expected weighted-markout
from a shared return process.  All random variables are coefficient vectors
over an orthonormal Gaussian basis; covariances are dot products.

## Repository layout
```
src/
  __init__.py          — empty package marker
  core_model.py        — ModelParams dataclass, basis helpers, initial coefficients
  cyclic_arbitrage.py  — weighted markout transform, projection, main update loop
  diagnostics.py       — descent identity checks, whiteness, square summability
  completeness.py      — fundamental loadings, H=I check, impact isolation
  stationary.py        — Toeplitz test, all-pass property, Hankel rank
tests/                 — (empty; add tests here)
exp/                   — experiment scripts
results/               — output artefacts
data/                  — (unused)
```

## Basis indexing (CRITICAL — must be consistent across all files)
| Range                        | Meaning                                      |
|------------------------------|----------------------------------------------|
| `0 … T-1`                    | `w_t` trader innovations, iid N(0,1)          |
| `T + i*T … T + i*T + T-1`   | `e_{y,i,t}` (sigma_i * this = y_t^(i))       |
| `T + M*T … T + M*T + d_0-1` | `xi_0[l]` initial state                       |
| `basis_size = T + M*T + d_0` |                                               |

Helper functions in `core_model.py`: `w_idx`, `y_idx`, `xi_idx`, `basis_size`.

## Key invariants
- `Cov(X, Y) = np.dot(c_X, c_Y)` — always true in coefficient space.
- `E[X | obs] = project_onto_rowspace(c_X, obs_mat)` via `scipy.linalg.lstsq`
  with `cond=1e-10`.
- Descent identity (pointwise):
  `‖z_t^(m+1)‖² = ‖z_t^(m)‖² − γ(2−γ)‖v_t^(m)‖²`
- Descent identity (aggregate): uses step-norm form.
- Square summability: `Σ_m ‖step_m‖² ≤ γ/(2−γ) · ‖Z^(0)‖²`.

## Admissibility condition
`abs(lambda_ * kappa_prime - kappa * lambda_prime) > 1e-10`
— checked in `ModelParams.__post_init__`.  Do NOT use parameters that make
this quantity exactly zero (e.g., lambda_=2, lambda_prime=1, kappa=1,
kappa_prime=0.5 all yield 0 and will raise AssertionError).

## Conventions
- `agent_i` is **0-indexed** everywhere.
- `rho_AC = lambda_ / (lambda_ - lambda_prime)` — computed as a property.
- The cyclic agent for round `m` is `m % N` (0-indexed).
- `X_history` and `Z_history` each have length `num_rounds + 1`
  (the +1 is the final state appended after the loop).
- `V_history` has length `num_rounds`.

## Dependencies
numpy, scipy (linalg, signal) — standard scientific Python stack.
No additional packages required.
