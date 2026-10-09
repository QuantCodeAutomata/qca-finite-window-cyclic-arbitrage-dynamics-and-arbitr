# qca-finite-window-cyclic-arbitrage-dynamics-and-arbitr

A Python implementation of the **Finite-Window Cyclic Arbitrage Dynamics and Arbitraged-Point Whitening** theory.

The code verifies six linked theoretical claims from the paper through numerically-exact coefficient-space linear algebra (no Monte Carlo required).

---

## Repository Structure

```
├── data/              # (empty — all data is synthetic, generated at runtime)
├── src/               # Core model implementations
│   ├── core_model.py              # Gaussian-basis economy construction
│   ├── cyclic_arbitrage.py        # Cyclic arbitrage rounds and descent identities (exp 1)
│   ├── completeness.py            # Aggregate informational completeness checks (exp 2)
│   ├── stationary.py              # Stationary-limit / Toeplitz-convergence analysis (exp 3)
│   ├── phase_economics.py         # Phase-selection overlap & cost functionals (exp 4)
│   ├── biexponential.py           # Closed-form biexponential benchmark (exp 5)
│   └── distorted_allpass.py       # Distorted all-pass tail analysis (exp 6)
├── exp/               # Experiment runner scripts
│   ├── run_exp1.py … run_exp6.py
│   └── run_all.py
├── tests/             # pytest suite (144 tests)
│   ├── test_core_model.py
│   ├── test_cyclic_arbitrage.py
│   ├── test_completeness.py
│   ├── test_diagnostics.py
│   └── test_filter_modules.py
├── results/           # Saved outputs: plots (PNG), metrics (JSON, RESULTS.md)
├── pytest.ini
├── AGENTS.md
└── README.md
```

---

## Experiments

| # | Title | Key claim verified |
|---|-------|--------------------|
| 1 | Finite-Window Cyclic Arbitrage Dynamics | Weighted-markout norm descent; whiteness & orthogonality at accumulation point |
| 2 | Aggregate Informational Completeness | H_i\*=I under M=N; x\*=y+j\*, j\* driven only by w and ξ₀ |
| 3 | Stationary-Limit / All-Pass Impact | Interior K\* becomes Toeplitz; normalized U approaches unit modulus |
| 4 | Phase Economics | C[I]=0; C[U\*]≥0.5 J[U\*] for overlap-maximising all-pass U\* |
| 5 | Biexponential Benchmark | 50–60 % decay band; optimal a\* in (0,1); plateau in (0.4, 0.5) |
| 6 | Distorted All-Pass Tails | V(1)=W(1)=0; distortion norm=(1−ρ)/(1+ρ); full long-run relaxation |

---

## Quick Start

```bash
# Install dependencies (all listed in requirements.txt)
pip install -r requirements.txt

# Run the full test suite
pytest

# Run all six experiments (saves plots + metrics to results/)
python exp/run_all.py
```

---

## Dependencies

All synthetic — no API key or market-data access is required.

Core: `numpy`, `scipy`, `matplotlib`, `seaborn`  
Optional diagnostics: `statsmodels`  
Testing: `pytest`

See `requirements.txt` for pinned versions.

---

## Results

After running `python exp/run_all.py` the `results/` directory will contain:

* `results/RESULTS.md` — summary table of all numeric outcomes
* `results/all_results.json` — machine-readable metrics
* `results/exp{1..6}_*.png` — diagnostic plots per experiment
