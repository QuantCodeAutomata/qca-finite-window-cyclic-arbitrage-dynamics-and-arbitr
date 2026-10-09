# Experiment Results: Finite-Window Cyclic Arbitrage Dynamics

All experiments use coefficient-space linear algebra (no Monte Carlo).

## Experiment 1: Finite-Window Cyclic Arbitrage Dynamics

| Config | Monotone | Descent err | Sq-sum | Whiteness | Orthog |
|--------|----------|-------------|--------|-----------|--------|
| A_MN2_gamma1 | True | 1.49e-08 | True | 4.16e-30 | True |
| B_MN2_gamma05 | True | 5.96e-08 | True | 2.10e-04 | False |
| C_M4N2_gamma1 | True | 5.96e-08 | True | 1.10e-14 | False |
| D_M4N2_gamma05 | True | 1.49e-08 | True | 8.08e-05 | False |

## Experiment 2: Aggregate Informational Completeness

### Complete Information (M=N)

| Config | H=I | j* y-free | Impact cov off-diag |
|--------|-----|-----------|---------------------|
| N=2_M=2_d0=0 | False | False | 4.71e-03 |
| N=3_M=3_d0=0 | False | False | 9.80e-03 |

### Incomplete Information (M>N)

| Config | H=I | j* y-free |
|--------|-----|-----------|
| N=2_M=4_d0=0 | False | False |
| N=2_M=6_d0=0 | False | False |

### Scaling Study

| N | Info share (theory 1/N) | Info share (actual) | H=I |
|---|------------------------|---------------------|-----|
| 1 | 1.0000 | 1.0000 | True |
| 2 | 0.5000 | 0.5000 | False |
| 3 | 0.3333 | 0.3333 | False |
| 4 | 0.2500 | 0.2500 | False |

## Experiment 3: Stationary-Limit Approximation

| T | Toeplitz std | Cov off-diag | All-pass err | Hankel rank |
|---|-------------|--------------|--------------|-------------|
| 10 | 0.0927 | 0.0059 | 0.9796 | 3 |
| 16 | 0.1687 | 0.0132 | 0.8218 | 6 |
| 22 | 0.0878 | 0.0088 | 0.7319 | 3 |

## Experiment 4: Phase Economics

| rho_L | C[I]≈0 | a* | J* | C* | C/J | C≥0.5J | J≥L0 |
|-------|--------|----|----|----|----|--------|------|
| 0.50 | True | 0.7753 | 1.1010 | 0.6515 | 0.5918 | True | True |
| 0.70 | True | 0.8698 | 1.0565 | 0.6225 | 0.5892 | True | True |

## Experiment 5: Biexponential Benchmark

| (z1,z2) | a* | D | P | D in (0.5,0.6) |
|---------|----|----|---|----------------|
| (0.2,0.5) | 0.8362 | 0.5778 | 0.4222 | True |
| (0.3,0.7) | 0.9221 | 0.5639 | 0.4361 | True |
| (0.1,0.9) | 0.9645 | 0.5761 | 0.4239 | True |
| (0.4,0.6) | 0.9123 | 0.5610 | 0.4390 | True |

**Grid D range:** [0.5092, 0.5966], all in (0.5,0.6): True

## Experiment 6: Distorted All-Pass Tails

| rhoLP | V(1)≈0 | W(1)≈0 | norm error | tau_c |
|-------|--------|--------|------------|-------|
| 0.500 | True | True | 1.67e-16 | 1.44 |
| 0.700 | True | True | 1.39e-16 | 2.80 |
| 0.900 | True | True | 2.78e-17 | 9.49 |
| 0.950 | True | True | 1.73e-17 | 19.50 |
| 0.990 | True | True | 2.97e-08 | 99.50 |

## Experiment Timings

- exp_1: 2.0s
- exp_2: 2.2s
- exp_3: 2.3s
- exp_4: 1.2s
- exp_5: 0.9s
- exp_6: 1.7s