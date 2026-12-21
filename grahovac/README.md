# Grahovac inverse-Lamperti toolkit

This folder contains an experimental implementation of the Grahovac
inverse-Lamperti construction for self-similar and multifractal processes.
It estimates a scaling Lévy process \(L(s)\) from sample trajectories
\(X(t)\), then constructs

\[
\log |Y(s)| = L(s) + \log |X(e^s)|,\qquad s=\log(t).
\]

The resulting process \(Y(s)\) is intended to be stationary in log-time.
The scripts support synthetic tests and a complete numerical pipeline from
sample trajectories to recovered stationary trajectories.

## Method

The pipeline has five stages:

1. **Estimate numerical grids**  
   Choose a spatial grid `x_grid`, frequency grid `theta_grid`, and
   log-time grid `s_grid` from the sample distribution.

2. **Compute the Complex Empirical Mellin Transform (CEMT)**  
   Average \( |X(t)|^{c-1}e^{i\theta\log|X(t)|} \) over paths.

3. **Extract the scaling exponent**  
   Estimate the real and imaginary scaling exponents
   \(\psi(c+i\theta)\) from regressions in log-time.

4. **Invert to increment CDFs**  
   Convert \(\psi\) into step-dependent CDFs for increments
   \(\Delta L_k=L(s_{k+1})-L(s_k)\).

5. **Simulate and transform**  
   Sample Lévy trajectories by inverse-CDF sampling, then apply the
   inverse-Lamperti construction to recover \(Y(s)\).

## Files

| File | Purpose |
|---|---|
| `compute_Y_from_X.py` | Main CEMT, exponent extraction, Lévy sampling, and single-series \(Y(s)\) pipeline |
| `compute_multiY_from_multiX.py` | Coupled multi-series inverse-Lamperti pipeline |
| `estimate_grids.py` | Spatial/frequency grid estimation and SNR-based frequency cutoffs |
| `cdf_integrations.py` | FFT, Gil-Pelaez, Gauss-Legendre phase extraction, and Tikhonov CDF inversion |
| `cdf_refinements.py` | Guarded CDF inversion and two-pass spatial refinement |
| `regime_guard.py` | Detects near-deterministic exponents and avoids artificial Fourier-inversion spread |
| `levy_copula_qmc.py` | Gaussian, Student-t, independence, MC, and Sobol copula coupling |
| `classic_processes.py` | Synthetic process generators and analytical exponents |
| `test_battery.py` | Numerical tests for inversion, sampling, exponent extraction, and drift sign |
| `test_on_self_similar.py` | End-to-end Brownian/Cauchy/multifractal benchmark |
| `test_psi_tru_vs_psi_hat.py` | Compares estimated and analytical scaling exponents |

## Requirements

Use Python 3.10 or newer. The package dependencies include:

- NumPy
- SciPy
- Matplotlib

From the repository root, install the project requirements with:

```bash
python -m pip install -r requirements.txt
```

## Quick start

### Connect to github
```bash
eval `ssh-agent -s`
ssh-add ~/.ssh/github_key
git pull origin master
git push origin master
```

### Start using the code
The modules use local imports and are easiest to run from this folder:

```bash
cd grahovac
python test_on_self_similar.py
```

The script can generate Brownian, Cauchy, alpha-stable, Brownian
multifractal, or planted-pair examples. Set `process_mode` near the top of
[`test_on_self_similar.py`](test_on_self_similar.py) and run it again.

For a single-series numerical pipeline, the central calls are:

```python
import numpy as np

from compute_Y_from_X import (
    compute_cemt,
    extract_psi,
    sample_levy_process,
    compute_L_multifractal_dilation,
)
from estimate_grids import estimate_fft_grids_timerange
from cdf_refinements import compute_increment_cdf_guarded
from cdf_integrations import compute_increment_cdf_fft_gil_pelaez

grid = estimate_fft_grids_timerange(
    X,
    t_grid,
    times_used,
    N_fft=2048,
    is_heavy_tailed=False,
)

theta_grid = grid["theta_grid"]
theta_max = grid["theta_max"]
frequency_mask = abs(theta_grid) <= theta_max
s_grid = grid["s_grid"][times_used]
t_used = t_grid[times_used]

M_hat = np.zeros((len(theta_grid), len(times_used)), dtype=complex)
M_hat[frequency_mask, :] = compute_cemt(
    X[:, times_used],
    theta_grid[frequency_mask],
    c=1.0,
)

psi_hat = np.zeros(len(theta_grid), dtype=complex)
psi_hat[frequency_mask] = extract_psi(
    M_hat[frequency_mask, :],
    t_used,
    c=1.0,
    noise_floor=grid["noise_floor"],
)

cdfs, x_grid = compute_increment_cdf_guarded(
    compute_increment_cdf_fft_gil_pelaez,
    psi_hat,
    theta_grid,
    s_grid,
)

L_paths = sample_levy_process(
    cdfs,
    x_grid,
    s_grid,
    N_paths=1000,
)

Y, log_abs_Y, sign_Y = compute_L_multifractal_dilation(
    X[:, times_used],
    t_used,
    L_paths,
    s_grid,
)
```

## Coupled series

Use `levy_copula_qmc.py` when several Lévy processes must be sampled together.
Each series retains its own CDF and spatial grid while coupled uniforms
introduce co-jumps or shared increments.

```python
from levy_copula_qmc import CouplingConfig, sample_coupled_levy_processes

config = CouplingConfig(
    copula="student_t",
    sampling="qmc_sobol",
    rho=0.7,
    df=5.0,
    seed=123,
)

# A list of (CDFs_i, x_grid_i) pairs, one pair per series.
L_paths = sample_coupled_levy_processes(
    series_specs,
    s_grid,
    N_paths=1000,
    config=config,
)
```

The same list can be passed to
`compute_multiY_from_multiX.compute_multiY_from_multiX`; the supported
copula families are Gaussian, Student-t, and independence. MC and Sobol
sampling modes are available.

## Running tests

Run the standalone test battery from the folder:

```bash
cd grahovac
python test_battery.py
python test_on_self_similar.py
python test_psi_tru_vs_psi_hat.py
python compute_multiY_from_multiX.py
```

The scripts print diagnostics and, where applicable, display Matplotlib
plots.

## Domain conventions

- Trajectories are represented as `(N_paths, K_times)`.
- `t_grid` should satisfy `t >= 1.0`.
- `s_grid` is `log(t_grid)` and should satisfy `s >= 0.0`.
- `theta_grid` is sorted or suitable for sorting internally.
- `x_grid` and CDF rows correspond one-to-one for every increment.
- Zero-valued or invalid samples are excluded from log-magnitude calculations.
- Numerical CDFs are sanitized to monotonicity and clipped to `[0, 1]`.

`c=1.0` is the conventional Mellin shift in the CEMT examples, while
`c_shift=0.0` is used in some multi-series experiments.

## Numerical diagnostics

Useful checks include:

- convergence of `psi_hat` to an analytical `psi_true`;
- stability of CDF quantiles as the spatial grid is refined;
- mean and variance of cumulative Lévy increments;
- stationarity of median and IQR of `log|Y(s)|` over log-time;
- consistency between true and estimated exponents in synthetic benchmarks.

The inverse-Lamperti result is overflow-safe in linear representation:
`log_abs_Y` retains the full log magnitude, and `Y`/`Y_lin` applies clipping
before exponentiation.
