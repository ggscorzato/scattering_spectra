"""
Standalone diagnostic test suite to isolate issues in:
1. CDF inversion & Pass 1 / Pass 2 spatial grid refinement
   (`compute_increment_cdf_fft`, `_invert_on_custom_x_grid`, `_build_frequency_window`)
2. Lévy path sampler (`sample_levy_process`)
3. Step-by-step increment behavior and `psi_true` vs. `psi_hat` comparison
   on the actual `s_grid` / `theta_grid` from your pipeline.

Adjust the module import name below if your file is named `compute_Y_from_X.py`
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ndtr

from compute_Y_from_X import (
    compute_cemt,
    extract_psi,
    sample_levy_process,
    compute_L_multifractal_dilation,
)
from classic_processes import gen_cauchy, grahovac_psi_cauchy
from estimate_grids import estimate_fft_grids_timerange
from cdf_refinements import (compute_increment_cdf_guarded, estimate_x_grid_from_psi)
from cdf_integrations import (compute_increment_cdf_fft,
                              compute_increment_cdf_fft_gil_pelaez, 
                              compute_increment_cdf_fft_phase_gl, 
                              compute_increment_cdf_fft_tikhonov)
from regime_guard import is_near_deterministic_exponent, build_deterministic_step_cdfs


def _cdf_quantile(cdf_row, x_grid, q):
    """Linearly interpolated quantile x at probability level q in [0, 1]."""
    c_mono = np.maximum.accumulate(np.clip(np.asarray(cdf_row, dtype=float), 0.0, 1.0))
    cdf_u, idx_u = np.unique(c_mono, return_index=True)
    x_u = np.asarray(x_grid, dtype=float)[idx_u]
    if cdf_u.size == 1:
        return float(x_u[0])
    return float(np.interp(q, cdf_u, x_u))


def test_1_cdf_inversion_known_exponents():
    """
    Tests `compute_increment_cdf_fft*` on known analytical characteristic
    exponents using a single step ds = 0.1:
      A) Gaussian increment: psi(theta) = -0.5 * theta^2  =>  dL ~ N(0, 0.1)
      B) Pure deterministic shift: psi(theta) = 1j * theta => dL = 0.1 a.s.
    """
    print("\n=== TEST 1: CDF Inversion Against Known Analytical Exponents ===")
    theta_grid = np.linspace(-5.0, 5.0, 2048)
    s_test = np.array([0.0, 0.1])  # single step ds = 0.1
    ds = float(s_test[1] - s_test[0])

    # A) Gaussian exponent: E[exp(i * theta * dL)] = exp(ds * (-0.5 * theta^2))
    psi_gauss = -0.5 * (theta_grid ** 2)
    for label, x_init, two_pass in [
        ("x_grid=None, two_pass=False", None, False),
        ("x_grid=None, two_pass=True", None, True),
        ("x_grid=linspace(-2,2), two_pass=True", np.linspace(-2.0, 2.0, 2048), True),
    ]:
        cdf_g, x_g = compute_increment_cdf_guarded(
            compute_increment_cdf_fft_gil_pelaez,
            psi_gauss,
            theta_grid,
            s_test,
            x_grid=x_init,
            c=0.0,
            taper_fraction=0.25,
            two_pass=two_pass,
            mass_quantiles=(0.005, 0.995),
            pad_frac=0.05,
            use_regime_guard=False,
        )
        med_g = _cdf_quantile(cdf_g[0], x_g, 0.5)
        q05_g = _cdf_quantile(cdf_g[0], x_g, 0.05)
        q95_g = _cdf_quantile(cdf_g[0], x_g, 0.95)
        expected_std = np.sqrt(ds)
        expected_q05 = expected_std * (-1.6448536269514722)
        expected_q95 = expected_std * (+1.6448536269514722)
        dx_g = float(np.median(np.diff(x_g)))
        print(
            f"[Gaussian | {label}] bounds=[{x_g[0]:.3f}, {x_g[-1]:.3f}], dx={dx_g:.4f}, "
            f"cdf_ends=({cdf_g[0,0]:.4f}, {cdf_g[0,-1]:.4f}) | "
            f"med={med_g:.4f} (exp 0.0000), "
            f"[q05,q95]=[{q05_g:.4f}, {q95_g:.4f}] (exp [{expected_q05:.4f}, {expected_q95:.4f}])"
        )

    # B) Pure shift exponent: E[exp(i * theta * dL)] = exp(ds * (1j * theta)) => dL = ds
    psi_shift = 1j * theta_grid
    cdf_s, x_s = compute_increment_cdf_guarded(
        compute_increment_cdf_fft_gil_pelaez,
        psi_shift,
        theta_grid,
        s_test,
        x_grid=np.linspace(-2.0, 2.0, 2048),
        c=0.0,
        taper_fraction=0.25,
        two_pass=True,
        mass_quantiles=(0.005, 0.995),
        pad_frac=0.05,
        use_regime_guard=False,
    )
    med_s = _cdf_quantile(cdf_s[0], x_s, 0.5)
    q05_s = _cdf_quantile(cdf_s[0], x_s, 0.05)
    q95_s = _cdf_quantile(cdf_s[0], x_s, 0.95)
    print(
        f"[Pure Shift ds={ds:.2f}] bounds=[{x_s[0]:.3f}, {x_s[-1]:.3f}], "
        f"cdf_ends=({cdf_s[0,0]:.4f}, {cdf_s[0,-1]:.4f}) | "
        f"med={med_s:.4f} (exp {ds:.4f}), [q05,q95]=[{q05_s:.4f}, {q95_s:.4f}]"
    )


def test_2_sampler_isolation_known_cdf():
    """
    Bypasses Fourier inversion completely by feeding exact Gaussian CDFs
    into `sample_levy_process` along a realistic `s_grid` and checking
    whether cumulative mean and variance match analytical expectations.
    """
    print("\n=== TEST 2: `sample_levy_process` Isolation With Exact CDFs ===")
    s_grid = np.linspace(0.0, np.log(10.0), 100)
    delta_s = np.diff(s_grid)
    x_grid = np.linspace(-5.0, 5.0, 4096)

    # Exact increments dL_k ~ N(mu_step * ds_k, var_step * ds_k)
    mu_rate = -0.2
    var_rate = 0.5
    exact_cdfs = np.zeros((len(delta_s), len(x_grid)), dtype=float)
    for k, ds in enumerate(delta_s):
        mean_k = mu_rate * ds
        std_k = np.sqrt(var_rate * ds)
        exact_cdfs[k, :] = ndtr((x_grid - mean_k) / std_k)

    N_paths = 2000
    L_sim = sample_levy_process(exact_cdfs, x_grid, s_grid, N_paths=N_paths)

    expected_mean = mu_rate * s_grid
    expected_std = np.sqrt(var_rate * s_grid)

    emp_mean_end = float(np.mean(L_sim[:, -1]))
    emp_std_end = float(np.std(L_sim[:, -1]))
    max_mean_err = float(np.max(np.abs(np.mean(L_sim, axis=0) - expected_mean)))
    max_std_err = float(np.max(np.abs(np.std(L_sim, axis=0) - expected_std)))

    print(
        f"End of s_grid (s={s_grid[-1]:.3f}): "
        f"mean={emp_mean_end:.4f} (exp {expected_mean[-1]:.4f}), "
        f"std={emp_std_end:.4f} (exp {expected_std[-1]:.4f})"
    )
    print(f"Max abs error across all s: mean_err={max_mean_err:.4f}, std_err={max_std_err:.4f}")


def test_3_step_increments_and_psi_true_vs_hat():
    """
    Runs the pipeline on synthetic Cauchy data, inspects step-by-step
    increments `dL_k` of `L_paths`, and compares `psi_hat` vs `psi_true`
    in terms of `L(s)` spread and `log|Y(s)|` quantiles.
    """
    print("\n=== TEST 3: Step Increments & `psi_true` vs. `psi_hat` on Cauchy ===")
    np.random.seed(42)
    t_full = np.linspace(1.0, 10.0, 100)
    use_last = 99
    times_used = list(range(len(t_full) - use_last, len(t_full)))
    c_shift = 1.0
    gamma = 1.0

    X_syn = gen_cauchy(t_full, 0.0, gamma, N=10000)
    grid_struct = estimate_fft_grids_timerange(
        X_syn, t_full, times_used, N_fft=2048, is_heavy_tailed=False, snr_mult=30, theta_max=1.0
    )
    theta_grid = grid_struct["theta_grid"]
    theta_max = grid_struct["theta_max"]
    freq_mask = np.abs(theta_grid) <= theta_max
    t_grid = t_full[times_used]
    s_grid = grid_struct["s_grid"][times_used]
    noise_floor = grid_struct["noise_floor"]

    psi_true = np.zeros_like(theta_grid, dtype=complex)
    psi_true[freq_mask] = grahovac_psi_cauchy(theta_grid[freq_mask], gamma)

    M_hat = np.zeros((len(theta_grid), len(times_used)), dtype=np.complex128)
    M_hat[freq_mask, :] = compute_cemt(
        X_syn[:, times_used], theta_grid[freq_mask], c=c_shift, max_memory_gb=16
    )

    psi_hat = np.zeros(len(theta_grid), dtype=complex)
    psi_hat[freq_mask] = extract_psi(
        M_hat[freq_mask, :], t_grid, c=c_shift, noise_floor=noise_floor, snr_mult=2.0
    )

    x_est = estimate_x_grid_from_psi(psi_hat, theta_grid, s_grid)

    def _run_from_psi(psi_vec, tag):
        cdf_out, x_out = compute_increment_cdf_guarded(
            compute_increment_cdf_fft_gil_pelaez,
            psi_vec,
            theta_grid,
            s_grid,
            x_grid=x_est,
            c=0.0,
            theta_max=None,
            taper_fraction=0.25,
            two_pass=True,
            mass_quantiles=(0.005, 0.995),
            pad_frac=0.15,
        )
        L_out = sample_levy_process(cdf_out, x_out, s_grid, N_paths=1000)
        _, logabsY_out, _ = compute_L_multifractal_dilation(
            X_syn[:, times_used], t_grid, L_out, s_grid, max_exp_arg=700.0
        )
        dL = np.diff(L_out, axis=1)  # shape: (N_paths, M_steps)
        step_means = np.mean(dL, axis=0)
        step_stds = np.std(dL, axis=0)
        print(
            f"[{tag}] L(s) final mean={np.mean(L_out[:,-1]):.3f}, std={np.std(L_out[:,-1]):.3f} | "
            f"step dL mean range=[{np.min(step_means):.4f}, {np.max(step_means):.4f}], "
            f"step dL std range=[{np.min(step_stds):.4f}, {np.max(step_stds):.4f}]"
        )
        return cdf_out, x_out, L_out, dL, logabsY_out

    cdf_hat, x_hat, L_hat, dL_hat, logabsY_hat = _run_from_psi(psi_hat, "psi_hat")
    cdf_true, x_true, L_true, dL_true, logabsY_true = _run_from_psi(psi_true, "psi_true")

    # Diagnostic figure: step increments + psi_hat vs psi_true comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    s_mid = 0.5 * (s_grid[:-1] + s_grid[1:])
    axes[0, 0].plot(s_mid, np.mean(dL_hat, axis=0), "b-", label="Mean $\\Delta L_k$ ($\\hat{\\psi}$)")
    axes[0, 0].plot(s_mid, np.mean(dL_true, axis=0), "r--", label="Mean $\\Delta L_k$ ($\\psi_{\\text{true}}$)")
    axes[0, 0].set_title("Per-Step Increment Mean $\\mathbb{E}[\\Delta L_k]$")
    axes[0, 0].set_xlabel("Log-Time $s$")
    axes[0, 0].set_ylabel("Mean $\\Delta L_k$")
    axes[0, 0].legend(fontsize="small")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    axes[0, 1].plot(s_mid, np.std(dL_hat, axis=0), "b-", label="Std $\\Delta L_k$ ($\\hat{\\psi}$)")
    axes[0, 1].plot(s_mid, np.std(dL_true, axis=0), "r--", label="Std $\\Delta L_k$ ($\\psi_{\\text{true}}$)")
    axes[0, 1].set_title("Per-Step Increment Std $\\sigma[\\Delta L_k]$")
    axes[0, 1].set_xlabel("Log-Time $s$")
    axes[0, 1].set_ylabel("Std $\\Delta L_k$")
    axes[0, 1].legend(fontsize="small")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    axes[1, 0].plot(s_grid, np.mean(L_hat, axis=0), "b-", label="Mean $L(s)$ ($\\hat{\\psi}$)")
    axes[1, 0].plot(s_grid, np.std(L_hat, axis=0), "c:", label="Std $L(s)$ ($\\hat{\\psi}$)")
    axes[1, 0].plot(s_grid, np.mean(L_true, axis=0), "r--", label="Mean $L(s)$ ($\\psi_{\\text{true}}$)")
    axes[1, 0].plot(s_grid, np.std(L_true, axis=0), "m:", label="Std $L(s)$ ($\\psi_{\\text{true}}$)")
    axes[1, 0].set_title("Cumulative $L(s)$ Mean & Std")
    axes[1, 0].set_xlabel("Log-Time $s$")
    axes[1, 0].set_ylabel("$L(s)$")
    axes[1, 0].legend(fontsize="small")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    fin_hat = np.where(np.isfinite(logabsY_hat), logabsY_hat, np.nan)
    fin_true = np.where(np.isfinite(logabsY_true), logabsY_true, np.nan)
    q25_h, q50_h, q75_h = np.nanpercentile(fin_hat, [25, 50, 75], axis=0)
    q25_t, q50_t, q75_t = np.nanpercentile(fin_true, [25, 50, 75], axis=0)

    axes[1, 1].plot(s_grid, q50_h, "b-", linewidth=2, label="Median ($\\hat{\\psi}$)")
    axes[1, 1].fill_between(s_grid, q25_h, q75_h, color="b", alpha=0.15, label="IQR ($\\hat{\\psi}$)")
    axes[1, 1].plot(s_grid, q50_t, "r--", linewidth=2, label="Median ($\\psi_{\\text{true}}$)")
    axes[1, 1].fill_between(s_grid, q25_t, q75_t, color="r", alpha=0.15, label="IQR ($\\psi_{\\text{true}}$)")
    axes[1, 1].set_title("Stationarity Check: $\\log|Y(s)|$ Median & IQR")
    axes[1, 1].set_xlabel("Log-Time $s$")
    axes[1, 1].set_ylabel("$\\log|Y(s)|$")
    axes[1, 1].legend(fontsize="small")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

def _stationarity_drift_score(log_abs_arr, s_grid):
    """
    Returns (slope, span, iqr_ratio) on finite median/IQR trajectories over s_grid.
    Lower |slope| and lower span indicate better stationarity.
    """
    fin = np.where(np.isfinite(log_abs_arr), log_abs_arr, np.nan)
    q25, q50, q75 = np.nanpercentile(fin, [25, 50, 75], axis=0)
    iqr = q75 - q25

    valid = np.isfinite(s_grid) & np.isfinite(q50)
    if np.sum(valid) >= 2 and np.ptp(s_grid[valid]) > 0.0:
        slope = float(np.polyfit(s_grid[valid], q50[valid], 1)[0])
    else:
        slope = np.nan

    span = float(np.nanmax(q50) - np.nanmin(q50)) if np.any(valid) else np.nan
    iqr_start = float(iqr[np.where(np.isfinite(iqr))[0][0]]) if np.any(np.isfinite(iqr)) else np.nan
    iqr_end = float(iqr[np.where(np.isfinite(iqr))[0][-1]]) if np.any(np.isfinite(iqr)) else np.nan
    iqr_ratio = (iqr_end / iqr_start) if (iqr_start and np.isfinite(iqr_start) and iqr_start != 0.0) else np.nan
    return slope, span, iqr_ratio, q50, q25, q75


def test_drift_sign_convention():
    """
    Checks which drift_sign in `build_deterministic_step_cdfs` makes
    log|Y(s)| = L(s) + log|X(e^s)| stationary for Cauchy, comparing against
    the analytical ground truth L_exact = -s_grid and raw log|X(e^s)|.
    """
    print("\n=== TEST: Drift Sign Convention Check (Cauchy) ===")
    np.random.seed(42)
    t_full = np.linspace(1.0, 10.0, 100)
    use_last = 99
    times_used = list(range(len(t_full) - use_last, len(t_full)))
    c_shift = 1.0
    gamma = 1.0

    X_syn = gen_cauchy(t_full, 0.0, gamma, N=10000)
    grid_struct = estimate_fft_grids_timerange(
        X_syn, t_full, times_used, N_fft=2048, is_heavy_tailed=False, snr_mult=30, theta_max=1.0
    )
    theta_grid = grid_struct["theta_grid"]
    theta_max = grid_struct["theta_max"]
    freq_mask = np.abs(theta_grid) <= theta_max
    t_grid = t_full[times_used]
    s_grid = grid_struct["s_grid"][times_used]
    noise_floor = grid_struct["noise_floor"]

    M_hat = np.zeros((len(theta_grid), len(times_used)), dtype=np.complex128)
    M_hat[freq_mask, :] = compute_cemt(
        X_syn[:, times_used], theta_grid[freq_mask], c=c_shift, max_memory_gb=16
    )
    psi_hat = np.zeros(len(theta_grid), dtype=complex)
    psi_hat[freq_mask] = extract_psi(
        M_hat[freq_mask, :], t_grid, c=c_shift, noise_floor=noise_floor, snr_mult=2.0
    )

    is_det, guard_info = is_near_deterministic_exponent(
        psi_hat, theta_grid, s_grid, mask=freq_mask
    )
    print(f"Regime guard: is_det={is_det}, info={guard_info}")

    X_used = X_syn[:, times_used]
    abs_X = np.abs(X_used)
    log_abs_X = np.where(abs_X > 0.0, np.log(np.where(abs_X > 0.0, abs_X, 1.0)), np.nan)
    raw_slope, raw_span, raw_iqr_ratio, raw_q50, _, _ = _stationarity_drift_score(log_abs_X, s_grid)
    print(f"[raw log|X|]  slope={raw_slope:+.4f}, span={raw_span:.4f}, iqr_end/start={raw_iqr_ratio:.3f}")

    # Ground truth reference: L_exact = -s_grid
    L_exact = np.broadcast_to(-s_grid[None, :], (1000, s_grid.size))
    _, logabsY_exact, _ = compute_L_multifractal_dilation(
        X_used, t_grid, L_exact, s_grid, max_exp_arg=700.0
    )
    ex_slope, ex_span, ex_iqr_ratio, ex_q50, _, _ = _stationarity_drift_score(logabsY_exact, s_grid)
    print(f"[L=-s exact]  slope={ex_slope:+.4f}, span={ex_span:.4f}, iqr_end/start={ex_iqr_ratio:.3f}")

    candidates = []
    curves = {}
    for sign in (-1.0, +1.0):
        cdf_det, x_det, dL_det = build_deterministic_step_cdfs(
            s_grid, guard_info["slope_0"], drift_sign=sign, n_x=2048
        )
        L_det = sample_levy_process(cdf_det, x_det, s_grid, N_paths=1000)
        dL_sim = np.diff(L_det, axis=1)
        print(
            f"[sign={sign:+.0f} check] L_span={L_det[0, -1] - L_det[0, 0]:+.3f}, "
            f"sum_dL_sim={np.sum(dL_sim[0]):+.3f}, "
            f"max_dL_diff={np.max(np.abs(dL_sim - dL_det[None, :])):.6f}"
        )
        _, logabsY_det, _ = compute_L_multifractal_dilation(
            X_used, t_grid, L_det, s_grid, max_exp_arg=700.0
        )
        slope, span, iqr_ratio, q50, q25, q75 = _stationarity_drift_score(logabsY_det, s_grid)
        err_vs_exact = float(np.nanmedian(np.abs(q50 - ex_q50)))
        candidates.append((abs(slope), sign, slope, span, iqr_ratio, err_vs_exact, float(L_det[0, -1])))
        curves[sign] = (q50, q25, q75)
        print(
            f"[sign={sign:+.0f}]      slope={slope:+.4f}, span={span:.4f}, "
            f"iqr_end/start={iqr_ratio:.3f}, med_err_vs_exact={err_vs_exact:.4f}, "
            f"L_end={L_det[0, -1]:+.3f}, sum_dL={np.sum(dL_det):+.3f}, "
            f"target_dL={-(s_grid[-1] - s_grid[0]):+.3f}"
        )

    candidates.sort(key=lambda r: r[0])
    best_sign = candidates[0][1]
    print(f"--> Best drift_sign for stationarity: {best_sign:+.0f}")

    # Quick visual check
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(s_grid, raw_q50, "k:", linewidth=1.8, label="Median $\\log|X(e^s)|$")
    ax.plot(s_grid, ex_q50, "g--", linewidth=2.0, label="Median $\\log|Y|$ ($L=-s$)")
    for sign, color, style in [(-1.0, "b", "-"), (+1.0, "r", "-.")]:
        q50, q25, q75 = curves[sign]
        ax.plot(s_grid, q50, color=color, linestyle=style, linewidth=1.8, label=f"Median $\\log|Y|$ (sign={sign:+.0f})")
        ax.fill_between(s_grid, q25, q75, color=color, alpha=0.10)
    ax.set_title("Drift Sign Check on Cauchy $\\log|Y(s)|$")
    ax.set_xlabel("Log-Time $s$")
    ax.set_ylabel("Median $\\log|Y(s)|$")
    ax.legend(fontsize="small")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_1_cdf_inversion_known_exponents()
    test_2_sampler_isolation_known_cdf()
    test_3_step_increments_and_psi_true_vs_hat()
    test_drift_sign_convention()