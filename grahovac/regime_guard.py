import numpy as np

def estimate_phase_slope(theta_grid, psi_hat, mask=None):
    """
    Estimates d(Im psi)/d(theta) near theta = 0 on active frequencies.
    Uses unwrapped phase differences when ordered, with slope-ratio fallback.
    """
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)

    if mask is None:
        mask = np.isfinite(psi_hat.real) & np.isfinite(psi_hat.imag)
    else:
        mask = np.asarray(mask, dtype=bool)

    th = theta_grid[mask]
    psi = psi_hat[mask]
    if th.size < 2:
        return 0.0

    order = np.argsort(th)
    th = th[order]
    psi = psi[order]

    # Prefer local linear fit of Im(psi) around theta = 0 if enough points exist
    near = np.abs(th) <= max(0.25 * np.max(np.abs(th)), 1e-6)
    if np.sum(near) >= 3 and np.ptp(th[near]) > 0.0:
        slope, _ = np.polyfit(th[near], np.imag(psi[near]), 1)
        if np.isfinite(slope):
            return float(slope)

    nz = np.abs(th) > 1e-12
    if np.any(nz):
        ratios = np.imag(psi[nz]) / th[nz]
        idx = np.argsort(np.abs(th[nz]))[: min(5, ratios.size)]
        slope = float(np.median(ratios[idx]))
        return slope if np.isfinite(slope) else 0.0

    return 0.0


def is_near_deterministic_exponent(
    psi_hat,
    theta_grid,
    s_grid,
    mask=None,
    real_abs_tol=1e-2,
    min_decay_tol=1e-2,
):
    """
    Detects whether psi(theta) is in the near-pure-imaginary / non-decaying
    scaling regime (such as the Cauchy limit) where Fourier/CDF inversion
    injects artificial box variance.
    """
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)
    s_grid = np.asarray(s_grid, dtype=float)

    if mask is None:
        mask = np.abs(psi_hat) > 0.0
    else:
        mask = np.asarray(mask, dtype=bool)

    if not np.any(mask) or s_grid.size < 2:
        return False, {"max_abs_real": np.inf, "max_decay": 0.0, "slope_0": 0.0}

    psi_sub = psi_hat[mask]
    max_abs_real = float(np.max(np.abs(np.real(psi_sub))))

    delta_s = np.diff(s_grid)
    max_ds = float(np.max(np.abs(delta_s)))
    # 1 - exp(max_ds * Re(psi)) measures worst-case amplitude damping
    max_decay = float(np.max(1.0 - np.exp(np.minimum(0.0, max_ds * np.real(psi_sub)))))

    slope_0 = estimate_phase_slope(theta_grid, psi_hat, mask=mask)

    max_abs_imag = float(np.max(np.abs(np.imag(psi_sub))))
    rel_real_ok = max_abs_real <= max(real_abs_tol, 0.05 * max(max_abs_imag, 1e-12))
    is_det = rel_real_ok and (max_decay <= min_decay_tol)

    info = {
        "max_abs_real": max_abs_real,
        "max_decay": max_decay,
        "slope_0": slope_0,
    }
    return is_det, info


def build_deterministic_step_cdfs(s_grid, slope_0, drift_sign=1.0, n_x=2048, pad=0.25):
    """
    Builds sharp step-function CDFs around deterministic increments
    dL_k = drift_sign * slope_0 * ds_k so downstream samplers stay compatible.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    delta_s = np.diff(s_grid)
    dL = float(drift_sign) * float(slope_0) * delta_s

    max_abs_dL = max(float(np.max(np.abs(dL))) if dL.size else 0.0, 1e-3)
    half_span = max(0.05, (1.0 + pad) * max_abs_dL)
    center = float(np.median(dL)) if dL.size else 0.0
    x_grid = np.linspace(center - half_span, center + half_span, int(n_x))

    cdfs = np.zeros((delta_s.size, x_grid.size), dtype=float)
    for k, step_val in enumerate(dL):
        cdfs[k, :] = (x_grid >= step_val).astype(float)
        cdfs[k, -1] = 1.0

    return cdfs, x_grid, dL