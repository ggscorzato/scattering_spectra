import numpy as np
from cdf_integrations import estimate_x_grid_from_psi
from regime_guard import is_near_deterministic_exponent, build_deterministic_step_cdfs



def _quantile_bounds_for_step(cdf_row, x_grid, q_lo, q_hi):
    c_mono = np.maximum.accumulate(np.clip(np.asarray(cdf_row, dtype=float), 0.0, 1.0))
    cdf_span = float(c_mono[-1] - c_mono[0])
    if not np.isfinite(cdf_span) or cdf_span < 0.5:
        return None
    n_x = x_grid.size
    idx_lo = min(int(np.searchsorted(c_mono, q_lo, side="left")), n_x - 1)
    idx_hi = min(int(np.searchsorted(c_mono, q_hi, side="right")), n_x - 1)
    return float(x_grid[idx_lo]), float(x_grid[idx_hi])


def compute_increment_cdf_guarded(
    invert_fn,
    psi_hat,
    theta_grid,
    s_grid,
    x_grid=None,
    freq_mask=None,
    c=0.0,
    theta_max=None,
    taper_fraction=0.25,
    two_pass=True,
    mass_quantiles=(0.005, 0.995),
    pad_frac=0.15,
    max_span_mult=50.0,
    use_regime_guard=True,
    real_abs_tol=1e-2,
    min_decay_tol=1e-2,
    drift_sign=-1.0,
    det_n_x=2048,
    estimate_x_kwargs=None,
    verbose=True,
    **invert_kwargs,
):
    """
    Checks whether `psi_hat` is in the near-deterministic (Cauchy-like) regime.
    If so, returns degenerate step CDFs from the phase slope; otherwise runs
    `invert_fn` with unclamped two-pass spatial quantile refinement.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)
    delta_s = np.diff(s_grid)

    if use_regime_guard:    
        is_det, guard_info = is_near_deterministic_exponent(
            psi_hat,
            theta_grid,
            s_grid,
            mask=freq_mask,
            real_abs_tol=real_abs_tol,
            min_decay_tol=min_decay_tol,
        )
        if verbose:
            print("Regime guard:", guard_info, "| deterministic:", is_det)

        if is_det:
            cdf_det, x_det, _ = build_deterministic_step_cdfs(
                s_grid,
                guard_info["slope_0"],
                drift_sign=drift_sign,
                n_x=det_n_x,
            )
            return cdf_det, x_det

    if x_grid is None and delta_s.size > 0:
        est_kwargs = dict(estimate_x_kwargs or {})
        x_init = estimate_x_grid_from_psi(psi_hat, theta_grid, s_grid, **est_kwargs)
    else:
        x_init = x_grid

    cdfs, x_current = invert_fn(
        psi_hat,
        theta_grid,
        s_grid,
        x_grid=x_init,
        c=c,
        theta_max=theta_max,
        taper_fraction=taper_fraction,
        two_pass=False,
        mass_quantiles=mass_quantiles,
        pad_frac=pad_frac,
        **invert_kwargs,
    )

    if not two_pass or delta_s.size == 0 or x_current.size < 2:
        return cdfs, x_current

    q_lo, q_hi = float(mass_quantiles[0]), float(mass_quantiles[1])
    bounds = [
        b for i in range(cdfs.shape[0])
        if (b := _quantile_bounds_for_step(cdfs[i, :], x_current, q_lo, q_hi)) is not None
    ]
    if not bounds:
        return cdfs, x_current

    ref_min = float(np.min([b[0] for b in bounds]))
    ref_max = float(np.max([b[1] for b in bounds]))
    dx_curr = float(np.median(np.diff(x_current)))
    span = max(ref_max - ref_min, dx_curr * 10.0)

    max_span = max(span, max_span_mult * max(float(np.max(np.abs(delta_s))), 1e-3))
    half_span = 0.5 * min(span * (1.0 + 2.0 * float(pad_frac)), max_span)
    center = 0.5 * (ref_min + ref_max)
    x_min_2 = center - half_span
    x_max_2 = center + half_span

    if not (np.isfinite(x_min_2) and np.isfinite(x_max_2) and x_max_2 > x_min_2):
        return cdfs, x_current

    x_refined = np.linspace(x_min_2, x_max_2, x_current.size)
    cdfs_refined, _ = invert_fn(
        psi_hat,
        theta_grid,
        s_grid,
        x_grid=x_refined,
        c=c,
        theta_max=theta_max,
        taper_fraction=taper_fraction,
        two_pass=False,
        mass_quantiles=mass_quantiles,
        pad_frac=pad_frac,
        **invert_kwargs,
    )
    return cdfs_refined, x_refined
