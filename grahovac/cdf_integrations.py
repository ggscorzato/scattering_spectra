# wrapper for all CDF inversion methods to allow for interval refinement
import numpy as np
import scipy.fft as fft

# =====================================================================
# MODULE 3 original: Fourier Inversion & Exponential Untilted CDF Construction
# =====================================================================

def estimate_x_grid_from_psi(
    psi_hat,
    theta_grid,
    s_grid,
    n_x=2048,
    scale_per_ds=5.0,
    min_half_width=0.5,
    max_half_width=50.0,
):
    """
    Estimates a bounded spatial grid x_grid of length n_x from psi_hat,
    theta_grid, and s_grid without collapsing to an unscaled fallback when
    |exp(ds * psi_c)| does not decay below exp(-0.5).
    """
    psi_hat = np.asarray(psi_hat, dtype=complex)
    theta_grid = np.asarray(theta_grid, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)

    if s_grid.size < 2:
        half_w = float(np.clip(min_half_width, min_half_width, max_half_width))
        return np.linspace(-half_w, half_w, int(n_x))

    delta_s = np.diff(s_grid)
    max_ds = float(np.max(np.abs(delta_s)))

    # Center exponent at theta = 0
    psi_0 = np.interp(0.0, theta_grid, psi_hat.real) + 1j * np.interp(0.0, theta_grid, psi_hat.imag)
    psi_c = psi_hat - psi_0

    order = np.argsort(theta_grid)
    th = theta_grid[order]
    im_psi = psi_c.imag[order]

    # Estimate drift slope d(Im psi)/d(theta) near theta = 0 using points closest to 0
    nz_th = np.abs(th) > 1e-12
    if np.any(nz_th):
        slopes = im_psi[nz_th] / th[nz_th]
        # Median over smallest-|theta| points gives a robust initial slope estimate
        idx_near_zero = np.argsort(np.abs(th[nz_th]))[: min(5, slopes.size)]
        drift_rate = float(np.median(slopes[idx_near_zero]))
    else:
        drift_rate = 0.0

    # Spatial half-width scales with step size max_ds (and clamps cleanly)
    half_width = float(np.clip(scale_per_ds * max(max_ds, 1e-3), min_half_width, max_half_width))
    center = drift_rate * max_ds
    if not np.isfinite(center):
        center = 0.0

    x_min = center - half_width
    x_max = center + half_width
    x_grid = np.linspace(x_min, x_max, int(n_x))



    print(f"Estimated x_grid: [{x_min:.3f}, {x_max:.3f}] with {n_x} points.")
    return x_grid

def _build_frequency_window(theta_grid, theta_max=None, taper_fraction=0.25):
    """"
    creates a smooth low-pass filter mask
    Parameters
    ----------
    theta_grid : ndarray
        Frequency grid of length N_theta.
    theta_max : float or None, optional
        Outer frequency cutoff; frequencies with |theta| >= theta_max are zeroed.
        If None, uses max(|theta_grid|).
    taper_fraction : float, optional
        Fraction of [0, theta_max] over which a smooth cosine roll-off tapers
        the spectrum to 0.0 (clamped to [0.0, 1.0]). Default is 0.25.

    Returns
    -------
    window : ndarray
        Smooth frequency window of shape (N_theta,).
    """
    theta_grid = np.asarray(theta_grid, dtype=float)
    theta_cutoff = float(np.max(np.abs(theta_grid))) if theta_max is None else float(theta_max)
    taper_frac = float(np.clip(taper_fraction, 0.0, 1.0))
    taper_start = (1.0 - taper_frac) * theta_cutoff

    abs_theta = np.abs(theta_grid)
    window = np.ones_like(theta_grid, dtype=float)

    if taper_frac > 0.0 and theta_cutoff > taper_start:
        roll_mask = (abs_theta > taper_start) & (abs_theta < theta_cutoff)
        u = (abs_theta[roll_mask] - taper_start) / (theta_cutoff - taper_start)
        window[roll_mask] = 0.5 * (1.0 + np.cos(np.pi * u))

    window[abs_theta >= theta_cutoff] = 0.0
    return window


def _invert_on_custom_x_grid(phi_tilted, theta_grid, x_grid, c=0.0, x_chunk_size=512):
    """
    Evaluates the inverse Fourier density on an arbitrary spatial grid x_grid
    (any length N_x and spacing dx) using trapezoidal frequency quadrature.
    """
    theta_grid = np.asarray(theta_grid, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    N_x = x_grid.size

    if N_x < 2:
        raise ValueError("x_grid must contain at least 2 points.")

    dx = float(np.median(np.diff(x_grid)))
    order = np.argsort(theta_grid)
    th_sorted = theta_grid[order]
    phi_sorted = np.asarray(phi_tilted, dtype=complex)[order]

    # Frequency quadrature weights d_theta_m
    if th_sorted.size > 1:
        d_th = np.empty_like(th_sorted)
        d_th[0] = 0.5 * (th_sorted[1] - th_sorted[0])
        d_th[-1] = 0.5 * (th_sorted[-1] - th_sorted[-2])
        if th_sorted.size > 2:
            d_th[1:-1] = 0.5 * (th_sorted[2:] - th_sorted[:-2])
    else:
        d_th = np.ones_like(th_sorted)

    weighted_phi = phi_sorted * d_th / (2.0 * np.pi)
    p_clean = np.empty(N_x, dtype=float)

    chunk = max(1, int(x_chunk_size))
    for start in range(0, N_x, chunk):
        end = min(start + chunk, N_x)
        x_sub = x_grid[start:end]
        # kernel shape: (len(x_sub), len(th_sorted))
        kernel = np.exp(-1j * x_sub[:, None] * th_sorted[None, :])
        p_raw = np.real(kernel @ weighted_phi)
        p_sub = np.maximum(p_raw, 0.0)
        if c != 0.0:
            p_sub = p_sub * np.exp(-c * x_sub)
        p_clean[start:end] = p_sub

    _trapz = getattr(np, "trapezoid", np.trapz)
    pdf_norm = float(_trapz(p_clean, x_grid))
    if not np.isfinite(pdf_norm) or pdf_norm <= 0.0:
        raise ValueError(
            "PDF integration yielded 0 or non-finite norm on x_grid. "
            "Check x_grid range/resolution and theta_grid coverage."
        )

    pdf = p_clean / pdf_norm
    cdf = np.cumsum(pdf) * dx
    cdf = np.clip(cdf, 0.0, 1.0)
    return pdf, cdf


def _eval_cdfs_for_steps(delta_s, psi_centered, window, theta_grid, x_grid, c=0.0):
    """
    loops over every time increment delta_s and evaluates the increment CDF on the provided x_grid
    """
    N_steps = len(delta_s)
    N_x = len(x_grid)
    cdfs = np.zeros((N_steps, N_x), dtype=float)
    for i, ds in enumerate(delta_s):
        phi_tilted = np.where(window > 0.0, window * np.exp(ds * psi_centered), 0.0 + 0.0j)
        _, cdf_i = _invert_on_custom_x_grid(phi_tilted, theta_grid, x_grid, c=c)
        cdfs[i, :] = cdf_i
    return cdfs


def compute_increment_cdf_fft(
    psi_hat,
    theta_grid,
    s_grid,
    x_grid=None,
    c=0.0,
    theta_max=None,
    taper_fraction=0.25,
    two_pass=True,
    mass_quantiles=(0.001, 0.999),
    pad_frac=0.15,
):
    """
    Inverts the characteristic exponent to obtain increment CDFs F_dL(x).

    When x_grid is None, uses FFT-dual spacing and scipy.fft.ifft.
    When x_grid is provided (e.g., from estimate_x_grid_from_psi), evaluates
    directly on x_grid and optionally runs a second pass to refine [x_min, x_max]
    based on the provisional CDF tail quantiles while keeping len(x_grid) fixed.
    """

    _trapz = getattr(np, "trapezoid", np.trapz)

    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)

    delta_s = np.diff(s_grid)
    N = len(theta_grid)
    d_theta = theta_grid[1] - theta_grid[0]

    # 1. Normalize exponent at theta = 0 so phi(0) = 1
    psi_c = float(np.real(np.interp(0.0, theta_grid, np.real(psi_hat))))

    # 2. Build smooth frequency window
    window = _build_frequency_window(theta_grid, theta_max=theta_max, taper_fraction=taper_fraction)
    psi_centered = np.where(window > 0.0, psi_hat - psi_c, 0.0 + 0.0j)

    # --- PASS 1 ---
    if x_grid is None:
        dx = (2.0 * np.pi) / (N * d_theta)
        x_current = (np.arange(N) - N // 2) * dx
        cdfs = np.zeros((len(delta_s), N), dtype=float)

        for i, ds in enumerate(delta_s):
            phi_tilted = np.where(window > 0.0, window * np.exp(ds * psi_centered), 0.0 + 0.0j)
            phi_shifted = fft.ifftshift(phi_tilted)
            p_tilde_shifted = fft.ifft(phi_shifted) * (N * d_theta / (2.0 * np.pi))
            p_tilde = np.real(fft.fftshift(p_tilde_shifted))

            p_clean = np.maximum(p_tilde, 0.0)
            if c != 0.0:
                p_clean = p_clean * np.exp(-c * x_current)

            pdf_norm = float(_trapz(p_clean, dx=dx))
            if pdf_norm <= 0.0:
                raise ValueError(
                    f"PDF integration yielded 0 at step {i} (delta_s={ds}). Ensure theta_grid covers enough decay."
                )

            pdf = p_clean / pdf_norm
            cdf = np.cumsum(pdf) * dx
            cdfs[i, :] = np.clip(cdf, 0.0, 1.0)
    else:
        x_current = np.asarray(x_grid, dtype=float).ravel()
        cdfs = _eval_cdfs_for_steps(delta_s, psi_centered, window, theta_grid, x_current, c=c)

    print(f"Computed increment CDFs on x_grid: {x_current[0]:.3f} to {x_current[-1]:.3f} with {len(x_current)} points.")
    # --- PASS 2 (Refined spatial grid) ---
    if two_pass and len(delta_s) > 0 and x_current.size > 1:
        n_x = x_current.size
        q_lo, q_hi = float(mass_quantiles[0]), float(mass_quantiles[1])
        x_lo_list, x_hi_list = [], []

        for i in range(cdfs.shape[0]):
            c_mono = np.maximum.accumulate(cdfs[i, :])
            idx_lo = min(int(np.searchsorted(c_mono, q_lo, side="left")), n_x - 1)
            idx_hi = min(int(np.searchsorted(c_mono, q_hi, side="right")), n_x - 1)
            x_lo_list.append(x_current[idx_lo])
            x_hi_list.append(x_current[idx_hi])

        ref_min = float(np.min(x_lo_list))
        ref_max = float(np.max(x_hi_list))
        span = max(ref_max - ref_min, float(np.median(np.diff(x_current))) * 10.0)

        x_min_2 = max(float(x_current[0]), ref_min - pad_frac * span)
        x_max_2 = min(float(x_current[-1]), ref_max + pad_frac * span)

        if x_max_2 > x_min_2:
            x_refined = np.linspace(x_min_2, x_max_2, n_x)
            cdfs = _eval_cdfs_for_steps(delta_s, psi_centered, window, theta_grid, x_refined, c=c)
            x_current = x_refined

        print(f"Computed second iteration of increment CDFs on x_grid: {x_current[0]:.3f} to {x_current[-1]:.3f} with {len(x_current)} points.")

    return cdfs, x_current

###########################################################
# Module 3A - Direct CDF inversion via Gil-Pelaez formula
###########################################################################
def _eval_cdfs_gil_pelaez(delta_s, psi_centered, window, theta_grid, x_grid, c=0.0, x_chunk_size=512):
    theta_grid = np.asarray(theta_grid, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float).ravel()
    N_steps = len(delta_s)
    N_x = x_grid.size

    order = np.argsort(theta_grid)
    th_sorted = theta_grid[order]
    psi_sorted = np.asarray(psi_centered, dtype=complex)[order]
    win_sorted = np.asarray(window, dtype=float)[order]

    pos_mask = th_sorted > 1e-12
    th_pos = th_sorted[pos_mask]
    psi_pos = psi_sorted[pos_mask]
    win_pos = win_sorted[pos_mask]

    # Trapezoidal weights on th_pos (include 0 -> th_pos[0] half-interval if needed)
    if th_pos.size > 1:
        d_th = np.empty_like(th_pos)
        d_th[0] = 0.5 * (th_pos[1] - th_pos[0]) + th_pos[0]  # accounts for [0, th_pos[0]]
        d_th[-1] = 0.5 * (th_pos[-1] - th_pos[-2])
        if th_pos.size > 2:
            d_th[1:-1] = 0.5 * (th_pos[2:] - th_pos[:-2])
    else:
        d_th = np.array([th_pos[0]], dtype=float)

    cdfs = np.zeros((N_steps, N_x), dtype=float)
    chunk = max(1, int(x_chunk_size))

    for i, ds in enumerate(delta_s):
        phi_pos = np.where(win_pos > 0.0, win_pos * np.exp(ds * psi_pos), 0.0 + 0.0j)
        coeff = (phi_pos * d_th) / (np.pi * th_pos)

        cdf_i = np.empty(N_x, dtype=float)
        for start in range(0, N_x, chunk):
            end = min(start + chunk, N_x)
            x_sub = x_grid[start:end]
            kernel = np.exp(-1j * x_sub[:, None] * th_pos[None, :])
            cdf_sub = 0.5 - np.imag(kernel @ coeff)
            if c != 0.0:
                cdf_sub = cdf_sub * np.exp(-c * x_sub)
            cdf_i[start:end] = cdf_sub

        # Enforce monotonicity without re-anchoring a shifted baseline to 0
        cdfs[i, :] = np.maximum.accumulate(np.clip(cdf_i, 0.0, 1.0))

    return cdfs

def compute_increment_cdf_fft_gil_pelaez(
    psi_hat,
    theta_grid,
    s_grid,
    x_grid=None,
    c=0.0,
    theta_max=None,
    taper_fraction=0.25,
    two_pass=True,
    mass_quantiles=(0.005, 0.995),
    pad_frac=0.15,
):
    """
    Computes increment CDFs using Gil-Pelaez direct CDF inversion with
    optional two-pass spatial quantile refinement.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)
    delta_s = np.diff(s_grid)

    psi_0 = float(np.real(np.interp(0.0, theta_grid, np.real(psi_hat))))
    window = _build_frequency_window(theta_grid, theta_max=theta_max, taper_fraction=taper_fraction)
    psi_centered = np.where(window > 0.0, psi_hat - psi_0, 0.0 + 0.0j)

    if x_grid is None:
        N = theta_grid.size
        d_theta = float(np.median(np.abs(np.diff(np.sort(theta_grid)))))
        dx = (2.0 * np.pi) / max(N * d_theta, 1e-12)
        x_current = (np.arange(N) - N // 2) * dx
    else:
        x_current = np.asarray(x_grid, dtype=float).ravel()

    cdfs = _eval_cdfs_gil_pelaez(delta_s, psi_centered, window, theta_grid, x_current, c=c)
    print(f"[Gil-Pelaez] Pass 1 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    if two_pass and delta_s.size > 0 and x_current.size > 1:
        n_x = x_current.size
        q_lo, q_hi = float(mass_quantiles[0]), float(mass_quantiles[1])
        x_lo_list, x_hi_list = [], []
        for i in range(cdfs.shape[0]):
            c_mono = np.maximum.accumulate(cdfs[i, :])
            idx_lo = min(int(np.searchsorted(c_mono, q_lo, side="left")), n_x - 1)
            idx_hi = min(int(np.searchsorted(c_mono, q_hi, side="right")), n_x - 1)
            x_lo_list.append(x_current[idx_lo])
            x_hi_list.append(x_current[idx_hi])

        ref_min = float(np.min(x_lo_list))
        ref_max = float(np.max(x_hi_list))
        span = max(ref_max - ref_min, float(np.median(np.diff(x_current))) * 10.0)
        x_min_2 = max(float(x_current[0]), ref_min - pad_frac * span)
        x_max_2 = min(float(x_current[-1]), ref_max + pad_frac * span)

        if x_max_2 > x_min_2:
            x_refined = np.linspace(x_min_2, x_max_2, n_x)
            cdfs = _eval_cdfs_gil_pelaez(delta_s, psi_centered, window, theta_grid, x_refined, c=c)
            x_current = x_refined
        print(f"[Gil-Pelaez] Pass 2 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    return cdfs, x_current

######################################################
# MODULE 3B - CDF inversion via Analytical Phase Extraction + Clenshaw–Curtis / Gauss–Legendre Quadrature
######################################################

def _gauss_legendre_weights_on_grid(th_sorted, n_gl=5):
    """
    Builds Gauss-Legendre quadrature nodes and weights across consecutive
    intervals of `th_sorted`.
    """
    if th_sorted.size < 2:
        return th_sorted.copy(), np.ones_like(th_sorted, dtype=float)

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(max(2, int(n_gl)))
    all_nodes = []
    all_weights = []

    for m in range(th_sorted.size - 1):
        a = float(th_sorted[m])
        b = float(th_sorted[m + 1])
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        all_nodes.append(mid + half * gl_nodes)
        all_weights.append(half * gl_weights)

    if not all_nodes:
        return th_sorted.copy(), np.ones_like(th_sorted, dtype=float)

    return np.concatenate(all_nodes), np.concatenate(all_weights)


def _estimate_phase_slope_near_zero(th_sorted, psi_centered):
    """Estimates d(Im psi)/d(theta) near theta = 0."""
    nz = np.abs(th_sorted) > 1e-12
    if not np.any(nz):
        return 0.0
    slopes = np.imag(psi_centered[nz]) / th_sorted[nz]
    idx_near = np.argsort(np.abs(th_sorted[nz]))[: min(5, slopes.size)]
    return float(np.median(slopes[idx_near]))


def _eval_cdfs_phase_extracted_gl(
    delta_s,
    psi_centered,
    window,
    theta_grid,
    x_grid,
    c=0.0,
    n_gl=5,
    x_chunk_size=512,
):
    """
    Extracts dominant linear phase exp(i * mu_eff * theta), evaluates the residual
    Fourier density via Gauss-Legendre quadrature, and shifts x back by +mu_eff.
    """
    _trapz = getattr(np, "trapezoid", np.trapz)
    theta_grid = np.asarray(theta_grid, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float).ravel()
    N_steps = len(delta_s)
    N_x = x_grid.size

    if N_x < 2:
        raise ValueError("x_grid must contain at least 2 points.")

    order = np.argsort(theta_grid)
    th_sorted = theta_grid[order]
    psi_sorted = np.asarray(psi_centered, dtype=complex)[order]
    win_sorted = np.asarray(window, dtype=float)[order]

    th_gl, w_gl = _gauss_legendre_weights_on_grid(th_sorted, n_gl=n_gl)
    psi_gl = np.interp(th_gl, th_sorted, psi_sorted.real) + 1j * np.interp(th_gl, th_sorted, psi_sorted.imag)
    win_gl = np.interp(th_gl, th_sorted, win_sorted)

    slope_0 = _estimate_phase_slope_near_zero(th_sorted, psi_sorted)
    dx = float(np.median(np.diff(x_grid)))

    cdfs = np.zeros((N_steps, N_x), dtype=float)
    chunk = max(1, int(x_chunk_size))

    for i, ds in enumerate(delta_s):
        mu_eff = slope_0 * float(ds)
        # Remove dominant linear phase exp(i * mu_eff * theta) before inversion
        detrended_exp = np.exp(ds * psi_gl - 1j * mu_eff * th_gl)
        weighted_phi = (win_gl * detrended_exp * w_gl) / (2.0 * np.pi)

        p_clean = np.empty(N_x, dtype=float)
        for start in range(0, N_x, chunk):
            end = min(start + chunk, N_x)
            x_shifted = x_grid[start:end] - mu_eff
            kernel = np.exp(-1j * x_shifted[:, None] * th_gl[None, :])
            p_sub = np.maximum(np.real(kernel @ weighted_phi), 0.0)
            if c != 0.0:
                p_sub = p_sub * np.exp(-c * x_grid[start:end])
            p_clean[start:end] = p_sub

        pdf_norm = float(_trapz(p_clean, x_grid))
        if not np.isfinite(pdf_norm) or pdf_norm <= 0.0:
            raise ValueError(f"Gauss-Legendre inversion yielded non-positive norm at step {i}.")

        pdf = p_clean / pdf_norm
        cdfs[i, :] = np.clip(np.cumsum(pdf) * dx, 0.0, 1.0)

    return cdfs


def compute_increment_cdf_fft_phase_gl(
    psi_hat,
    theta_grid,
    s_grid,
    x_grid=None,
    c=0.0,
    theta_max=None,
    taper_fraction=0.25,
    two_pass=True,
    mass_quantiles=(0.005, 0.995),
    pad_frac=0.15,
    n_gl=5,
):
    """
    Computes increment CDFs using analytical linear-phase extraction and
    Gauss-Legendre quadrature with two-pass spatial refinement.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)
    delta_s = np.diff(s_grid)

    psi_0 = float(np.real(np.interp(0.0, theta_grid, np.real(psi_hat))))
    window = _build_frequency_window(theta_grid, theta_max=theta_max, taper_fraction=taper_fraction)
    psi_centered = np.where(window > 0.0, psi_hat - psi_0, 0.0 + 0.0j)

    if x_grid is None:
        N = theta_grid.size
        d_theta = float(np.median(np.abs(np.diff(np.sort(theta_grid)))))
        dx = (2.0 * np.pi) / max(N * d_theta, 1e-12)
        x_current = (np.arange(N) - N // 2) * dx
    else:
        x_current = np.asarray(x_grid, dtype=float).ravel()

    cdfs = _eval_cdfs_phase_extracted_gl(
        delta_s, psi_centered, window, theta_grid, x_current, c=c, n_gl=n_gl
    )
    print(f"[Phase+GL] Pass 1 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    if two_pass and delta_s.size > 0 and x_current.size > 1:
        n_x = x_current.size
        q_lo, q_hi = float(mass_quantiles[0]), float(mass_quantiles[1])
        x_lo_list, x_hi_list = [], []
        for i in range(cdfs.shape[0]):
            c_mono = np.maximum.accumulate(cdfs[i, :])
            idx_lo = min(int(np.searchsorted(c_mono, q_lo, side="left")), n_x - 1)
            idx_hi = min(int(np.searchsorted(c_mono, q_hi, side="right")), n_x - 1)
            x_lo_list.append(x_current[idx_lo])
            x_hi_list.append(x_current[idx_hi])

        ref_min = float(np.min(x_lo_list))
        ref_max = float(np.max(x_hi_list))
        span = max(ref_max - ref_min, float(np.median(np.diff(x_current))) * 10.0)
        x_min_2 = max(float(x_current[0]), ref_min - pad_frac * span)
        x_max_2 = min(float(x_current[-1]), ref_max + pad_frac * span)

        if x_max_2 > x_min_2:
            x_refined = np.linspace(x_min_2, x_max_2, n_x)
            cdfs = _eval_cdfs_phase_extracted_gl(
                delta_s, psi_centered, window, theta_grid, x_refined, c=c, n_gl=n_gl
            )
            x_current = x_refined
        print(f"[Phase+GL] Pass 2 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    return cdfs, x_current

######################################################
# MODULE 3C - CDF inversion via Tikhonov / Gaussian Spectral Regularization (Wiener-Like Damping)
######################################################
def _eval_cdfs_tikhonov(
    delta_s,
    psi_centered,
    window,
    theta_grid,
    x_grid,
    c=0.0,
    reg_lambda=1e-2,
    x_chunk_size=512,
):
    """
    Evaluates increment CDFs with Tikhonov / Wiener-like spectral damping
    1 / (1 + reg_lambda * theta^2) on x_grid.
    """
    _trapz = getattr(np, "trapezoid", np.trapz)
    theta_grid = np.asarray(theta_grid, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float).ravel()
    N_steps = len(delta_s)
    N_x = x_grid.size

    if N_x < 2:
        raise ValueError("x_grid must contain at least 2 points.")

    order = np.argsort(theta_grid)
    th_sorted = theta_grid[order]
    psi_sorted = np.asarray(psi_centered, dtype=complex)[order]
    win_sorted = np.asarray(window, dtype=float)[order]

    if th_sorted.size > 1:
        d_th = np.empty_like(th_sorted)
        d_th[0] = 0.5 * (th_sorted[1] - th_sorted[0])
        d_th[-1] = 0.5 * (th_sorted[-1] - th_sorted[-2])
        if th_sorted.size > 2:
            d_th[1:-1] = 0.5 * (th_sorted[2:] - th_sorted[:-2])
    else:
        d_th = np.ones_like(th_sorted)

    lam = max(0.0, float(reg_lambda))
    tikhonov_filter = 1.0 / (1.0 + lam * (th_sorted ** 2))
    eff_filter = win_sorted * tikhonov_filter
    dx = float(np.median(np.diff(x_grid)))

    cdfs = np.zeros((N_steps, N_x), dtype=float)
    chunk = max(1, int(x_chunk_size))

    for i, ds in enumerate(delta_s):
        phi_reg = np.where(eff_filter > 0.0, eff_filter * np.exp(ds * psi_sorted), 0.0 + 0.0j)
        weighted_phi = (phi_reg * d_th) / (2.0 * np.pi)

        p_clean = np.empty(N_x, dtype=float)
        for start in range(0, N_x, chunk):
            end = min(start + chunk, N_x)
            x_sub = x_grid[start:end]
            kernel = np.exp(-1j * x_sub[:, None] * th_sorted[None, :])
            p_sub = np.maximum(np.real(kernel @ weighted_phi), 0.0)
            if c != 0.0:
                p_sub = p_sub * np.exp(-c * x_sub)
            p_clean[start:end] = p_sub

        pdf_norm = float(_trapz(p_clean, x_grid))
        if not np.isfinite(pdf_norm) or pdf_norm <= 0.0:
            raise ValueError(f"Tikhonov inversion yielded non-positive norm at step {i}.")

        pdf = p_clean / pdf_norm
        cdfs[i, :] = np.clip(np.cumsum(pdf) * dx, 0.0, 1.0)

    return cdfs


def compute_increment_cdf_fft_tikhonov(
    psi_hat,
    theta_grid,
    s_grid,
    x_grid=None,
    c=0.0,
    theta_max=None,
    taper_fraction=0.25,
    two_pass=True,
    mass_quantiles=(0.005, 0.995),
    pad_frac=0.15,
    reg_lambda=1e-2,
):
    """
    Computes increment CDFs with Tikhonov / Wiener-like spectral regularization
    and two-pass spatial grid refinement.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)
    delta_s = np.diff(s_grid)

    psi_0 = float(np.real(np.interp(0.0, theta_grid, np.real(psi_hat))))
    window = _build_frequency_window(theta_grid, theta_max=theta_max, taper_fraction=taper_fraction)
    psi_centered = np.where(window > 0.0, psi_hat - psi_0, 0.0 + 0.0j)

    if x_grid is None:
        N = theta_grid.size
        d_theta = float(np.median(np.abs(np.diff(np.sort(theta_grid)))))
        dx = (2.0 * np.pi) / max(N * d_theta, 1e-12)
        x_current = (np.arange(N) - N // 2) * dx
    else:
        x_current = np.asarray(x_grid, dtype=float).ravel()

    cdfs = _eval_cdfs_tikhonov(
        delta_s, psi_centered, window, theta_grid, x_current, c=c, reg_lambda=reg_lambda
    )
    print(f"[Tikhonov lam={reg_lambda}] Pass 1 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    if two_pass and delta_s.size > 0 and x_current.size > 1:
        n_x = x_current.size
        q_lo, q_hi = float(mass_quantiles[0]), float(mass_quantiles[1])
        x_lo_list, x_hi_list = [], []
        for i in range(cdfs.shape[0]):
            c_mono = np.maximum.accumulate(cdfs[i, :])
            idx_lo = min(int(np.searchsorted(c_mono, q_lo, side="left")), n_x - 1)
            idx_hi = min(int(np.searchsorted(c_mono, q_hi, side="right")), n_x - 1)
            x_lo_list.append(x_current[idx_lo])
            x_hi_list.append(x_current[idx_hi])

        ref_min = float(np.min(x_lo_list))
        ref_max = float(np.max(x_hi_list))
        span = max(ref_max - ref_min, float(np.median(np.diff(x_current))) * 10.0)
        x_min_2 = max(float(x_current[0]), ref_min - pad_frac * span)
        x_max_2 = min(float(x_current[-1]), ref_max + pad_frac * span)

        if x_max_2 > x_min_2:
            x_refined = np.linspace(x_min_2, x_max_2, n_x)
            cdfs = _eval_cdfs_tikhonov(
                delta_s, psi_centered, window, theta_grid, x_refined, c=c, reg_lambda=reg_lambda
            )
            x_current = x_refined
        print(f"[Tikhonov lam={reg_lambda}] Pass 2 x_grid: [{x_current[0]:.3f}, {x_current[-1]:.3f}] ({x_current.size} pts)")

    return cdfs, x_current