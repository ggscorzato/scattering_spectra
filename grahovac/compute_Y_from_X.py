import numpy as np
import scipy.interpolate as interpolate
import matplotlib.pyplot as plt

from classic_processes import  (gen_brownian, gen_gbm, gen_fbm, gen_cir, 
                                gen_cauchy, gen_gamma, gen_variance_gamma, gen_alpha_stable,
                                gen_l_multifractal_bm_dilation, gen_planted_pair_l_multifractal,
                                grahovac_psi_brownian, grahovac_psi_fbm, grahovac_psi_cauchy, grahovac_psi_alpha_stable,
                                grahovac_psi_l_multifractal_bm, grahovac_psi_planted_pair,
                                analytical_Y_brownian, analytical_Y_cauchy, 
                                analytical_Y_l_multifractal_bm,analytical_Y_planted_pair)
from estimate_grids import estimate_fft_grids_timerange
from cdf_refinements import (compute_increment_cdf_guarded, estimate_x_grid_from_psi)
from cdf_integrations import (compute_increment_cdf_fft,
                              compute_increment_cdf_fft_gil_pelaez, 
                              compute_increment_cdf_fft_phase_gl, 
                              compute_increment_cdf_fft_tikhonov)
from regime_guard import is_near_deterministic_exponent, build_deterministic_step_cdfs


# =====================================================================
# MODULE 1: Complex Empirical Mellin Transform (CEMT)
# =====================================================================
def compute_cemt(X, theta_grid, c=1.0, max_memory_gb=8):
    """
    Computes the Complex Empirical Mellin Transform at q = c + i*theta.
    
    Parameters:
        X (ndarray): Array of shape (N_paths, K_times) containing sample trajectories.
        theta_grid (K_times, ndarray): Array of length N_theta with angular frequencies.
        c (float): Real shift parameter (default = 1.0).
        max_memory_gb (float): Maximum memory in GB to use for chunking (default = 8).
        
    Returns:
        M_hat (ndarray): Complex matrix of shape (N_theta, K_times) representing M(c + i*theta, t).
    """

    # Normalize 1D inputs to (N_paths, K_times) so chunked averaging works uniformly
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    N_paths, K_times = X.shape
    theta_vec = np.asarray(theta_grid, dtype=float).ravel()  # Ensure theta_grid is 1D
    N_theta = theta_vec.size

    # determine chunk size based on memory budget. Account for complex128 (16 bytes) plus intermediate temporaries (~2x per chunk)
    bytes_per_theta = max(1, N_paths * K_times * 16 * 2)
    budget_bytes = max(1.0, float(max_memory_gb)) * (1024.0 ** 3) # converts GB to bytes
    theta_chunk_size = max(1, int(budget_bytes // bytes_per_theta))
    print(f"Chunking theta into {theta_chunk_size} points per iteration (total {N_theta}) to respect memory budget of {max_memory_gb} GB.") 

    # Compute log-transformed paths for phase calculation: Y = log|X|
    abs_X = np.abs(X)      # (N_paths, K_times)
    nz = abs_X > 0.0
    # 2D amplitude weights independent of theta: shape (N_paths, K_times)
    safe_abs = np.where(nz, abs_X, 1.0)
    weights = np.where(nz, safe_abs ** (c - 1.0), 0.0)
    log_abs = np.where(nz, np.log(safe_abs), 0.0)

    M_hat = np.empty((N_theta, K_times), dtype=np.complex128)

    print(f"Computing CEMT in chunks of {theta_chunk_size} theta points (total {N_theta})...")
    for start in range(0, N_theta, theta_chunk_size):
        print(f"Processing theta index {start}")
        end = min(start + theta_chunk_size, N_theta)
        theta_chunk = theta_vec[start:end, None, None]  # (chunk, 1, 1)

        # Only angular phase varies with theta; weights already zero out non-positive X
        phase = np.exp(1j * theta_chunk * log_abs[None, :, :])
        # Ensemble average over paths yields M_hat(c + i*theta, t)
        M_hat[start:end] = np.mean(weights[None, :, :] * phase, axis=1)

    return M_hat


# =====================================================================
# MODULE 2: Extract Scaling Exponent psi(c + i*theta)
# =====================================================================
def extract_psi(M_hat, t_grid, c=1.0, noise_floor=0, snr_mult=2.0):
    """
    Robustly extracts psi(c + i*theta) from M_hat (shape: N_theta x K_times)
    using amplitude-weighted regression on log|M| and incremental phase steps.
    """
    M_hat = np.asarray(M_hat, dtype=complex)
    t_grid = np.asarray(t_grid, dtype=float)
    N_theta, K_times = M_hat.shape
    psi_hat = np.zeros(N_theta, dtype=complex)

    if K_times < 2:
        return psi_hat

    log_t = np.log(t_grid)
    d_log_t = np.diff(log_t)
    min_mag = snr_mult * noise_floor

    for j in range(N_theta):
        M_j = M_hat[j, :]
        mag = np.abs(M_j)

        # Keep only time steps above the empirical noise floor (fallback to all if too few)
        valid = mag > min_mag
        if np.sum(valid) < 2:
            valid = np.ones(K_times, dtype=bool)

        # 1. Real part: weighted linear regression of log|M| vs log(t)
        log_t_v = log_t[valid]
        log_mag_v = np.log(np.maximum(mag[valid], 1e-15))
        # Normalize weights by peak magnitude to keep least-squares conditioning stable
        w_real = mag[valid] / (np.max(mag[valid]) + 1e-15)
        if np.ptp(log_t_v) > 0.0:
            slope_real, _ = np.polyfit(log_t_v, log_mag_v, 1, w=w_real)
        else:
            slope_real = 0.0

        # 2. Imaginary part: weighted slope of incremental phase differences vs d_log_t
        # Conjugate product extracts wrapped step-to-step phase increments safely
        d_phase = np.angle(M_j[1:] * np.conj(M_j[:-1]))
        w_step = mag[1:] * mag[:-1]
        step_valid = (w_step > 0.0) & (np.abs(d_log_t) > 0.0)
        if min_mag > 0.0:
            step_valid = step_valid & (mag[1:] > min_mag) & (mag[:-1] > min_mag)

        if np.any(step_valid):
            w_s = w_step[step_valid]
            dp_s = d_phase[step_valid]
            dt_s = d_log_t[step_valid]
            denom = np.sum(w_s * (dt_s ** 2))
            # Origin-constrained weighted slope estimate for d(phase)/d(log t)
            slope_imag = (np.sum(w_s * dp_s * dt_s) / denom) if denom > 0.0 else 0.0
        else:
            slope_imag = 0.0

        # Note: for X constructed with -L(s), CEMT reflects Im(psi) relative to Psi_L(theta)
        psi_hat[j] = slope_real + 1j * slope_imag

    return psi_hat



# =====================================================================
# MODULE 4: Levy Path Sampler (Inverse Transform Method) - Irregular Grid
# =====================================================================
def sample_levy_process(cdfs, x_grid, s_grid, N_paths=1):
    """
    Generates Levy process trajectories L(s) on an arbitrary s_grid using 
    Inverse Transform Sampling with step-dependent CDFs.
    
    Parameters:
        cdfs (ndarray): Array of discretized CDFs of shape (M_steps, len(x_grid)),
                        where M_steps = len(s_grid) - 1.
        x_grid (ndarray): Spatial grid corresponding to the CDFs.
        s_grid (ndarray): Arbitrary time grid s_grid (e.g., log(t_grid)).
        N_paths (int): Number of independent paths to generate.
        
    Returns:
        s_grid (ndarray): The input s_grid of shape (M_steps + 1,).
        L (ndarray): Simulated paths array of shape (N_paths, len(s_grid)).
    """
    s_grid = np.asarray(s_grid, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    cdfs = np.asarray(cdfs, dtype=float)
    M_steps = len(s_grid) - 1

    # Ensure each step in s_grid has a corresponding discretized increment CDF row
    if cdfs.shape[0] != M_steps:
        raise ValueError(f"Mismatch: cdfs has {cdfs.shape[0]} rows, but s_grid implies {M_steps} steps.")

    # 1. Pre-sanitize each step's CDF (monotonic, bounded in [0, 1], ending at 1.0)
    cdf_mono = np.empty_like(cdfs)
    for k in range(M_steps):
        row = np.maximum.accumulate(np.clip(cdfs[k, :], 0.0, 1.0))
        row[-1] = 1.0
        cdf_mono[k, :] = row

    # 2. Vectorized sampling across paths via generalized inverse CDF F^{-1}(U)
    L = np.zeros((N_paths, len(s_grid)), dtype=float)
    n_x = x_grid.size

    for k in range(M_steps):
        # Draw uniform random variables for step k across all paths
        U_k = np.random.uniform(1e-5, 1.0 - 1e-5, size=N_paths)

        # Sample step k increments using the first grid index where CDF >= U_k
        idx = np.searchsorted(cdf_mono[k, :], U_k, side="left")
        idx = np.clip(idx, 0, n_x - 1)
        delta_L_k = x_grid[idx]

        # Accumulate path value
        L[:, k + 1] = L[:, k] + delta_L_k

    return L

# =====================================================================
# MODULE 5: Compute the generalized Inverse Lamperti Transform for stochastic self similar process X(t)
# with Levi process L(s). Assume Λ=[1,∞) and T=[1,∞) and use Grahovac's Lemma 2.1, Lemma 4.1, and Theorem 4.2.
# =====================================================================

def compute_L_multifractal_dilation(
    X,
    t_grid,
    L,
    s_grid,
    max_exp_arg=700.0,
):
    """
    Computes the generalized Lamperti / dilation transform in log-space:
        log |Y(s)| = L(s) + log |X(e^s)|,   sign(Y(s)) = sign(X(e^s))

    Parameters
    ----------
    X : ndarray
        Input process trajectories of shape (N_X, K_times).
    t_grid : array-like
        Time grid with entries >= 1.0.
    L : ndarray
        Simulated Lévy trajectories of shape (N_L, K_times) or (K_times,).
    s_grid : array-like
        Log-time grid s = log(t) with entries >= 0.0.
    return_linear : bool, default=False
        If True, also returns a safe linear reconstruction Y_lin where
        log_abs_Y is clipped to [-max_exp_arg, max_exp_arg] to avoid
        inf/NaN overflow in downstream plots/moments.
    max_exp_arg : float, default=700.0
        Maximum exponent magnitude allowed when reconstructing Y_lin.

    Returns
    -------
    log_abs_Y : ndarray of shape (N, K_times)
        Log-magnitude log |Y(s)| = L(s) + log |X(e^s)| (-inf where X == 0).
    sign_Y : ndarray of shape (N, K_times)
        Sign array (-1.0, 0.0, or +1.0) matching X.
    Y_lin : ndarray of shape (N, K_times), optional
        Returned only when return_linear=True; overflow-safe linear Y(s).
    """
    t_grid = np.asarray(t_grid, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)

    # Enforce the dilation-domain support required by Lemma 2.1 / Remark 4.1
    if np.any(t_grid < 1.0) or np.any(s_grid < 0.0):
        raise ValueError("Grid points for t must be >= 1.0 and s = log(t) >= 0.0 for Lambda = [1, inf).")

    # Promote 1D trajectory inputs to 2D (paths, time)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[None, :]

    L_arr = np.asarray(L, dtype=float)
    if L_arr.ndim == 1:
        L_arr = L_arr[None, :]

    if X_arr.shape[1] != L_arr.shape[1]:
        raise ValueError(
            f"Time dimension mismatch: X has {X_arr.shape[1]} steps, L has {L_arr.shape[1]} steps."
        )

    # Broadcast a single L realization across all X paths, or pair path-by-path up to min N
    if L_arr.shape[0] == 1:
        X_sub = X_arr
        L_sub = np.broadcast_to(L_arr, X_sub.shape)
    else:
        N = min(X_arr.shape[0], L_arr.shape[0])
        X_sub = X_arr[:N, :]
        L_sub = L_arr[:N, :]

    # Decompose X into magnitude/sign and apply the inverse Lamperti shift in log space
    abs_X = np.abs(X_sub)
    sign_Y = np.sign(X_sub)
    nz = abs_X > 0.0

    log_abs_Y = np.full(X_sub.shape, -np.inf, dtype=float)
    log_abs_Y[nz] = L_sub[nz] + np.log(abs_X[nz])

    # Clip exponent arguments before np.exp to avoid overflow in linear diagnostics
    clipped_log_abs = np.where(
        nz,
        np.clip(log_abs_Y, -float(max_exp_arg), float(max_exp_arg)),
        -np.inf,
    )
    Y_lin = np.where(nz, sign_Y * np.exp(clipped_log_abs), 0.0)
    return  Y_lin, log_abs_Y, sign_Y

# =====================================================================
# MAIN / SYNTHETIC TEST SUITE
# =====================================================================
if __name__ == "__main__":
    np.random.seed(42)
    print("--- STARTING PIPELINE TEST ON SYNTHETIC DATA ---")

    # Choose one of:
    #   "brownian" | "cauchy" | "alpha_stable" | "l_multifractal_bm" | "planted_pair"
    process_mode = "planted_pair"

    # -----------------------------------------------------------------
    # Step 0: Synthetic Data Generation (refer to classic_processes.py)
    # -----------------------------------------------------------------
    print(f"Module 0: Synthetic Data Generation (mode={process_mode})")
    # plotting options
    logploty = True

    t_grid = np.linspace(1.0, 10.0, 100)
    print("t_grid shape:", t_grid.shape)
    N_samples = 10000
    # Drop the initial t=1.0 index so s_grid starts with positive increments if needed
    use_last = 99
    num_t = len(t_grid)
    times_used = [i for i in range(num_t-use_last, num_t)]
    c_shift = 1.0  # Real shift parameter for Mellin transform

    S0 = 0.0 # must be 0 for self-similarity
    mu = 0.0 # must be 0 for self-similarity
    gamma = 1.0
    sigma = 1.0
    alpha = 1.5
    sigma_L = 0.35
    mu_L = -0.5 * (sigma_L ** 2)
    ou_lambda = 0.5
    y0_std = 1.0
    planted_driver = "variance_gamma"
    planted_driver_params = {"theta1": -0.1, "sigma": 0.25, "nu": 0.3}

    heavy_tailed = process_mode in {"cauchy", "alpha_stable"}
    Y_planted = None

    if process_mode == "brownian":
        X_synthetic = gen_brownian(t_grid, S0, mu, sigma, N=N_samples)
    elif process_mode == "cauchy":
        X_synthetic = gen_cauchy(t_grid, S0, gamma, N=N_samples)
    elif process_mode == "alpha_stable":
        X_synthetic = gen_alpha_stable(t_grid, S0, alpha, sigma, N=N_samples)
    elif process_mode == "l_multifractal_bm":
        X_synthetic, Y_planted, _ = gen_l_multifractal_bm_dilation(
            t_grid,
            sigma_L=sigma_L,
            mu_L=mu_L,
            ou_lambda=ou_lambda,
            y0_std=y0_std,
            N=N_samples,
            return_components=True,
        )
    elif process_mode == "planted_pair":
        X_synthetic, Y_planted, _, _ = gen_planted_pair_l_multifractal(
            t_grid,
            driver=planted_driver,
            driver_params=planted_driver_params,
            N=N_samples,
            return_components=True,
        )
    else:
        raise ValueError(f"Unsupported process_mode: {process_mode}")

    # Ensure 2D shape (N_samples, num_t) for downstream slicing
    X_synthetic = np.atleast_2d(np.asarray(X_synthetic, dtype=float))
    if Y_planted is not None:
        Y_planted = np.atleast_2d(np.asarray(Y_planted, dtype=float))


    print("Module 0.1: Estimating optimal theta_grid bounds...")
    grid_struct = estimate_fft_grids_timerange(
        X_synthetic, 
        t_grid, 
        times_used, 
        N_fft=2048, 
        is_heavy_tailed=heavy_tailed, 
        snr_mult=30, 
        theta_max=1.0
    )

    theta_grid = grid_struct['theta_grid']
    theta_max = grid_struct['theta_max']
    freq_mask = np.abs(theta_grid) <= theta_max
    print("theta_grid shape:", theta_grid.shape, "| active points:", int(np.sum(freq_mask)), "| theta_max:", theta_max)
    mid_idx = int(np.ceil(len(theta_grid) / 2)) - 1
    print("theta_grid min, med, max:", theta_grid[0], theta_grid[mid_idx], theta_grid[-1])
    x_grid = grid_struct['x_grid']
    print("x_grid shape:", x_grid.shape)
    mid_idx = int(np.ceil(len(x_grid) / 2)) - 1
    print("x_grid min, med, max:", x_grid[0], x_grid[mid_idx], x_grid[-1])
    s_grid = grid_struct['s_grid']
    print("s_grid shape:", s_grid.shape)
    mid_idx = int(np.ceil(len(s_grid) / 2)) - 1
    print("s_grid min, med, max:", s_grid[0], s_grid[mid_idx], s_grid[-1])
    t_grid_sub = t_grid[times_used]
    s_grid_sub = s_grid[times_used]
    noise_floor = grid_struct['noise_floor']

    print("Module 0.2: Analytical psi(theta)")
    psi_true = np.zeros_like(theta_grid, dtype=complex)
    if process_mode == "brownian":
        psi_true[freq_mask] = grahovac_psi_brownian(theta_grid[freq_mask], sigma)
    elif process_mode == "cauchy":
        psi_true[freq_mask] = grahovac_psi_cauchy(theta_grid[freq_mask], gamma)
    elif process_mode == "alpha_stable":
        psi_true[freq_mask] = grahovac_psi_alpha_stable(theta_grid[freq_mask], alpha, sigma)
    elif process_mode == "l_multifractal_bm":
        psi_true[freq_mask] = grahovac_psi_l_multifractal_bm(
            theta_grid[freq_mask], mu_L=mu_L, sigma_L=sigma_L
        )
    elif process_mode == "planted_pair":
        psi_true[freq_mask] = grahovac_psi_planted_pair(
            theta_grid[freq_mask], driver=planted_driver, params=planted_driver_params
        )
                                                      
    print("Module 1: Computing Complex Empirical Mellin Transform...")
    M_hat = np.zeros((len(theta_grid), len(times_used)), dtype=np.complex128)
    M_hat[freq_mask, :] = compute_cemt(X_synthetic[:, times_used], theta_grid[freq_mask], c=c_shift, max_memory_gb=16)
    
    print("Module 2: Extracting scaling exponent psi(c + i*theta)...")
    psi_hat = np.zeros(len(theta_grid), dtype=complex)
    psi_hat[freq_mask] = extract_psi(M_hat[freq_mask, :], t_grid_sub, c=c_shift, noise_floor=noise_floor, snr_mult=2.0)
    print("psi_hat shape:", psi_hat.shape)
    
    print("Module 3: Inverting Fourier transform to compute CDF...")
    cdf, x_grid = compute_increment_cdf_guarded(compute_increment_cdf_fft_gil_pelaez,
                                                psi_hat, theta_grid, s_grid_sub, x_grid=None, c=0.0, 
                                                theta_max=None, taper_fraction=0.25,
                                                two_pass=True, mass_quantiles=(0.005, 0.995), pad_frac=0.15)
    
    print("Module 4: Sampling Levy Process trajectories...")
    L_paths = sample_levy_process(cdf, x_grid, s_grid_sub, N_paths = 1000)

    print("Module 5: Computing Stationary Process Y(s)...")
    Y, logabsY, signY= compute_L_multifractal_dilation(X_synthetic[:,times_used], t_grid_sub, 
                                                       L_paths, s_grid_sub, 
                                                       max_exp_arg=700.0)
    # Analytical / planted reference Y(s) on times_used
    if process_mode == "brownian":
        Y_analytic = analytical_Y_brownian(t_grid_sub, X_synthetic[:, times_used], S0=S0)
    elif process_mode == "cauchy":
        Y_analytic = analytical_Y_cauchy(t_grid_sub, X_synthetic[:, times_used], S0=S0)
    elif process_mode == "l_multifractal_bm":
        Y_planted_sub = Y_planted[:, times_used] if Y_planted is not None else None
        Y_analytic = analytical_Y_l_multifractal_bm(
            t_grid_sub, y0_std=y0_std, N=N_samples, Y_planted=Y_planted_sub
        )
    elif process_mode == "planted_pair":
        Y_planted_sub = Y_planted[:, times_used] if Y_planted is not None else None
        Y_analytic = analytical_Y_planted_pair(
            t_grid_sub, y0_std=y0_std, N=N_samples, Y_planted=Y_planted_sub
        )
    else:
        Y_analytic = None

    print("--- PIPELINE EXECUTION COMPLETE ---")

    # -----------------------------------------------------------------
    # Diagnostics & Plotting
    # -----------------------------------------------------------------

    print("--- GENERATING DIAGNOSTIC PLOTS ---")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. Trajectories of Synthetic Input Process X(t)
    axes[0, 0].plot(t_grid_sub, X_synthetic[:20, times_used].T, alpha=0.5, linewidth=1)
    axes[0, 0].set_title("Input Process Trajectories $X(t)$ (First 20 Paths)")
    axes[0, 0].set_xlabel("Time $t$")
    axes[0, 0].set_ylabel("$X(t)$")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # 2. Estimated Exponent psi_hat vs Theoretical Benchmark
    axes[0, 1].plot(theta_grid[freq_mask], np.real(psi_hat[freq_mask]), 'b-', label="Estimated Re$(\\hat{\\psi})$")
    axes[0, 1].plot(theta_grid[freq_mask], np.real(psi_true[freq_mask]), 'r--', label="Theoretical Re$(\\psi)$")
    axes[0, 1].plot(theta_grid[freq_mask], np.imag(psi_hat[freq_mask]), 'g-', label="Estimated Im$(\\hat{\\psi})$")
    axes[0, 1].plot(theta_grid[freq_mask], np.imag(psi_true[freq_mask]), 'm--', label="Theoretical Im$(\\psi)$")
    axes[0, 1].set_title("Exponent $\\psi(c + i\\theta)$ vs Theoretical")
    axes[0, 1].set_xlabel("Frequency $\\theta$")
    axes[0, 1].set_ylabel("$\\psi$")
    axes[0, 1].legend(fontsize="small")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # 3. Step-Dependent CDFs across s_grid
    for step_idx in range(0, cdf.shape[0], max(1, cdf.shape[0] // 5)):
        axes[1, 0].plot(x_grid, cdf[step_idx, :], label=f"Step {step_idx} ($\\Delta s$={np.diff(s_grid)[step_idx]:.3f})")
    axes[1, 0].set_xlim([x_grid[0], x_grid[-1]])
    axes[1, 0].set_title("Recovered Increment CDFs $F_{\\Delta L}(x)$")
    axes[1, 0].set_xlabel("$x$")
    axes[1, 0].set_ylabel(r"Probability $P(\Delta L \leq x)$")
    axes[1, 0].legend(fontsize="small")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # 4. Sampled Levy Trajectories L(s)
    axes[1, 1].plot(s_grid_sub, L_paths[:20, :].T, alpha=0.6, linewidth=1)
    axes[1, 1].plot(s_grid_sub, np.mean(L_paths, axis=0), 'k--', linewidth=2, label="Ensemble Mean")
    axes[1, 1].set_title("Sampled Lévy Paths $L(s)$ (First 20 Paths)")
    axes[1, 1].set_xlabel("Log-Time $s = \\log(t)$")
    axes[1, 1].set_ylabel("$L(s)$")
    axes[1, 1].legend(fontsize="small")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    # 5. Stationary Process |Y(s)| Paths on a log y-axis
    if logploty:
        axes[2, 0].plot(s_grid_sub, np.abs(Y[:20, :]).T, alpha=0.5, linewidth=1)
        axes[2, 0].set_yscale("log")
        axes[2, 0].set_title("Stationary Process $|Y(s)| = e^{L(s)} |X(e^s)|$")
        axes[2, 0].set_ylabel("$|Y(s)|$ (log scale)")
    else:
        axes[2, 0].plot(s_grid_sub, Y[:20, :].T, alpha=0.5, linewidth=1)
        axes[2, 0].set_title("Stationary Process $Y(s) = e^{L(s)} X(e^s)$")
        axes[2, 0].set_xlabel("Log-Time $s$")
        axes[2, 0].set_ylabel("$Y(s)$")
    axes[2, 0].set_xlabel("Log-Time $s$")
    axes[2, 0].grid(True, linestyle="--", alpha=0.5)

    # 6. Stationarity Check: Median and IQR of log|Y(s)| vs Analytical Reference
    finite_log_Y = np.where(np.isfinite(logabsY), logabsY, np.nan)
    q25 = np.nanpercentile(finite_log_Y, 25, axis=0)
    q50 = np.nanpercentile(finite_log_Y, 50, axis=0)
    q75 = np.nanpercentile(finite_log_Y, 75, axis=0)

    axes[2, 1].plot(s_grid_sub, q50, "b-", linewidth=2, label="Computed Median $\\log|Y(s)|$")
    axes[2, 1].fill_between(s_grid_sub, q25, q75, color="b", alpha=0.2, label="Computed IQR (25th–75th)")

    if Y_analytic is not None:
        abs_Y_ana = np.abs(np.atleast_2d(np.asarray(Y_analytic, dtype=float)))
        log_abs_Y_ana = np.where(abs_Y_ana > 0.0, np.log(np.maximum(abs_Y_ana, 1e-300)), np.nan)
        q25_a = np.nanpercentile(log_abs_Y_ana, 25, axis=0)
        q50_a = np.nanpercentile(log_abs_Y_ana, 50, axis=0)
        q75_a = np.nanpercentile(log_abs_Y_ana, 75, axis=0)

        axes[2, 1].plot(s_grid_sub, q50_a, "r--", linewidth=2, label="Analytical Median $\\log|Y(s)|$")
        axes[2, 1].fill_between(
            s_grid_sub, q25_a, q75_a, color="r", alpha=0.12, label="Analytical IQR (25th–75th)"
        )

        med_err = float(np.nanmax(np.abs(q50 - q50_a)))
        iqr_err = float(np.nanmax(np.abs((q75 - q25) - (q75_a - q25_a))))
        print(f"[Y(s) IQR Check - {process_mode}] max |median_num - median_ana| = {med_err:.4e}")
        print(f"[Y(s) IQR Check - {process_mode}] max |iqr_num    - iqr_ana|    = {iqr_err:.4e}")

    axes[2, 1].set_title("Stationarity Diagnostic of $\\log|Y(s)|$ (Median & IQR)")
    axes[2, 1].set_xlabel("Log-Time $s$")
    axes[2, 1].set_ylabel("$\\log|Y(s)|$")
    axes[2, 1].legend(fontsize="small")
    axes[2, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()
    print("--- DIAGNOSTICS COMPLETE ---")