import numpy as np
import pkg_resources
import scipy.interpolate as interpolate
import scipy.fft as fft
import matplotlib.pyplot as plt

from classic_processes import  (gen_brownian, gen_gbm, gen_fbm, gen_cir, gen_cauchy, gen_gamma, gen_variance_gamma, gen_alpha_stable,
                                grahovac_psi_brownian, grahovac_psi_fbm, grahovac_psi_cauchy, grahovac_psi_alpha_stable)
from estimate_grids import estimate_fft_grids_timerange

print(f"NumPy version: {pkg_resources.get_distribution('numpy').version}")
# =====================================================================
# MODULE 1: Complex Empirical Mellin Transform (CEMT)
# =====================================================================
def compute_cemt(X, theta_grid, c=1.0, max_memory_mb=1024):
    """
    Computes the Complex Empirical Mellin Transform at q = c + i*theta.
    
    Parameters:
        X (ndarray): Array of shape (N_paths, K_times) containing sample trajectories.
        theta_grid (K_times, ndarray): Array of length N_theta with angular frequencies.
        c (float): Real shift parameter (default = 1.0).
        max_memory_mb (float): Maximum memory in MB to use for chunking (default = 1024).
        
    Returns:
        M_hat (ndarray): Complex matrix of shape (N_theta, K_times) representing M(c + i*theta, t).
    """

    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    N_paths, K_times = X.shape
    theta_vec = np.asarray(theta_grid, dtype=float).ravel()  # Ensure theta_grid is 1D
    N_theta = theta_vec.size

    # determine chunk size based on memory budget. Account for complex128 (16 bytes) plus intermediate temporaries (~2x per chunk)
    bytes_per_theta = max(1, N_paths * K_times * 16 * 2)
    budget_bytes = max(1.0, float(max_memory_mb)) * (1024.0 ** 2) # converts MB to bytes
    theta_chunk_size = max(1, int(budget_bytes // bytes_per_theta))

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
        w_real = mag[valid] / (np.max(mag[valid]) + 1e-15)
        if np.ptp(log_t_v) > 0.0:
            slope_real, _ = np.polyfit(log_t_v, log_mag_v, 1, w=w_real)
        else:
            slope_real = 0.0

        # 2. Imaginary part: weighted slope of incremental phase differences vs d_log_t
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
            slope_imag = (np.sum(w_s * dp_s * dt_s) / denom) if denom > 0.0 else 0.0
        else:
            slope_imag = 0.0

        psi_hat[j] = slope_real + 1j * slope_imag

    return psi_hat


# =====================================================================
# MODULE 3: Fourier Inversion & Exponential Untilted CDF Construction
# =====================================================================
def compute_increment_cdf_fft(psi_hat, theta_grid, s_grid, c=0.0, theta_max=None, taper_fraction=0.25):
    """
    Inverts the characteristic exponent using scipy.fft.ifft with a smooth
    frequency taper to obtain the increment CDF F_dL(x) and spatial grid x_grid.

    Parameters
    ----------
    psi_hat : ndarray
        Estimated psi(c + i*theta) of length N_theta.
    theta_grid : ndarray
        Frequency grid of length N_theta.
    s_grid : ndarray
        Arbitrary time grid s_grid (e.g., log(t_grid)).
    c : float, optional
        Real shift parameter. Use 0.0 for direct characteristic-function inversion
        without an extra spatial exponential weight. Default is 0.0.
    theta_max : float or None, optional
        Outer frequency cutoff; frequencies with |theta| >= theta_max are zeroed.
        If None, uses max(|theta_grid|).
    taper_fraction : float, optional
        Fraction of [0, theta_max] over which a smooth cosine roll-off tapers
        the spectrum to 0.0 (clamped to [0.0, 1.0]). Default is 0.25.

    Returns
    -------
    cdfs : ndarray
        Array of CDFs of shape (len(s_grid) - 1, N) evaluated on x_grid.
    x_grid : ndarray
        Spatial grid matching FFT resolution.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    theta_grid = np.asarray(theta_grid, dtype=float)
    psi_hat = np.asarray(psi_hat, dtype=complex)

    delta_s = np.diff(s_grid)
    N = len(theta_grid)
    d_theta = theta_grid[1] - theta_grid[0]

    # 1. Normalize exponent at theta = 0 so phi(0) = 1
    psi_c = float(np.real(np.interp(0.0, theta_grid, np.real(psi_hat))))

    # 2. Consistent spatial grid x_grid dual to theta_grid
    dx = (2.0 * np.pi) / (N * d_theta)
    x_grid = (np.arange(N) - N // 2) * dx

    # 3. Build smooth window (passband = 1, cosine roll-off to 0, stopband = 0)
    theta_cutoff = float(np.max(np.abs(theta_grid))) if theta_max is None else float(theta_max)
    taper_frac = float(np.clip(taper_fraction, 0.0, 1.0))
    taper_start = (1.0 - taper_frac) * theta_cutoff

    abs_theta = np.abs(theta_grid)
    window = np.ones(N, dtype=float)

    if taper_frac > 0.0 and theta_cutoff > taper_start:
        roll_mask = (abs_theta > taper_start) & (abs_theta < theta_cutoff)
        u = (abs_theta[roll_mask] - taper_start) / (theta_cutoff - taper_start)
        # Smooth C^1 cosine roll-off from 1.0 down to 0.0
        window[roll_mask] = 0.5 * (1.0 + np.cos(np.pi * u))

    window[abs_theta >= theta_cutoff] = 0.0

    psi_centered = np.where(window > 0.0, psi_hat - psi_c, 0.0 + 0.0j)
    cdfs = np.zeros((len(delta_s), N), dtype=float)

    # 4. Invert tapered characteristic function for each step delta_s_i
    for i, ds in enumerate(delta_s):
        phi_tilted = np.where(window > 0.0, window * np.exp(ds * psi_centered), 0.0 + 0.0j)

        phi_shifted = fft.ifftshift(phi_tilted)
        p_tilde_shifted = fft.ifft(phi_shifted) * (N * d_theta / (2.0 * np.pi))
        p_tilde = np.real(fft.fftshift(p_tilde_shifted))

        p_clean = np.maximum(p_tilde, 0.0)
        if c != 0.0:
            p_clean = p_clean * np.exp(-c * x_grid)

        pdf_norm = np.trapz(p_clean, dx=dx)
        if pdf_norm > 0.0:
            pdf = p_clean / pdf_norm
        else:
            raise ValueError(
                f"PDF integration yielded 0 at step {i} (delta_s={ds}). Ensure theta_grid covers enough decay."
            )

        cdf = np.cumsum(pdf) * dx
        cdfs[i, :] = np.clip(cdf, 0.0, 1.0)

    return cdfs, x_grid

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
    s_grid = np.asarray(s_grid)
    M_steps = len(s_grid) - 1
    
    if cdfs.shape[0] != M_steps:
        raise ValueError(f"Mismatch: cdfs has {cdfs.shape[0]} rows, but s_grid implies {M_steps} steps.")

    # 1. Pre-build an inverse CDF interpolator for EACH time step k
    inv_cdfs = []
    for k in range(M_steps):
        cdf_k = cdfs[k, :]
        # Ensure CDF is strictly monotonic for interpolation
        cdf_clean, unique_indices = np.unique(cdf_k, return_index=True)
        x_clean = x_grid[unique_indices]
        
        inv_cdf_k = interpolate.interp1d(
            cdf_clean, 
            x_clean, 
            bounds_error=False, 
            fill_value=(x_grid[0], x_grid[-1])
        )
        inv_cdfs.append(inv_cdf_k)

    # 2. Vectorized sampling across paths using step-specific inverse CDFs
    L = np.zeros((N_paths, len(s_grid)))
    
    for k in range(M_steps):
        # Draw uniform random variables for step k across all paths
        U_k = np.random.uniform(1e-5, 1 - 1e-5, size=N_paths)
        
        # Sample step k increments for all paths using step k's inverse CDF
        delta_L_k = inv_cdfs[k](U_k)
        
        # Accumulate path value
        L[:, k + 1] = L[:, k] + delta_L_k

    return L

# =====================================================================
# MODULE 5: Compute the generalized Inverse Lamperti Transform for stochastic self similar process X(t)
# with Levi process L(s). Assume Λ=[1,∞) and T=[1,∞) and use Grahovac's Lemma 2.1, Lemma 4.1, and Theorem 4.2.
# =====================================================================
def compute_L_multifractal_dilation(X, t_grid, L, s_grid):
    """
    Computes the stationary process Y(s) = e^{L(s)} * X(e^s)
    for the dilation case: Lambda = [1, inf) and T = [1, inf).
    """
    t_grid = np.asarray(t_grid)
    s_grid = np.asarray(s_grid)

    if np.any(t_grid < 1.0) or np.any(s_grid < 0.0):
        raise ValueError("Grid points for t must be >= 1.0 and s = log(t) >= 0.0 for Lambda = [1, inf).")

    X = np.asarray(X)
    L = np.asarray(L)
    if L.ndim == 1:
        L = L[None, :]

    N_X, _ = X.shape
    N_L, _ = L.shape

    if N_L == 1:
        # Broadcast single deterministic scaling trajectory across all X paths
        exp_L = np.exp(L)
        Y_process = exp_L * X
    else:
        N = min(N_X, N_L)
        exp_L = np.exp(L[:N, :])
        Y_process = exp_L * X[:N, :]

    return Y_process


# =====================================================================
# MAIN / SYNTHETIC TEST SUITE
# =====================================================================
if __name__ == "__main__":
    np.random.seed(42)
    print("--- STARTING PIPELINE TEST ON SYNTHETIC DATA ---")
    
    # -----------------------------------------------------------------
    # Step 0: Synthetic Data Generation (refer to classic_processes.py)
    # -----------------------------------------------------------------
    print("Module 0: Synthetic Data Generation")
    t_grid = np.linspace(1.0, 10.0, 100)
    print("t_grid shape:", t_grid.shape)
    N_samples = 1000000
    use_last = 99
    num_t = len(t_grid)
    times_used = [i for i in range(num_t-use_last, num_t)]
    c_shift = 1.0  # Real shift parameter for Mellin transform

    # chose process
    S0 = 0.0 # must be 0 for self-similarity
    mu = 0.0 # must be 0 for self-similarity
    gamma = 1.0
    sigma = 1.0
    alpha = 1.5

    # select the synthetic process to generate
    heavy_tailed = True
    #X_synthetic = gen_brownian(t_grid, S0, mu, sigma, N=N_samples)
    X_synthetic = gen_cauchy(t_grid, S0, gamma, N=N_samples)
    #X_synthetic = gen_alpha_stable(t_grid, S0, alpha, sigma, N=N_samples)

    print("Module 0.1: Estimating optimal theta_grid bounds...")
    grid_struct = estimate_fft_grids_timerange(X_synthetic, t_grid, times_used, 
                                               N_fft=2048, is_heavy_tailed=heavy_tailed, 
                                               snr_mult=30, theta_max=1.0)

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
    t_grid = t_grid[times_used]
    s_grid = s_grid[times_used]
    noise_floor = grid_struct['noise_floor']

    print("Module 0.2: Analytical psi(theta)")
    psi_true = np.zeros_like(theta_grid, dtype=complex)
    #psi_true[freq_mask] = grahovac_psi_brownian(theta_grid[freq_mask], sigma)
    psi_true[freq_mask] = grahovac_psi_cauchy(theta_grid[freq_mask], gamma)
    #psi_true[freq_mask] = grahovac_psi_alpha_stable(theta_grid[freq_mask], alpha, sigma)

    print("Module 1: Computing Complex Empirical Mellin Transform...")
    M_hat = np.zeros((len(theta_grid), len(times_used)), dtype=np.complex128)
    M_hat[freq_mask, :] = compute_cemt(X_synthetic[:, times_used], theta_grid[freq_mask], c=c_shift)
    
    print("Module 2: Extracting scaling exponent psi(c + i*theta)...")
    psi_hat = np.zeros(len(theta_grid), dtype=complex)
    psi_hat[freq_mask] = extract_psi(M_hat[freq_mask, :], t_grid, c=c_shift, noise_floor=noise_floor, snr_mult=2.0)
    print("psi_hat shape:", psi_hat.shape)
    
    print("Module 3: Inverting Fourier transform to compute CDF...")
    cdf, x_grid = compute_increment_cdf_fft(psi_hat, theta_grid, s_grid, c=0.0, theta_max=None, taper_fraction=0.25)
    
    print("Module 4: Sampling Levy Process trajectories...")
    L_paths = sample_levy_process(cdf, x_grid, s_grid, N_paths = 1000)

    print("Module 5: Computing Stationary Process Y(s)...")
    Y = compute_L_multifractal_dilation(X_synthetic[:,times_used], t_grid, 
                                        L_paths, s_grid)
    
    print("--- PIPELINE EXECUTION COMPLETE ---")

    # -----------------------------------------------------------------
    # Diagnostics & Plotting
    # -----------------------------------------------------------------

    print("--- GENERATING DIAGNOSTIC PLOTS ---")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. Trajectories of Synthetic Input Process X(t)
    axes[0, 0].plot(t_grid, X_synthetic[:20, times_used].T, alpha=0.5, linewidth=1)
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
    axes[1, 0].set_xlim([-2.0, 2.0])
    axes[1, 0].set_title("Recovered Increment CDFs $F_{\\Delta L}(x)$")
    axes[1, 0].set_xlabel("$x$")
    axes[1, 0].set_ylabel(r"Probability $P(\Delta L \leq x)$")
    axes[1, 0].legend(fontsize="small")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # 4. Sampled Levy Trajectories L(s)
    axes[1, 1].plot(s_grid, L_paths[:20, :].T, alpha=0.6, linewidth=1)
    axes[1, 1].plot(s_grid, np.mean(L_paths, axis=0), 'k--', linewidth=2, label="Ensemble Mean")
    axes[1, 1].set_title("Sampled Lévy Paths $L(s)$ (First 20 Paths)")
    axes[1, 1].set_xlabel("Log-Time $s = \\log(t)$")
    axes[1, 1].set_ylabel("$L(s)$")
    axes[1, 1].legend(fontsize="small")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    # 5. Stationary Process Y(s) Paths
    axes[2, 0].plot(s_grid, Y[:20, :].T, alpha=0.5, linewidth=1)
    axes[2, 0].set_title("Stationary Process $Y(s) = e^{L(s)} X(e^s)$")
    axes[2, 0].set_xlabel("Log-Time $s$")
    axes[2, 0].set_ylabel("$Y(s)$")
    axes[2, 0].grid(True, linestyle="--", alpha=0.5)

    # 6. Stationarity Check: Mean and Standard Deviation of Y(s) over s
    mean_Y = np.mean(Y, axis=0)
    std_Y = np.std(Y, axis=0)
    axes[2, 1].plot(s_grid, mean_Y, 'b-', label="Mean $\\mathbb{E}[Y(s)]$")
    axes[2, 1].plot(s_grid, std_Y, 'r-', label="Std $\\sigma[Y(s)]$")
    axes[2, 1].set_title("Stationarity Diagnostic of $Y(s)$ over Time $s$")
    axes[2, 1].set_xlabel("Log-Time $s$")
    axes[2, 1].set_ylabel("Value")
    axes[2, 1].legend(fontsize="small")
    axes[2, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()
    print("--- DIAGNOSTICS COMPLETE ---")