import numpy as np
import pkg_resources
import scipy.interpolate as interpolate
import scipy.signal as signal
import matplotlib.pyplot as plt
import scipy.fft as fft

print(f"NumPy version: {pkg_resources.get_distribution('numpy').version}")
# =====================================================================
# MODULE 0: Estimate theta_grid bounds based on empirical data
# =====================================================================
def estimate_theta_grid(X, t_grid, c=1.0, max_theta_cap=5000.0):
    """
    Dynamically estimates optimal theta_grid bounds (theta_max, d_theta) 
    based on empirical variance and characteristic function decay.
    X: ndarray of shape (N_paths, K_times) containing sample trajectories.
    t_grid: ndarray of length K_times with time points t_k.
    c: Real shift parameter (default = 1.0).
    max_theta_cap: Maximum allowed theta to prevent excessive grid size.
    Returns:
        theta_grid: ndarray of length N_theta with angular frequencies.
        s_grid: ndarray of length K_times with log(t_k) values.
    """

    # 1. Estimate spatial spread using robust statistics on log-data at t_1
    log_X = np.log(np.abs(X[:, 0]))  # Using first time step t_1

    # Robust standard deviation via Interquartile Range (IQR)
    q75, q25 = np.percentile(log_X, [75, 25])
    iqr = q75 - q25
    sigma_log_X = iqr / 1.349 if iqr > 0 else np.std(log_X)

    # Compute delta_s on log-time grid
    s_grid = np.log(t_grid)
    delta_s = np.diff(s_grid)
    max_delta_s = np.max(delta_s)

    # 2. Compute bounded X_max (Robust scale + max percentile cap)
    # Scaling by sqrt(max_delta_s) matches diffusive scaling and avoids over-estimating
    scale_estimate = 6.0 * np.sqrt(max_delta_s) * sigma_log_X
    percentile_cap = np.percentile(np.abs(log_X), 99.9)  # Ignores top 0.1% extreme outliers

    # Hard maximum cap to strictly prevent memory/grid explosion (e.g., 20.0 in log-space)
    X_cap = 20.0  

    X_max = min(max(scale_estimate, percentile_cap, 1.0), X_cap)

    # Set step size based on Nyquist condition
    d_theta = np.pi / X_max
    
    # 2. Search for theta_max where M(c + i*theta) decays below target_eps
    base_magnitude = np.mean(np.abs(X[:, 0])**c)

    target_eps = 2/np.sqrt(N_paths)  # Target decay threshold
    theta = d_theta
    while theta < max_theta_cap:
        # Sample characteristic function at current theta
        terms = (np.abs(X[:, 0])**c) * np.exp(1j * theta * log_X)
        M_val = np.abs(np.mean(terms)) / base_magnitude
        print("M_val, theta: ", (M_val, theta))
        
        if M_val <= target_eps:
            break
        theta += d_theta
        
    theta_max = min(theta, max_theta_cap)
    
    # Ensure symmetric, evenly spaced grid with odd number of points (includes 0)
    N_points = int(2 * np.ceil(theta_max / d_theta) + 1)
    theta_grid = np.linspace(-theta_max, theta_max, N_points)
    
    print(f"[Grid Estimator] Estimated X_max: {X_max:.2f}")
    print(f"[Grid Estimator] Step d_theta: {d_theta:.4f}")
    print(f"[Grid Estimator] Theta bounds: [-{theta_max:.2f}, {theta_max:.2f}] ({N_points} points)")
    
    return theta_grid, s_grid

# =====================================================================
# MODULE 1: Complex Empirical Mellin Transform (CEMT)
# =====================================================================
def compute_cemt(X, t_grid, theta_grid, c=1.0):
    """
    Computes the Complex Empirical Mellin Transform at q = c + i*theta.
    
    Parameters:
        X (ndarray): Array of shape (N_paths, K_times) containing sample trajectories.
        t_grid (ndarray): Array of length K_times with time points t_k.
        theta_grid (ndarray): Array of length N_theta with angular frequencies.
        c (float): Real shift parameter (default = 1.0).
        
    Returns:
        M_hat (ndarray): Complex matrix of shape (N_theta, K_times) representing M(c + i*theta, t).
    """
    N_paths, K_times = X.shape
    N_theta = len(theta_grid)
    M_hat = np.zeros((N_theta, K_times), dtype=complex)
    
    # Compute log-transformed paths for phase calculation: Y = log|X|
    log_X = np.log(np.abs(X))
    
    for k in range(K_times):
        X_k = np.abs(X[:, k])
        log_X_k = log_X[:, k]
        
        # Base magnitude factor: |X|^c
        base_mag = X_k**c
        
        for j, theta in enumerate(theta_grid):
            # Term inside average: |X|^c * exp(i * theta * log|X|)
            terms = base_mag * np.exp(1j * theta * log_X_k)
            M_hat[j, k] = np.mean(terms)
            
    return M_hat


# =====================================================================
# MODULE 2: Extract Scaling Exponent psi(c + i*theta)
# =====================================================================
def extract_psi(M_hat, t_grid, theta_grid, c=1.0):
    """
    Extracts psi(c + i*theta) via linear regression of log-magnitude and unwrapped phase 
    against log(t).
    
    Parameters:
        M_hat (ndarray): Matrix of shape (N_theta, K_times) from Module 1.
        t_grid (ndarray): Array of time points t_k.
        theta_grid (ndarray): Array of angular frequencies.
        c (float): Real shift parameter.
        
    Returns:
        psi_hat (ndarray): Complex vector of length N_theta containing estimated psi(c + i*theta).
    """
    N_theta = len(theta_grid)
    psi_hat = np.zeros(N_theta, dtype=complex)
    log_t = np.log(t_grid)
    
    for j in range(N_theta):
        M_j = M_hat[j, :]
        
        # 1. Real part: Regression of log|M| vs log(t)
        log_abs_M = np.log(np.abs(M_j))
        slope_real, _ = np.polyfit(log_t, log_abs_M, 1)
        
        # 2. Imaginary part: Regression of unwrapped Arg(M) vs log(t)
        unwrapped_phase = np.unwrap(np.angle(M_j))
        slope_imag, _ = np.polyfit(log_t, unwrapped_phase, 1)
        
        psi_hat[j] = slope_real + 1j * slope_imag
        
    return psi_hat

# =====================================================================
# MODULE 3: Fourier Inversion & Exponential Untilted CDF Construction
# =====================================================================
def compute_increment_cdf_fft(psi_hat, theta_grid, s_grid, c=1.0):
    """
    Inverts the characteristic exponent using scipy.fft.ifft to obtain 
    the increment CDF F_dL(x) and its corresponding x_grid across an arbitrary s_grid.
    
    Parameters:
        psi_hat (ndarray): Estimated psi(c + i*theta) of length N_theta.
        theta_grid (ndarray): Symmetric frequency grid [-Theta_max, Theta_max].
        s_grid (ndarray): Arbitrary time grid s_grid (e.g., log(t_grid)).
        c (float): Real shift parameter.
        
    Returns:
        cdfs (ndarray): Array of CDFs of shape (len(s_grid) - 1, N) evaluated on x_grid.
        x_grid (ndarray): Automatically generated spatial grid matching FFT resolution.
        delta_s (ndarray): The non-uniform step sizes delta_s_i = s_{i+1} - s_i of shape (len(s_grid) - 1,).
    """
    s_grid = np.asarray(s_grid)
        
    # Compute non-uniform step sizes delta_s_i = s_{i+1} - s_i
    delta_s = np.diff(s_grid)

    N = len(theta_grid)
    d_theta = theta_grid[1] - theta_grid[0]
    
    # 1. Estimate psi(c) via interpolation at theta=0 to normalize the tilt
    psi_c = np.real(np.interp(0.0, theta_grid, np.real(psi_hat)))
    
    # 2. Compute spatial grid x_grid dual to theta_grid
    # dx = 2*pi / (N * d_theta)
    dx = (2 * np.pi) / (N * d_theta)
    x_max = (N // 2) * dx
    x_grid = np.linspace(-x_max, x_max, N)
    
    # Initialize array to store CDFs for each grid step
    cdfs = np.zeros((len(delta_s), N))

    # 3. Compute CDF for each arbitrary step delta_s_i
    for i, ds in enumerate(delta_s):
        # Tilted Characteristic Function for increment ds
        phi_tilted = np.exp(ds * (psi_hat - psi_c))
        
        # Shift frequency domain zero from middle to index 0 for standard IFFT
        phi_shifted = fft.ifftshift(phi_tilted)
        
        # Run IFFT and scale by (N * d_theta / 2pi) to get probability density
        p_tilde_shifted = fft.ifft(phi_shifted) * (N * d_theta / (2 * np.pi))
        
        # Shift spatial output back so x=0 is in the middle
        p_tilde = np.real(fft.fftshift(p_tilde_shifted))
        
        # Clean up numerical artifacts & Untilt
        p_tilde = np.maximum(p_tilde, 0.0)  # Remove minor negative values from FFT ringing
        p_true = p_tilde * np.exp(-c * x_grid)
        
        # Normalize PDF and integrate to compute CDF
        pdf_norm = np.trapz(p_true, x_grid)
        if pdf_norm > 0:
            pdf = p_true / pdf_norm
        else:
            raise ValueError(f"PDF integration yielded 0 at step {i} (delta_s={ds}). Ensure theta_grid covers enough decay.")
            
        cdf = np.cumsum(pdf) * dx
        cdfs[i, :] = np.clip(cdf, 0.0, 1.0)  # Ensure strict bounds [0, 1]
    
    return cdfs, x_grid

import numpy as np
from scipy import interpolate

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

    return s_grid, L

# =====================================================================
# MODULE 5: Compute the generalized Inverse Lamperti Transform for stochastic self similar process X(t)
# with Levi process L(s). Assume Λ=[1,∞) and T=[1,∞) and use Grahovac's Lemma 2.1, Lemma 4.1, and Theorem 4.2.
# =====================================================================

def compute_L_multifractal_dilation(X, t_grid, L, s_grid):
    """
    Computes the stationary process Y(s)
    for the dilation case: Lambda = [1, inf) and T = [1, inf).

    Parameters:
    -----------
    X : numpy.ndarray, shape (N, len(t_grid))
        Family of processes X_i(t), i=1,...N defined on t_grid (t >= 1).
    t_grid : numpy.ndarray, shape (len(t_grid),)
        Time grid for t >= 1.
    L : numpy.ndarray, shape (N_L, len(s_grid))
        Family of Levy processes L(s) starting at L(0) = 0 on s_grid (s >= 0).
    s_grid : numpy.ndarray, shape (len(s_grid),)
        Logarithmic time grid s = log(t) >= 0.

    Returns:
    --------
    Y_process : numpy.ndarray, shape (N, len(s_grid))
        Stationary processes Y(s) computed at time grid s = log(t_grid).
    """
    t_grid = np.asarray(t_grid)
    s_grid = np.asarray(s_grid)
    
    # Validation for the domain T = [1, inf)
    if np.any(t_grid < 1.0) or np.any(s_grid < 0.0):
        raise ValueError("Grid points for t must be >= 1.0 and s = log(t) >= 0.0 for Lambda = [1, inf).")

    # 1. Compute Stationary Process Y(s) following converted Theorem 4.2
    # Y(s) = e^{L(s)} * X(e^s)
    # Evaluated at s_grid = log(t_grid)
    
    # Ensure dimensions match
    N_X, T_len = X.shape
    N_L, S_len = L.shape
    
    N = min(N_X, N_L)
    
    # Vectorized computation of Y(s) across realizations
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
    # Step 0: Synthetic Data Generation (Geometric Brownian Motion)
    # For X(t) = exp((mu - 0.5*sigma^2)*t + sigma*W(t)), 
    # scaling exponent for c=1 is analytically known:
    # psi(1 + i*theta) = (1 + i*theta)*mu + 0.5*(1 + i*theta)^2 * sigma^2
    # -----------------------------------------------------------------
    mu_true = 0.05
    sigma_true = 0.2
    
    N_paths = 1000
    t_grid = np.linspace(1.0, 20.0, num=77)
    K_times = len(t_grid)
    
    # Generate X_i(t_k)
    X_synthetic = np.zeros((N_paths, K_times))
    for k, t in enumerate(t_grid):
        W_t = np.random.normal(0, np.sqrt(t), size=N_paths)
        X_synthetic[:, k] = np.exp((mu_true - 0.5 * sigma_true**2) * t + sigma_true * W_t)

    # Grids setup
    c_shift = 1.0

    # -----------------------------------------------------------------
    # Execution through Pipeline Modules
    # -----------------------------------------------------------------
    print("Module 0: Estimating optimal theta_grid bounds...")
    theta_grid, s_grid = estimate_theta_grid(X_synthetic, t_grid, c=c_shift)

    print("Module 1: Computing Complex Empirical Mellin Transform...")
    M_hat = compute_cemt(X_synthetic, t_grid, theta_grid, c=c_shift)
    
    print("Module 2: Extracting scaling exponent psi(c + i*theta)...")
    psi_hat = extract_psi(M_hat, t_grid, theta_grid, c=c_shift)
    
    print("Module 3: Inverting Fourier transform to compute CDF...")
    cdf, x_grid = compute_increment_cdf_fft(psi_hat, theta_grid, s_grid, c=c_shift)
    
    print("Module 4: Sampling Levy Process trajectories...")
    s_grid, L_paths = sample_levy_process(cdf, x_grid, s_grid, N_paths)

    print("Module 5: Computing Stationary Process Y(s)...")
    Y = compute_L_multifractal_dilation(X_synthetic, t_grid, L_paths, s_grid)
    
    print("--- PIPELINE EXECUTION COMPLETE ---")

    # -----------------------------------------------------------------
    # Diagnostics & Plotting
    # -----------------------------------------------------------------

    print("--- GENERATING DIAGNOSTIC PLOTS ---")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. Trajectories of Synthetic Input Process X(t)
    axes[0, 0].plot(t_grid, X_synthetic[:20, :].T, alpha=0.5, linewidth=1)
    axes[0, 0].set_title("Input Process Trajectories $X(t)$ (First 20 Paths)")
    axes[0, 0].set_xlabel("Time $t$")
    axes[0, 0].set_ylabel("$X(t)$")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # 2. Estimated Exponent psi_hat vs Theoretical Benchmark
    # Analytical psi for Geometric Brownian Motion
    q_vals = c_shift + 1j * theta_grid
    psi_true = q_vals * mu_true + 0.5 * (q_vals**2) * (sigma_true**2)

    axes[0, 1].plot(theta_grid, np.real(psi_hat), 'b-', label="Estimated Re$(\\hat{\\psi})$")
    axes[0, 1].plot(theta_grid, np.real(psi_true), 'r--', label="Theoretical Re$(\\psi)$")
    axes[0, 1].plot(theta_grid, np.imag(psi_hat), 'g-', label="Estimated Im$(\\hat{\\psi})$")
    axes[0, 1].plot(theta_grid, np.imag(psi_true), 'm--', label="Theoretical Im$(\\psi)$")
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