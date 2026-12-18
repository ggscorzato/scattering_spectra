# -----------------------------------------------------------------
# Benchmark: psi_true vs. psi_hat
# -----------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from compute_Y_from_X import (compute_L_multifractal_dilation, 
                              sample_levy_process, 
                              estimate_fft_grids_timerange,
                              compute_cemt,
                              extract_psi,
                              estimate_x_grid_from_psi)
from cdf_integrations import (compute_increment_cdf_fft,
                              compute_increment_cdf_fft_gil_pelaez,
                              compute_increment_cdf_fft_phase_gl,
                              compute_increment_cdf_fft_tikhonov)
from classic_processes import grahovac_psi_cauchy, gen_cauchy

if __name__ == "__main__":

    np.random.seed(42)
    print("--- STARTING PIPELINE TEST ON SYNTHETIC DATA ---")
    
    # -----------------------------------------------------------------
    # Step 0: Synthetic Data Generation (refer to classic_processes.py)
    # -----------------------------------------------------------------
    print("Module 0: Synthetic Data Generation")
    t_grid = np.linspace(1.0, 10.0, 100)
    print("t_grid shape:", t_grid.shape)
    N_samples = 10000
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
    heavy_tailed = False
    #X_synthetic = gen_brownian(t_grid, S0, mu, sigma, N=N_samples)
    X_synthetic = gen_cauchy(t_grid, S0, gamma, N=N_samples)
    #X_synthetic = gen_alpha_stable(t_grid, S0, alpha, sigma, N=N_samples)

    # plotting
    logploty = True
    bounded_mean = False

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
    M_hat[freq_mask, :] = compute_cemt(X_synthetic[:, times_used], theta_grid[freq_mask], c=c_shift, max_memory_gb=16)
    
    print("Module 2: Extracting scaling exponent psi(c + i*theta)...")
    psi_hat = np.zeros(len(theta_grid), dtype=complex)
    psi_hat[freq_mask] = extract_psi(M_hat[freq_mask, :], t_grid, c=c_shift, noise_floor=noise_floor, snr_mult=2.0)
    print("psi_hat shape:", psi_hat.shape)

    print("Module 3: Inverting Fourier transform to compute CDF...")
    x_grid = estimate_x_grid_from_psi(psi_hat, theta_grid, s_grid)
    cdf, x_grid = compute_increment_cdf_fft(psi_hat, theta_grid, s_grid, x_grid=None, c=0.0, theta_max=None, taper_fraction=0.25, 
                                            two_pass=True, mass_quantiles=(0.005, 0.995), pad_frac=0.15)
    
    print("Module 4: Sampling Levy Process trajectories...")
    L_paths = sample_levy_process(cdf, x_grid, s_grid, N_paths = 1000)

    print("Module 5: Computing Stationary Process Y(s)...")
    Y, logabsY, signY= compute_L_multifractal_dilation(X_synthetic[:,times_used], t_grid, 
                                                       L_paths, s_grid, 
                                                       max_exp_arg=700.0)
    
    print("--- PIPELINE EXECUTION COMPLETE ---")

    # New test: Compare psi_hat with analytical psi_true
    print("Running benchmark with analytical psi_true...")
    cdf_true, x_grid_true = compute_increment_cdf_fft(psi_true, theta_grid, s_grid, x_grid=None, c=0.0, theta_max=None, taper_fraction=0.25,
                                                      two_pass=True, mass_quantiles=(0.005, 0.995), pad_frac=0.15)
    
    L_paths_true = sample_levy_process(cdf_true, x_grid_true, s_grid, N_paths=1000)
    _, logabsY_true, _ = compute_L_multifractal_dilation(X_synthetic[:, times_used], t_grid, 
                                                         L_paths_true, s_grid, 
                                                         max_exp_arg=700.0)

    # Compare quantiles across s_grid
    finite_hat = np.where(np.isfinite(logabsY), logabsY, np.nan)
    finite_true = np.where(np.isfinite(logabsY_true), logabsY_true, np.nan)

    q25_hat, q50_hat, q75_hat = np.nanpercentile(finite_hat, [25, 50, 75], axis=0)
    q25_true, q50_true, q75_true = np.nanpercentile(finite_true, [25, 50, 75], axis=0)

    fig_cmp, ax_cmp = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Compare sampled Levy paths L(s)
    ax_cmp[0].plot(s_grid, np.mean(L_paths, axis=0), 'b-', label="Mean $L(s)$ ($\\hat{\\psi}$)")
    ax_cmp[0].plot(s_grid, np.mean(L_paths_true, axis=0), 'r--', label="Mean $L(s)$ ($\\psi_{\\text{true}}$)")
    ax_cmp[0].set_title("Lévy Path Mean: $\\hat{\\psi}$ vs. $\\psi_{\\text{true}}$")
    ax_cmp[0].set_xlabel("Log-Time $s$")
    ax_cmp[0].set_ylabel("$L(s)$")
    ax_cmp[0].legend(fontsize="small")
    ax_cmp[0].grid(True, linestyle="--", alpha=0.5)

    # Right: Compare log|Y(s)| median & IQR
    ax_cmp[1].plot(s_grid, q50_hat, 'b-', linewidth=2, label="Median ($\\hat{\\psi}$)")
    ax_cmp[1].fill_between(s_grid, q25_hat, q75_hat, color='b', alpha=0.15, label="IQR ($\\hat{\\psi}$)")
    ax_cmp[1].plot(s_grid, q50_true, 'r--', linewidth=2, label="Median ($\\psi_{\\text{true}}$)")
    ax_cmp[1].fill_between(s_grid, q25_true, q75_true, color='r', alpha=0.15, label="IQR ($\\psi_{\\text{true}}$)")
    ax_cmp[1].set_title("Stationarity: $\\log|Y(s)|$ ($\\hat{\\psi}$ vs. $\\psi_{\\text{true}}$)")
    ax_cmp[1].set_xlabel("Log-Time $s$")
    ax_cmp[1].set_ylabel("$\\log|Y(s)|$")
    ax_cmp[1].legend(fontsize="small")
    ax_cmp[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()