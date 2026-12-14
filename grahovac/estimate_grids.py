import numpy as np
from classic_processes import (gen_brownian, gen_cauchy)

def _default_s_grid(X_sub, noise_floor, theta_max, c=1.0, snr_mult=2.0, n_probe=256, n_steps=50):
    """
    Chooses a default s_grid starting at 0.0 using the same inputs as _estimate_theta_max,
    guided by the estimated reliable frequency range theta_max and decay rate across X_sub.
    """

    abs_X = np.abs(X_sub)
    nz = abs_X > 0.0
    if not np.any(nz):
        return np.linspace(0.0, 0.1 * n_steps, n_steps + 1)

    safe_log = np.log(np.where(nz, abs_X, 1.0))
    theta_ref = max(0.5 * theta_max, 1e-3)
    q_ref = (c - 1.0) + 1j * theta_ref
    terms_ref = np.where(nz, np.exp(q_ref * safe_log), 0.0 + 0.0j)
    mag_ref = max(float(np.median(np.abs(np.mean(terms_ref, axis=0)))), 1e-12)

    # Characteristic function magnitude scales like exp(-s * decay_rate)
    decay_rate = max(-np.log(min(mag_ref, 1.0)), 1e-3)
    ds = float(np.clip(0.25 / (decay_rate * (1.0 + 0.1 * theta_ref)), 0.01, 1.0))

    return np.linspace(0.0, ds * n_steps, n_steps + 1)

def _estimate_theta_max(X_sub, noise_floor, theta_hi, c=1.0, snr_mult=2.0, n_probe=256):
    """
    Estimates the highest reliable angular frequency |theta| where the empirical
    Mellin transform magnitude stays above snr_mult * noise_floor across X_sub.

    Parameters
    ----------
    X_sub : ndarray of shape (N_samples, K_sub)
        Sample trajectories restricted to times_used.
    noise_floor : float
        Empirical noise floor scale (~ 1 / sqrt(N_samples)).
    theta_hi : float
        Upper frequency bound to probe (e.g., un-capped Nyquist pi / dx_init).
    c : float, default=1.0
        Real shift parameter of the Mellin transform q = c + i*theta.
    snr_mult : float, default=2.0
        Signal-to-noise multiplier above noise_floor required for a reliable cutoff.
    n_probe : int, default=256
        Number of positive probe frequencies in [0, theta_hi].
    """
    if theta_hi <= 0.0:
        return 1.0

    theta_probe = np.linspace(0.0, theta_hi, n_probe)
    abs_X = np.abs(X_sub)
    nz = abs_X > 0.0
    safe_log = np.log(np.where(nz, abs_X, 1.0))

    # q has shape (n_probe, 1, 1); safe_log has shape (1, N_samples, K_sub)
    q = (c - 1.0) + 1j * theta_probe[:, None, None]
    terms = np.where(nz[None, :, :], np.exp(q * safe_log[None, :, :]), 0.0 + 0.0j)

    # Mean over paths -> (n_probe, K_sub), then median across time steps -> (n_probe,)
    mag_med = np.median(np.abs(np.mean(terms, axis=1)), axis=1)

    threshold = snr_mult * noise_floor
    valid = np.where(mag_med > threshold)[0]

    if len(valid) == 0:
        return min(theta_hi, 5.0)

    # Stop at the first index where magnitude drops below threshold after being valid
    first_valid = valid[0]
    below_after = np.where(mag_med[first_valid:] <= threshold)[0]
    if len(below_after) > 0:
        cutoff_idx = max(first_valid, first_valid + below_after[0] - 1)
    else:
        cutoff_idx = valid[-1]

    theta_est = float(theta_probe[cutoff_idx])
    theta_max = theta_est if theta_est > 0.0 else min(theta_hi, float(theta_probe[1]))
    return theta_max


def estimate_fft_grids_timerange(X_paths, t_grid, times_used, N_fft=2048, is_heavy_tailed=False, 
                       k_std=7.0, q_bounds=(0.0001, 0.9999), iqr_factor=3.0, 
                       theta_max=None, c=1.0, snr_mult=2.0, n_probe=256):
    """
    Estimates optimal spatial (x_grid) and frequency (theta_grid) domains 
    for Inverse Fourier Transforms for a time range times_used.
    
    Parameters
    ----------
    X_paths : numpy.ndarray
        2D array of sample trajectories with shape (N_samples, len(t_grid)).
    t_grid : array-like
        1D array of time points.
    times_used : array-like
        1D array of time indices to consider for the estimation (e.g., [3,4,5])
    N_fft : int, optional
        Number of FFT grid points (power of 2 recommended). Default is 2048.
    is_heavy_tailed : bool, optional
        If True, uses median/IQR quantile estimation to avoid moments blowing up
        (ideal for Cauchy, alpha-stable, or heavy-tailed jumps). Default is False.
    k_std : float, optional
        Multiplier for standard deviation in light-tailed mode. Default is 7.0.
    q_bounds : tuple of float, optional
        Lower and upper quantile probabilities for extreme domain bounds. Default is (0.0001, 0.9999).
    iqr_factor : float, optional
        Multiplier for IQR expansion around quantiles in heavy-tailed mode. Default is 3.0.
    theta_max : float or None, optional
        Upper frequency cutoff |theta| <= theta_max. If None, estimated from SNR.
    c : float, optional
        Real shift parameter for Mellin transform. Default is 1.0.
    snr_mult : float, optional
        SNR multiplier above noise_floor when estimating theta_max. Default is 2.0.
    n_probe : int, optional
        Number of probe frequencies when estimating theta_max. Default is 256.
        
    Returns
    -------
    dict
        Dictionary containing x_grid, theta_grid, s_grid, dx, dtheta, theta_max, noise_floor.
    """
    X_paths = np.asarray(X_paths, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    N_samples = X_paths.shape[0]
    N_fft = max(8, 1 << (int(N_fft) - 1).bit_length())

    L_xt = np.zeros(len(times_used))
    xt_min = np.zeros(len(times_used))
    for sub_idx, t_idx in enumerate(times_used):
        X_t = X_paths[:, t_idx]    
        if is_heavy_tailed:
            q_low, q_high = np.quantile(X_t, q_bounds)
            q25, q75 = np.percentile(X_t, [25, 75])
            iqr = q75 - q25
            
            if iqr == 0:
                iqr = np.std(X_t) if np.std(X_t) > 0 else 1.0
                
            x_min_t = q_low - iqr_factor * iqr
            x_max_t = q_high + iqr_factor * iqr
        else:
            mu = np.mean(X_t)
            sigma = np.std(X_t)
            if sigma == 0:
                sigma = 1.0
                
            q_low, q_high = np.quantile(X_t, [0.001, 0.999])
            x_min_t = min(mu - k_std * sigma, q_low)
            x_max_t = max(mu + k_std * sigma, q_high)
        
        L_xt[sub_idx] = x_max_t - x_min_t
        xt_min[sub_idx] = x_min_t

    L_x = float(np.mean(L_xt))
    x_min = float(np.mean(xt_min))
    if L_x <= 0.0:
        L_x = 1.0

    noise_floor = 1.5 / np.sqrt(N_samples)
    dx = L_x / N_fft
    dtheta = (2.0 * np.pi) / L_x
    theta_nyquist = np.pi / dx

    if theta_max is None:
        theta_max = _estimate_theta_max(
            X_paths[:, times_used],
            noise_floor=noise_floor,
            theta_hi=theta_nyquist,
            c=c,
            snr_mult=snr_mult,
            n_probe=n_probe,
        )
    else:
        theta_max = min(float(theta_max), float(theta_nyquist))

    # Keep full N_fft resolution; do not shrink N_fft when capping theta_max
    x_grid = x_min + np.arange(N_fft) * dx
    theta_grid = np.fft.fftshift(np.fft.fftfreq(N_fft, d=dx) * 2.0 * np.pi)
    s_grid = np.log(t_grid)

    return {
        'x_grid': x_grid,
        'theta_grid': theta_grid,
        's_grid': s_grid,
        'dx': dx,
        'dtheta': dtheta,
        'theta_max': theta_max,
        'noise_floor': noise_floor
    }

def estimate_fft_grids(X_t, N_fft=2048, is_heavy_tailed=False, 
                       k_std=7.0, q_bounds=(0.0001, 0.9999), iqr_factor=3.0, theta_max=None):
    """
    Estimates optimal spatial (x_grid) and frequency (theta_grid) domains 
    for Inverse Fourier Transforms at a single time step t.
    
    Parameters
    ----------
    X_t : array-like
        1D array of sample points X_i(t) at a fixed time t.
    N_fft : int, optional
        Number of FFT grid points (power of 2 recommended). Default is 2048.
    is_heavy_tailed : bool, optional
        If True, uses median/IQR quantile estimation to avoid moments blowing up
        (ideal for Cauchy, alpha-stable, or heavy-tailed jumps). Default is False.
    k_std : float, optional
        Multiplier for standard deviation in light-tailed mode. Default is 7.0.
    q_bounds : tuple of float, optional
        Lower and upper quantile probabilities for extreme domain bounds. Default is (0.0001, 0.9999).
    iqr_factor : float, optional
        Multiplier for IQR expansion around quantiles in heavy-tailed mode. Default is 3.0.
        
    Returns
    -------
    dict
        Dictionary containing x_grid, theta_grid, dx, dtheta, noise_floor, x_min, x_max.
    """
    X_t = np.asarray(X_t, dtype=float)
    N_samples = len(X_t)
    
    if is_heavy_tailed:
        # Robust quantile and Interquartile Range (IQR) bounds
        q_low, q_high = np.quantile(X_t, q_bounds)
        q25, q75 = np.percentile(X_t, [25, 75])
        iqr = q75 - q25
        
        # Fallback if IQR collapses
        if iqr == 0:
            iqr = np.std(X_t) if np.std(X_t) > 0 else 1.0
            
        x_min = q_low - iqr_factor * iqr
        x_max = q_high + iqr_factor * iqr
        #print(f"DEBUG - Heavy-tailed mode: q_low={q_low:.4f}, q_high={q_high:.4f}, IQR={iqr:.4f}, x_min={x_min:.4f}, x_max={x_max:.4f}")
    else:
        # Standard moment-based + standard quantile bounds
        mu = np.mean(X_t)
        sigma = np.std(X_t)
        if sigma == 0:
            sigma = 1.0
            
        q_low, q_high = np.quantile(X_t, [0.001, 0.999])
        x_min = min(mu - k_std * sigma, q_low)
        x_max = max(mu + k_std * sigma, q_high)
        
    L_x = x_max - x_min
    dx = L_x / N_fft
    x_grid = np.linspace(x_min, x_max - dx, N_fft)
    
    # FFT Reciprocity Duality: dx * dtheta = 2*pi / N_fft
    dtheta = 2.0 * np.pi / L_x
    theta_grid = np.fft.fftshift(np.fft.fftfreq(N_fft, d=dx) * 2.0 * np.pi)
    
    # Empirical noise floor floor ~ 1 / sqrt(N_samples)
    noise_floor = 1.5 / np.sqrt(N_samples)
    
    return {
        'x_grid': x_grid,
        'theta_grid': theta_grid,
        'dx': dx,
        'dtheta': dtheta,
        'noise_floor': noise_floor,
        'x_min': x_min,
        'x_max': x_max
    }

def estimate_fft_grids_all_times(X_paths, t_grid, N_fft=2048, is_heavy_tailed=False):
    """
    Loops estimate_fft_grids across all time steps in t_grid and aggregates outputs 
    into a structure with a 2D time x space/frequency dimension.
    
    Parameters
    ----------
    X_paths : numpy.ndarray
        2D array of sample trajectories with shape (N_samples, len(t_grid)).
    t_grid : array-like
        1D array of time steps.
    N_fft : int, optional
        Number of grid points per time step. Default is 2048.
    is_heavy_tailed : bool, optional
        Flag to indicate heavy-tailed distribution behavior. Default is False.
        
    Returns
    -------
    dict
        Dictionary containing aggregated 2D grids and 1D parameter vectors:
        - 't_grid': (num_t,)
        - 'x_grid': (num_t, N_fft)
        - 'theta_grid': (num_t, N_fft)
        - 'dx': (num_t,)
        - 'dtheta': (num_t,)
        - 'noise_floor': (num_t,)
        - 'x_min': (num_t,)
        - 'x_max': (num_t,)
    """
    X_paths = np.asarray(X_paths, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    num_t = len(t_grid)
    
    # Auto-transpose if shape was provided as (len(t_grid), N_samples)
    if X_paths.shape[1] != num_t and X_paths.shape[0] == num_t:
        X_paths = X_paths.T
        
    # Pre-allocate output grids
    x_grid_2d = np.zeros((num_t, N_fft))
    theta_grid_2d = np.zeros((num_t, N_fft))
    dx_arr = np.zeros(num_t)
    dtheta_arr = np.zeros(num_t)
    noise_floor_arr = np.zeros(num_t)
    x_min_arr = np.zeros(num_t)
    x_max_arr = np.zeros(num_t)
    
    for j in range(num_t):
        #print(f"DEBUG - Estimating FFT grids for time step {j+1}/{num_t} (t={t_grid[j]:.4f})...")
        X_t = X_paths[:, j]
        if j == 0:
            X_t = X_paths[:, 1] # Skip t=0 to avoid degenerate distribution at t=0
        grid_info = estimate_fft_grids(
            X_t, 
            N_fft=N_fft, 
            is_heavy_tailed=is_heavy_tailed
            )
        
        x_grid_2d[j, :] = grid_info['x_grid']
        theta_grid_2d[j, :] = grid_info['theta_grid']
        dx_arr[j] = grid_info['dx']
        dtheta_arr[j] = grid_info['dtheta']
        noise_floor_arr[j] = grid_info['noise_floor']
        x_min_arr[j] = grid_info['x_min']
        x_max_arr[j] = grid_info['x_max']
        #print(f"DEBUG - Time step {j+1}/{num_t}: dtheta={grid_info['dtheta']:.6f}")

    return {
        't_grid': t_grid,               # Shape: (num_t)
        'x_grid': x_grid_2d,            # Shape: (num_t, N_fft)
        'theta_grid': theta_grid_2d,    # Shape: (num_t, N_fft)
        'dx': dx_arr,                   # Shape: (num_t,)
        'dtheta': dtheta_arr,           # Shape: (num_t,)
        'noise_floor': noise_floor_arr, # Shape: (num_t,)
        'x_min': x_min_arr,             # Shape: (num_t,)
        'x_max': x_max_arr              # Shape: (num_t,)
    }

def print_grid(grid_struct, t_dep =False):
    """
    Prints the grid structure information in a readable format.
    
    Parameters
    ----------
    grid_struct : dict
        Dictionary containing grid information as returned by estimate_fft_grids or estimate_fft_grids_all_times.
    """

    if t_dep:
        print("t_grid shape:", grid_struct['t_grid'].shape)
        print("x_grid shape:", grid_struct['x_grid'].shape)
        print("theta_grid shape:", grid_struct['theta_grid'].shape)
        print("T_max:", grid_struct['t_grid'][-1])
        print("X_min, X_max, dx for t=1.0:", grid_struct['x_min'][0], grid_struct['x_max'][0], grid_struct['dx'][0])
        print("X_min, X_max, dx for t=T_max:", grid_struct['x_min'][-1], grid_struct['x_max'][-1], grid_struct['dx'][-1])
        print("X_min, X_max, dx for t=1.0:", grid_struct['x_grid'][0, 0], grid_struct['x_grid'][0, -1], grid_struct['dx'][0])
        print("X_min, X_max, dx for t=T_max:", grid_struct['x_grid'][-1,0], grid_struct['x_grid'][-1, -1], grid_struct['dx'][-1])
        print("Theta_min, theta_max, dtheta for t=1.0:", grid_struct['theta_grid'][0, 0], grid_struct['theta_grid'][0, -1], grid_struct['dtheta'][0])
        print("Theta_min, theta_max, dtheta for t=T_max:", grid_struct['theta_grid'][-1, 0], grid_struct['theta_grid'][-1, -1], grid_struct['dtheta'][-1])
    else:
        print("x_grid shape:", grid_struct['x_grid'].shape)
        print("theta_grid shape:", grid_struct['theta_grid'].shape)
        print("X_min, X_max, dx:", grid_struct['x_grid'][0], grid_struct['x_grid'][-1], grid_struct['dx'])
        print("Theta_min, theta_max, dtheta:", grid_struct['theta_grid'][0], grid_struct['theta_grid'][-1], grid_struct['dtheta'])



if __name__ == "__main__":
    # 0. time grid and samples settings
    N_samples = 10000
    t_grid = np.linspace(1.1, 10.0, 100)
    t_dep = True
    use_last = 10
    num_t = len(t_grid)
    tuse= [i for i in range(num_t-use_last, num_t)]
    print(f"t_grid of length {num_t}, using from {tuse[0]} to {tuse[-1]} (last {use_last} time steps)")

    # A0. Generate sample trajectories for a Cauchy process (Heavy-Tailed)
    S0 = 0.0
    gamma = 1.0

    # A1. Generate paths using gen_cauchy
    X_paths = gen_cauchy(t_grid, S0, gamma, N=N_samples)

    # A2. Extract FFT grid path structure with is_heavy_tailed=True
    if t_dep:
        grid_struct = estimate_fft_grids_all_times(X_paths, t_grid, N_fft=2048, is_heavy_tailed=True)
    else:
        grid_struct = estimate_fft_grids_timerange(X_paths, t_grid, tuse, N_fft=2048, is_heavy_tailed=True)

    # A3. Output shape checks
    print("Grids for Cauchy process (Heavy-Tailed):")
    print_grid(grid_struct, t_dep=t_dep)

    # B0. Generate sample trajectories for a Brownian process (Light-Tailed)
    S0 = 0.0
    mu = 0.0
    sigma = 1.0

    # B1. Generate paths using gen_brownian
    X_paths = gen_brownian(t_grid, S0, mu, sigma, N=N_samples)

    # B2. Extract FFT grid path structure with is_heavy_tailed=True
    if t_dep:
        grid_struct = estimate_fft_grids_all_times(X_paths, t_grid, N_fft=2048, is_heavy_tailed=False)
    else:
        grid_struct = estimate_fft_grids_timerange(X_paths, t_grid, tuse, N_fft=2048, is_heavy_tailed=False)

    # B3. Output shape checks
    print("Grids for Brownian process (Light-Tailed):")
    print_grid(grid_struct, t_dep=t_dep)
