import numpy as np
from scipy.optimize import minimize

def estimate_epstein_zin_gmm_cr(
    C_t, 
    r_w, 
    r_assets=None, 
    instruments=None, 
    fix_gamma=None, 
    fix_psi=None, 
    initial_guess=None,
    freq="quarterly"
):
    """
    Estimates Epstein-Zin-Weil preference parameters (beta, gamma, psi) via 2-Stage GMM.

    Parameters:
    -----------
    C_t : array-like
        Time series of real consumption levels C_t (length T+1).
    r_w : array-like
        Gross real return of the wealth/market portfolio R_{w, t+1} (length T).
    r_assets : 2D array-like, optional
        Matrix of size (T, N) containing gross real returns of N test assets.
        If None, defaults to using [r_w] as the sole asset.
    instruments : 2D array-like, optional
        Matrix of size (T, K) containing K instruments Z_t known at time t.
        If None, defaults to a constant term (1s) plus 1-lagged consumption growth and lagged r_w.
    fix_gamma : float, optional
        If provided, fixes gamma to this value during estimation.
    fix_psi : float, optional
        If provided, fixes psi to this value during estimation.
    initial_guess : dict, optional
        Dictionary with keys 'beta', 'gamma', 'psi' providing initial optimization values.
        Defaults: beta=0.99, gamma=5.0, psi=1.5.
    freq : str, optional
        Data frequency: 'annual', 'quarterly', or 'monthly' (for annualized beta formatting).

    Returns:
    --------
    dict:
        Estimated parameters, standard errors, GMM criterion value, and convergence diagnostics.
    """
    C_t = np.asarray(C_t, dtype=np.float64)
    r_w = np.asarray(r_w, dtype=np.float64)
    T = len(r_w)
    
    # 1. Consumption growth: g_c_{t+1} = C_{t+1} / C_t
    g_c = C_t[1:] / C_t[:-1]
    if len(g_c) != T:
        raise ValueError(f"Consumption growth length ({len(g_c)}) must match return length ({T}).")

    # 2. Setup Test Assets Matrix (T, N)
    if r_assets is None:
        R_mat = r_w[:, np.newaxis]
    else:
        R_mat = np.asarray(r_assets, dtype=np.float64)
        if R_mat.shape[0] != T:
            raise ValueError("r_assets row dimension must match length of r_w.")
    N = R_mat.shape[1]

    # 3. Setup Instruments Matrix Z (T, K)
    if instruments is None:
        # Default instruments: Constant, lagged consumption growth, lagged market return
        z_const = np.ones((T - 1, 1))
        z_gc = g_c[:-1, np.newaxis]
        z_rw = r_w[:-1, np.newaxis]
        Z = np.hstack([z_const, z_gc, z_rw])
        
        # Align time dimensions (drop period 0 due to lagging)
        g_c = g_c[1:]
        r_w = r_w[1:]
        R_mat = R_mat[1:]
        T = T - 1
    else:
        Z = np.asarray(instruments, dtype=np.float64)

    K = Z.shape[1]

    # Default initial parameter guesses
    default_guess = {'beta': 0.99, 'gamma': 5.0, 'psi': 1.5}
    if initial_guess is not None:
        default_guess.update(initial_guess)

    # Determine free parameters vector
    free_param_names = ['beta']
    if fix_gamma is None:
        free_param_names.append('gamma')
    if fix_psi is None:
        free_param_names.append('psi')

    x0 = [default_guess[name] for name in free_param_names]

    # Helper: Map free parameters array back to full (beta, gamma, psi)
    def unpack_params(p_vec):
        idx = 0
        beta_val = p_vec[idx]; idx += 1
        gamma_val = fix_gamma if fix_gamma is not None else p_vec[idx]
        if fix_gamma is None: idx += 1
        psi_val = fix_psi if fix_psi is not None else p_vec[idx]
        return beta_val, gamma_val, psi_val

    # 4. Moment Function Compute: Returns (T, N * K) matrix of orthogonality conditions
    def compute_moments(p_vec):
        beta_val, gamma_val, psi_val = unpack_params(p_vec)
        
        # Prevent non-sensical parameter evaluations
        if beta_val <= 0 or gamma_val <= 0 or psi_val <= 0 or abs(psi_val - 1.0) < 1e-4:
            return np.full((T, N * K), 1e6)

        theta = (1.0 - gamma_val) / (1.0 - (1.0 / psi_val))
        
        # SDF: M_{t+1} = beta^theta * g_c^(-theta/psi) * R_w^(theta - 1)
        sdf = (beta_val ** theta) * (g_c ** (-theta / psi_val)) * (r_w ** (theta - 1.0))
        
        # Euler Errors per asset: e_{i, t+1} = M_{t+1} * R_{i, t+1} - 1  (T, N)
        errors = (sdf[:, np.newaxis] * R_mat) - 1.0

        # Kronecker Product for Moment Matrix: u_t = errors_t ⊗ Z_t  (T, N * K)
        moments = np.zeros((T, N * K))
        for i in range(N):
            moments[:, i * K : (i + 1) * K] = errors[:, i:i+1] * Z
            
        return moments

    # Objective Function: g_T' * W * g_T
    def gmm_objective(p_vec, W):
        u = compute_moments(p_vec)
        g_bar = np.mean(u, axis=0)
        return float(g_bar @ W @ g_bar)

    # 5. Stage 1 Optimization (Identity Weighting Matrix)
    num_moments = N * K
    W_stage1 = np.eye(num_moments)
    
    # Parameter Bounds to preserve stability
    bounds = []
    for name in free_param_names:
        if name == 'beta':
            bounds.append((0.80, 1.05))
        elif name == 'gamma':
            bounds.append((0.1, 100.0))
        elif name == 'psi':
            bounds.append((0.05, 10.0))

    res_stage1 = minimize(
        gmm_objective, x0, args=(W_stage1,), method='L-BFGS-B', bounds=bounds
    )

    # 6. Stage 2 Optimization (Optimal Weighting Matrix via Newey-West)
    u_hat = compute_moments(res_stage1.x)
    
    # Estimate Spectral Density Matrix (S) with 2 Newey-West lags
    S = (u_hat.T @ u_hat) / T
    for lag in range(1, 3):
        w_lag = 1.0 - (lag / 3.0)
        gamma_lag = (u_hat[lag:].T @ u_hat[:-lag]) / T
        S += w_lag * (gamma_lag + gamma_lag.T)

    W_stage2 = np.linalg.pinv(S)  # Pseudo-inverse for numerical stability

    res_stage2 = minimize(
        gmm_objective, res_stage1.x, args=(W_stage2,), method='L-BFGS-B', bounds=bounds
    )

    # 7. Compute Standard Errors
    beta_est, gamma_est, psi_est = unpack_params(res_stage2.x)
    
    # Numerical Jacobian (D = d g_bar / d theta)
    eps = 1e-5
    p_opt = res_stage2.x
    num_free = len(p_opt)
    D = np.zeros((num_moments, num_free))
    
    for j in range(num_free):
        p_plus = p_opt.copy(); p_plus[j] += eps
        p_minus = p_opt.copy(); p_minus[j] -= eps
        g_plus = np.mean(compute_moments(p_plus), axis=0)
        g_minus = np.mean(compute_moments(p_minus), axis=0)
        D[:, j] = (g_plus - g_minus) / (2 * eps)

    # Asymptotic Variance Matrix: Var(theta) = (1/T) * (D' W D)^(-1) D' W S W D (D' W D)^(-1)
    try:
        inv_DWD = np.linalg.inv(D.T @ W_stage2 @ D)
        var_cov = (inv_DWD @ (D.T @ W_stage2 @ S @ W_stage2 @ D) @ inv_DWD) / T
        std_errs = np.sqrt(np.maximum(0, np.diag(var_cov)))
    except np.linalg.LinAlgError:
        std_errs = np.full(num_free, np.nan)

    # Format Results Output
    param_results = {}
    for i, name in enumerate(free_param_names):
        param_results[name] = {
            'estimate': float(p_opt[i]),
            'std_error': float(std_errs[i]) if not np.isnan(std_errs[i]) else None
        }

    if fix_gamma is not None:
        param_results['gamma'] = {'estimate': fix_gamma, 'fixed': True}
    if fix_psi is not None:
        param_results['psi'] = {'estimate': fix_psi, 'fixed': True}

    return {
        'parameters': param_results,
        'gmm_criterion': float(res_stage2.fun),
        'converged': bool(res_stage2.success),
        'num_observations': T,
        'num_moments': num_moments
    }

if __name__ == "__main__":
    np.random.seed(101)
    T_len = 200

    # 1. Simulate Synthetic Data (Quarterly)
    # Consumption growth ~ 0.5% mean, 1% std dev
    sim_gc = np.random.normal(loc=1.005, scale=0.010, size=T_len + 1)
    sim_c_t = 100 * np.cumprod(sim_gc)

    # Gross Market Return ~ 1.5% mean, 4.5% std dev
    sim_r_w = np.random.normal(loc=1.015, scale=0.045, size=T_len)

    # 2. Case A: Estimate All 3 Parameters Unconstrained
    print("--- Case A: Unconstrained GMM Estimation ---")
    res_unconstrained = estimate_epstein_zin_gmm_cr(
        C_t=sim_c_t,
        r_w=sim_r_w,
        initial_guess={'beta': 0.98, 'gamma': 5.0, 'psi': 1.2}
    )
    for p, val in res_unconstrained['parameters'].items():
        print(f"  {p}: {val}")

    # 3. Case B: Fix gamma=10.0 to Stabilize Numerical Search
    print("\n--- Case B: Restricted GMM Estimation (Fixed gamma = 10.0) ---")
    res_restricted = estimate_epstein_zin_gmm_cr(
        C_t=sim_c_t,
        r_w=sim_r_w,
        fix_gamma=10.0,
        initial_guess={'beta': 0.98, 'psi': 1.5}
    )
    for p, val in res_restricted['parameters'].items():
        print(f"  {p}: {val}")