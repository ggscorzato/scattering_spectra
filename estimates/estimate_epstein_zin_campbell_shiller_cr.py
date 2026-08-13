import numpy as np

def estimate_epstein_zin_campbell_shiller_cr(
    C_t,
    r_f,
    r_w,
    instruments=None,
    fix_gamma=None,
    fix_psi=None,
    freq="quarterly"
):
    """
    Estimates Epstein-Zin parameters (beta, gamma, psi) using the Campbell-Shiller
    log-linear approximation (2SLS Instrumental Variables + Risk Premium Covariance).

    Parameters:
    -----------
    C_t : array-like
        Time series of real consumption levels C_t (length T+1).
    r_f : array-like
        Gross real risk-free rate series R_{f, t+1} (length T).
    r_w : array-like
        Gross real market/wealth portfolio return series R_{w, t+1} (length T).
    instruments : 2D array-like, optional
        Matrix of size (T, K) containing K instruments Z_t known at time t.
        If None, defaults to 1-lagged consumption growth and 1-lagged risk-free rate.
    fix_gamma : float, optional
        If provided, overrides the estimated risk aversion with this fixed value.
    fix_psi : float, optional
        If provided, overrides the estimated IES with this fixed value.
    freq : str, optional
        Frequency of input data ('annual', 'quarterly', 'monthly').

    Returns:
    --------
    dict:
        Estimated values for beta, gamma, psi, and step-by-step diagnostic statistics.
    """
    C_t = np.asarray(C_t, dtype=np.float64)
    r_f = np.asarray(r_f, dtype=np.float64)
    r_w = np.asarray(r_w, dtype=np.float64)
    T = len(r_f)

    # Convert to log variables
    log_c = np.log(C_t)
    delta_c = np.diff(log_c)  # Log consumption growth Δc_{t+1}
    log_rf = np.log(r_f)      # Log risk-free rate r_{f, t+1}
    log_rw = np.log(r_w)      # Log market return r_{w, t+1}

    if len(delta_c) != T or len(log_rw) != T:
        raise ValueError("All input return series must have matching lengths equal to len(C_t) - 1.")

    # Frequency scaling factor
    freq_map = {'annual': 1.0, 'quarterly': 4.0, 'monthly': 12.0}
    scale = freq_map.get(freq, 4.0)

    # ------------------------------------------------------------------
    # Step 1: Estimate IES (psi) and Beta (Discount Factor) via 2SLS
    # ------------------------------------------------------------------
    if fix_psi is not None:
        psi_est = float(fix_psi)
        # Recalculate implied beta intercept using sample means
        mean_dc = np.mean(delta_c) * scale
        mean_rf = np.mean(log_rf) * scale
        intercept_est = mean_dc - psi_est * mean_rf
        beta_est = np.exp(-intercept_est / psi_est) if psi_est != 0 else np.nan
        psi_se = None
    else:
        # Setup Default Instruments Z_t (Lagged variables)
        if instruments is None:
            # Align time dimension by dropping t=0
            y_dc = delta_c[1:]
            x_rf = log_rf[1:]
            log_rw_step1 = log_rw[1:]
            
            # Instruments Z: Constant, Δc_t, r_{f, t}
            Z = np.column_stack([
                np.ones(T - 1),
                delta_c[:-1],
                log_rf[:-1]
            ])
            T_eff = T - 1
        else:
            y_dc = delta_c
            x_rf = log_rf
            log_rw_step1 = log_rw
            Z = np.asarray(instruments, dtype=np.float64)
            T_eff = T

        # 2SLS Stage 1: Regress log_rf on Instruments Z -> Get predicted r_f_hat
        X_reg = np.column_stack([np.ones(T_eff), x_rf])
        # P_z = Z (Z'Z)^(-1) Z'
        beta_stage1 = np.linalg.lstsq(Z, x_rf, rcond=None)[0]
        x_rf_hat = Z @ beta_stage1
        X_hat = np.column_stack([np.ones(T_eff), x_rf_hat])

        # 2SLS Stage 2: Regress Δc on X_hat
        coeffs_2sls = np.linalg.lstsq(X_hat, y_dc, rcond=None)[0]
        intercept_period = coeffs_2sls[0]
        psi_est = float(coeffs_2sls[1])

        # Compute Standard Errors for psi
        residuals = y_dc - (X_reg @ coeffs_2sls)
        sigma2_e = np.sum(residuals**2) / (T_eff - 2)
        var_cov_2sls = sigma2_e * np.linalg.inv(X_hat.T @ X_hat)
        psi_se = float(np.sqrt(var_cov_2sls[1, 1]))

        # Calculate Beta (Annualized)
        intercept_annual = intercept_period * scale
        beta_est = float(np.exp(-intercept_annual / psi_est)) if psi_est != 0 else np.nan

    # ------------------------------------------------------------------
    # Step 2: Estimate Risk Aversion (gamma) via Equity Premium Moment
    # ------------------------------------------------------------------
    if fix_gamma is not None:
        gamma_est = float(fix_gamma)
        gamma_se = None
    else:
        # Excess return: r_{w, t+1} - r_{f, t+1}
        excess_return = log_rw - log_rf
        mean_excess_return = np.mean(excess_return)
        var_rw = np.var(log_rw, ddof=1)
        
        # Risk-adjusted Equity Premium: E[r_w - r_f] + 0.5 * Var(r_w)
        adjusted_equity_premium = mean_excess_return + 0.5 * var_rw

        # Covariance between consumption growth and wealth return
        cov_c_w = np.cov(delta_c, log_rw, ddof=1)[0, 1]

        if abs(cov_c_w) < 1e-8:
            gamma_est = np.nan
            gamma_se = None
        else:
            gamma_est = float(adjusted_equity_premium / cov_c_w)
            # Delta method for standard error of gamma
            gamma_se = float(np.abs(gamma_est) * (1.0 / np.sqrt(T)))

    # ------------------------------------------------------------------
    # Output Formatting
    # ------------------------------------------------------------------
    return {
        'parameters': {
            'beta': {
                'estimate': beta_est,
                'interpretation': 'Annualized Subjective Discount Factor'
            },
            'psi': {
                'estimate': psi_est,
                'std_error': psi_se,
                'fixed': fix_psi is not None
            },
            'gamma': {
                'estimate': gamma_est,
                'std_error': gamma_se,
                'fixed': fix_gamma is not None
            }
        },
        'diagnostics': {
            'sample_size': T,
            'annual_mean_consumption_growth': float(np.mean(delta_c) * scale),
            'annual_equity_premium': float(np.mean(log_rw - log_rf) * scale),
            'cov_c_w': float(np.cov(delta_c, log_rw)[0, 1])
        }
    }

if __name__ == "__main__":
    np.random.seed(42)
    T_periods = 200

    # 1. Risk-free rate (length T)
    r_f_sim = 1.005 + np.random.normal(0, 0.001, size=T_periods)
    
    # 2. Market return (length T)
    r_w_sim = 1.020 + np.random.normal(0, 0.045, size=T_periods)
    
    # 3. Consumption growth (length T) -> Match T_periods here!
    c_growth_sim = 1.004 + 0.15 * (r_w_sim - 1.0) + np.random.normal(0, 0.005, size=T_periods)
    
    # 4. Consumption levels C_t starting at C_0 = 100 (length T + 1)
    c_t_sim = np.empty(T_periods + 1)
    c_t_sim[0] = 100.0
    c_t_sim[1:] = 100.0 * np.cumprod(c_growth_sim)

    # 5. Run Estimation
    print("--- Case A: Unconstrained Campbell-Shiller Estimation ---")
    results_unconstrained = estimate_epstein_zin_campbell_shiller_cr(
        C_t=c_t_sim,
        r_f=r_f_sim,
        r_w=r_w_sim,
        freq="quarterly"
    )
    for k, v in results_unconstrained['parameters'].items():
        print(f"  {k}: {v}")

    # 3. Case B: Fix gamma = 10.0 (Common in Macro Calibration)
    print("\n--- Case B: Restricted Estimation (Fixed gamma = 10.0) ---")
    results_restricted = estimate_epstein_zin_campbell_shiller_cr(
        C_t=c_t_sim,
        r_f=r_f_sim,
        r_w=r_w_sim,
        fix_gamma=10.0,
        freq="quarterly"
    )
    for k, v in results_restricted['parameters'].items():
        print(f"  {k}: {v}")