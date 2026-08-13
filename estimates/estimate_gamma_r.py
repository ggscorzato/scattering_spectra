import numpy as np

def estimate_gamma_r(r_w, r_f, freq="quarterly"):
    """
    Estimates Relative Risk Aversion (gamma) using ONLY return series 
    via the log-linear equity premium relation: 
    gamma = (E[r_w - r_f] + 0.5 * Var(r_w)) / Var(r_w)

    Parameters:
    -----------
    r_w : array-like
        Gross market/wealth portfolio returns R_{w, t} (e.g., 1.02 for 2%).
    r_f : array-like
        Gross risk-free rate returns R_{f, t} (e.g., 1.005 for 0.5%).
    freq : str, optional
        Data frequency: 'annual', 'quarterly', or 'monthly'.

    Returns:
    --------
    dict:
        Estimated gamma, annualized excess return, and market return variance.
    """
    r_w = np.asarray(r_w, dtype=np.float64)
    r_f = np.asarray(r_f, dtype=np.float64)
    
    if len(r_w) != len(r_f):
        raise ValueError("r_w and r_f must have the same length.")
    
    # Convert gross returns to log returns (r = ln(R))
    log_rw = np.log(r_w)
    log_rf = np.log(r_f)
    
    freq_map = {'annual': 1.0, 'quarterly': 4.0, 'monthly': 12.0}
    scale = freq_map.get(freq, 4.0)
    
    # Return moments
    excess_return = log_rw - log_rf
    mean_excess = np.mean(excess_return) * scale
    var_rw = np.var(log_rw, ddof=1) * scale
    
    # Implied Risk Aversion gamma
    adjusted_premium = mean_excess + 0.5 * var_rw
    gamma_est = adjusted_premium / var_rw if var_rw > 0 else np.nan
    
    return {
        'gamma_estimate': float(gamma_est),
        'annualized_excess_return': float(mean_excess),
        'annualized_market_variance': float(var_rw)
    }


# ==========================================
# Main Execution Block
# ==========================================
def main():
    print("=== Estimating Risk Aversion (Gamma) From Returns Only ===\n")
    
    np.random.seed(42)
    T_periods = 200  # 50 years of quarterly data
    
    # ---------------------------------------------------------------
    # Test 1: Simulated Baseline Market (Normal Volatility)
    # ---------------------------------------------------------------
    # Benchmark assumptions: ~1.5% annual risk-free rate, 6% equity premium, 16% annualized std dev
    true_gamma_target = 3.0
    annual_std = 0.16
    annual_var = annual_std ** 2  # 0.0256
    
    # E[r_w - r_f] = gamma * Var(r_w) - 0.5 * Var(r_w)
    target_annual_excess = true_gamma_target * annual_var - 0.5 * annual_var  # ~0.064 (6.4%)
    
    # Convert to quarterly equivalents
    q_rf_mean = np.log(1.015) / 4.0
    q_excess_mean = target_annual_excess / 4.0
    q_std = annual_std / np.sqrt(4.0)
    
    # Generate synthetic log returns
    q_rf = np.random.normal(loc=q_rf_mean, scale=0.001, size=T_periods)
    q_rw = q_rf + np.random.normal(loc=q_excess_mean, scale=q_std, size=T_periods)
    
    # Convert log returns back to gross returns
    r_f_sim = np.exp(q_rf)
    r_w_sim = np.exp(q_rw)
    
    results = estimate_gamma_r(r_w_sim, r_f_sim, freq="quarterly")
    
    print("[1] Baseline Synthetic Data Test:")
    print(f"    Annualized Excess Return:  {results['annualized_excess_return']*100:.2f}%")
    print(f"    Annualized Market Variance: {results['annualized_market_variance']:.4f}")
    print(f"    Estimated Gamma:            {results['gamma_estimate']:.2f}")

    # ---------------------------------------------------------------
    # Test 2: Stress Test (High Market Volatility Environment)
    # ---------------------------------------------------------------
    # Increase volatility to 25% annualized std dev
    high_q_std = 0.25 / np.sqrt(4.0)
    q_rw_high_vol = q_rf + np.random.normal(loc=q_excess_mean, scale=high_q_std, size=T_periods)
    r_w_high_vol = np.exp(q_rw_high_vol)
    
    results_high_vol = estimate_gamma_r(r_w_high_vol, r_f_sim, freq="quarterly")
    
    print("\n[2] High-Volatility Regime Test:")
    print(f"    Annualized Excess Return:  {results_high_vol['annualized_excess_return']*100:.2f}%")
    print(f"    Annualized Market Variance: {results_high_vol['annualized_market_variance']:.4f}")
    print(f"    Estimated Gamma:            {results_high_vol['gamma_estimate']:.2f}")
    
    print("\nNote: Higher variance with identical mean excess returns leads to a lower implied gamma,")
    print("      as less risk aversion is required to explain the observed market premium.")


if __name__ == "__main__":
    main()