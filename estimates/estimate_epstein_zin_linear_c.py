import numpy as np
from sympy import beta

def estimate_epstein_zin_linear_c(C_t, psi, gamma, r_f=0.015, freq="annual", max_lags=4):
    """
    Estimates the subjective discount factor (beta) under Epstein-Zin preferences 
    given a consumption series C_t, assumed IES (psi), risk aversion (gamma), 
    and a benchmark risk-free rate (r_f).

    Parameters:
    -----------
    C_t : array-like
        Time series of real consumption levels C_t.
    psi : float
        Intertemporal Elasticity of Substitution (IES), psi > 0.
    gamma : float
        Relative Risk Aversion coefficient, gamma > 0.
    r_f : float
        Assumed baseline real risk-free rate over the period (default is 0.015, i.e., 1.5%).
    freq : str
        Frequency of input data: 'annual', 'quarterly', or 'monthly'.
        Converts moments to an annual scale if needed (default is 'annual').
    max_lags : int
        Number of lags to use for Newey-West long-run variance (default=4).
    Returns:
    --------
    dict:
        A dictionary containing:
        - 'beta': Estimated subjective discount factor (annualized).
        - 'mu_c': Mean log consumption growth rate.
        - 'var_c': Variance of log consumption growth rate.
    """
    C_t = np.asarray(C_t, dtype=np.float64)
    if len(C_t) < 2:
        raise ValueError("Consumption series must contain at least 2 observations.")
    if psi <= 0 or gamma <= 0:
        raise ValueError("psi and gamma must be strictly positive.")

    # 1. Compute log consumption growth: Δc_{t+1} = ln(C_{t+1}) - ln(C_t)
    log_c = np.log(C_t)
    delta_c = np.diff(log_c)
    N = len(delta_c)

    # 2. Estimate AR(1) persistence: Δc_{t+1} = a + ρ * Δc_t + e_{t+1}
    # y = Δc_{t+1} =  [1, Δc_t] * [a, ρ]' + e = X * params + e
    y = delta_c[1:]
    X = np.column_stack([np.ones(N - 1), delta_c[:-1]])
    
    # OLS estimation: (X'X)^(-1) X'y
    params = np.linalg.lstsq(X, y, rcond=None)[0]
    a, rho_c = params[0], params[1]

    # Unconditional mean growth
    mu_c = a / (1.0 - rho_c) if abs(1.0 - rho_c) > 1e-6 else np.mean(delta_c)

    # 3. Compute Newey-West Long-Run Variance (Bartlett Kernel)
    demeaned_c = delta_c - np.mean(delta_c)
    
    # Autocovariance at lag 0 (Short-run variance)
    gamma_0 = np.var(demeaned_c, ddof=1)
    
    # Sum weighted autocovariances for lags 1 to max_lags
    # better estimate of variance by taking into account autocorrelation in the series
    # var_lr = gamma_0 + 2 * sum_{j=1}^{max_lags} (1 - j/(max_lags+1)) * cov_j
    var_lr = gamma_0
    for j in range(1, max_lags + 1):
        weight = 1.0 - (j / (max_lags + 1))  # Bartlett kernel weight
        cov_j = np.cov(demeaned_c[j:], demeaned_c[:-j])[0, 1]  # off-diagonal covariance
        var_lr += 2.0 * weight * cov_j
    
    # 4. Scale moments to annual scale
    freq_map = {'annual': 1.0, 'quarterly': 4.0, 'monthly': 12.0}
    scale_factor = freq_map[freq]

    mu_c_annual = mu_c * scale_factor
    var_sr_annual = gamma_0 * scale_factor
    var_lr_annual = var_lr * scale_factor

    # 5. Calculate Beta using Long-Run Variance
    # ln(beta) = (1/psi) * mu_c - 0.5 * gamma * (1 + 1/psi) * var_lr - r_f
    log_beta = (1.0 / psi) * mu_c_annual - 0.5 * gamma * (1.0 + 1.0 / psi) * var_lr_annual - r_f
    beta = np.exp(log_beta)

    return {
        'beta': float(beta),
        'rho_c': float(rho_c),
        'mu_c_annual': float(mu_c_annual),
        'var_sr_annual': float(var_sr_annual),
        'var_lr_annual': float(var_lr_annual)
    }


# ==========================================
# Example Execution
# ==========================================
if __name__ == "__main__":
    np.random.seed(42)
    periods = 200

    # Simulate AR(1) consumption growth (persistent process)
    rho_true = 0.35  # Quarterly AR(1) persistence
    e = np.random.normal(loc=0.0, scale=0.005, size=periods)
    
    delta_c_sim = np.zeros(periods)
    delta_c_sim[0] = 0.005
    for t in range(1, periods):
        delta_c_sim[t] = 0.003 * (1 - rho_true) + rho_true * delta_c_sim[t-1] + e[t]

    C_t_sim = 100 * np.exp(np.cumsum(delta_c_sim))

    # Solve for beta with AR(1) & Long-Run Variance
    res = estimate_epstein_zin_linear_c(
        C_t=C_t_sim,
        psi=1.5,
        gamma=10.0,
        r_f=0.015,
        freq='quarterly',
        max_lags=4
    )

    print(f"Estimated AR(1) Persistence (rho_c):  {res['rho_c']:.4f}")
    print(f"Short-Run Variance (Annualized):        {res['var_sr_annual']:.6f}")
    print(f"Long-Run Variance (Annualized):         {res['var_lr_annual']:.6f}")
    print(f"Estimated Subjective Discount Factor:   {res['beta']:.6f}")