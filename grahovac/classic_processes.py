import numpy as np
import matplotlib.pyplot as plt

def _prepare_inputs(theta_grid, t_grid, dtype=float):
    """
    Prepares input grids for vectorized 2D computation:
    - theta_grid: Shape (N_t, N_fft) -> kept as theta of shape (N_t, N_fft)
    - t_grid: Shape (N_t,) -> reshaped to t of shape (N_t, 1)
    
    Returns
    -------
    theta : ndarray of shape (N_t, N_fft)
    t     : ndarray of shape (N_t, 1)
    """
    t = np.asarray(t_grid, dtype=dtype).squeeze()
    if t.ndim == 1:
        t = t[:, None]  # Shape: (N_t, 1)
    elif t.ndim == 0:
        t = t[None, None]
        
    theta = np.asarray(theta_grid, dtype=dtype)
    if theta.ndim == 1:
        theta = theta[None, :]  # Fallback for 1D theta_grid
    elif theta.ndim == 3:
        theta = theta.squeeze(axis=1)  # Handle 3D inputs if present
        
    return theta, t


# =====================================================================
# 1. Brownian Motion (no drift)
# =====================================================================
def gen_brownian(t_grid, S0, mu, sigma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    Z0 = np.random.normal(size=N)
    paths[:, 0] = S0 + mu * t0 + sigma * np.sqrt(t0) * Z0

    if num_steps > 1:
        Z = np.random.normal(size=(N, num_steps - 1))
        increments = mu * dt + sigma * np.sqrt(dt) * Z
        paths[:, 1:] = paths[:, [0]] + np.cumsum(increments, axis=1)
    
    return np.squeeze(paths)

def char_exp_brownian(theta_grid, t_grid, S0, mu, sigma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    return 1j * theta * (S0 + mu * t) - 0.5 * (sigma**2) * (theta**2) * t

def grahovac_psi_brownian(theta_grid, sigma):
    return 0.5 * 1j * theta_grid

def analytical_Y_brownian(t_grid, X_paths, S0=0.0):
    """Inverse Lamperti transform Y(s) = t^{-1/2} (X(t) - S0) for Brownian motion."""
    t = np.asarray(t_grid, dtype=float)
    X = np.asarray(X_paths, dtype=float)
    return (X - S0) / np.sqrt(t)

# =====================================================================
# 2. Geometric Brownian Motion (GBM) with S0=1
# =====================================================================
def gen_gbm(t_grid, mu, sigma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    dt = np.diff(t_grid)
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    paths[:, 0] = 1.0
    
    Z = np.random.normal(size=(N, num_steps - 1))
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    paths[:, 1:] = 1.0 * np.exp(np.cumsum(log_increments, axis=1))
    
    return np.squeeze(paths)

def char_exp_gbm(theta_grid, t_grid, mu, sigma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    drift_term = mu - 0.5 * sigma**2
    return t * (drift_term * 1j * theta - 0.5 * (sigma**2) * (theta**2))

# =====================================================================
# 3. Fractional Brownian Motion (fBm)
# =====================================================================
def gen_fbm(t_grid, H, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    num_steps = len(t_grid)
    
    t1, t2 = np.meshgrid(t_grid, t_grid)
    cov = 0.5 * (np.abs(t1)**(2*H) + np.abs(t2)**(2*H) - np.abs(t1 - t2)**(2*H))
    
    paths = np.random.multivariate_normal(mean=np.zeros(num_steps), cov=cov, size=N)
    
    return np.squeeze(paths)

def char_exp_fbm(theta_grid, t_grid, H):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    return -0.5 * (theta**2) * (np.abs(t)**(2 * H))

def grahovac_psi_fbm(theta_grid, H):
    return 1j * H * theta_grid

# =====================================================================
# 4. Ornstein-Uhlenbeck (OU) Process
# =====================================================================
def gen_ou(t_grid, S0, kappa, mu, sigma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    paths[:, 0] = S0
    
    for j in range(num_steps - 1):
        dt = t_grid[j+1] - t_grid[j]
        mean = mu + (paths[:, j] - mu) * np.exp(-kappa * dt)
        std = sigma * np.sqrt((1.0 - np.exp(-2 * kappa * dt)) / (2 * kappa))
        paths[:, j+1] = mean + std * np.random.normal(size=N)
        
    return np.squeeze(paths)

def char_exp_ou(theta_grid, t_grid, S0, kappa, mu, sigma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    mean_t = mu + (S0 - mu) * np.exp(-kappa * t)
    var_t = (sigma**2 / (2 * kappa)) * (1.0 - np.exp(-2 * kappa * t))
    return 1j * theta * mean_t - 0.5 * var_t * (theta**2)


# =====================================================================
# 5. Cox-Ingersoll-Ross (CIR)
# =====================================================================
def gen_cir(t_grid, S0, kappa, mu, sigma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    num_steps = len(t_grid)
    d = 4 * kappa * mu / (sigma**2)
    
    paths = np.zeros((N, num_steps))
    paths[:, 0] = S0
    
    for j in range(num_steps - 1):
        dt = t_grid[j+1] - t_grid[j]
        c = (sigma**2 / (4 * kappa)) * (1.0 - np.exp(-kappa * dt))
        lambda_param = (4 * kappa * paths[:, j] * np.exp(-kappa * dt)) / (sigma**2 * (1.0 - np.exp(-kappa * dt)))
        paths[:, j+1] = c * np.random.noncentral_chisquare(df=d, nonc=lambda_param, size=N)
        
    return np.squeeze(paths)

def char_exp_cir(theta_grid, t_grid, S0, kappa, mu, sigma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=complex)
    exp_kt = np.exp(-kappa * t)
    c = (sigma**2 / (2 * kappa)) * (1.0 - exp_kt)
    
    B_t = (1j * theta * exp_kt) / (1.0 - 1j * theta * c)
    A_t = -(2 * kappa * mu / sigma**2) * np.log(1.0 - 1j * theta * c)
    
    return A_t + B_t * S0


# =====================================================================
# 6. Cauchy Process
# =====================================================================
def gen_cauchy(t_grid, S0, gamma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    U0 = np.random.uniform(0.0, 1.0, size=N)
    paths[:, 0] = S0 + gamma * t0 * np.tan(np.pi * (U0 - 0.5))

    if num_steps > 1:
        U = np.random.uniform(0.0, 1.0, size=(N, num_steps - 1))
        increments = gamma * dt * np.tan(np.pi * (U - 0.5))
        paths[:, 1:] = paths[:, [0]] + np.cumsum(increments, axis=1)
    
    return np.squeeze(paths)

def char_exp_cauchy(theta_grid, t_grid, S0, gamma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    return 1j * theta * S0 - gamma * t * np.abs(theta)

def grahovac_psi_cauchy(theta_grid, gamma):
    return 1j * theta_grid

def analytical_Y_cauchy(t_grid, X_paths, S0=0.0):
    """Inverse Lamperti transform Y(s) = t^{-1} (X(t) - S0) for Cauchy motion."""
    t = np.asarray(t_grid, dtype=float)
    X = np.asarray(X_paths, dtype=float)
    return (X - S0) / t

# =====================================================================
# 7. Gamma Process
# =====================================================================
def gen_gamma(t_grid, S0, gamma, lambda_param, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    scale = 1.0 / lambda_param
    paths[:, 0] = S0 + np.random.gamma(shape=gamma * t0, scale=scale, size=N)

    if num_steps > 1:
        increments = np.random.gamma(shape=gamma * dt, scale=scale, size=(N, num_steps - 1))
        paths[:, 1:] = paths[:, [0]] + np.cumsum(increments, axis=1)
    
    return np.squeeze(paths)

def char_exp_gamma(theta_grid, t_grid, S0, gamma, lambda_param):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    return 1j * theta * S0 - gamma * t * np.log(1.0 - 1j * theta / lambda_param)

# =====================================================================
# 8. Variance-Gamma (VG) Process
# =====================================================================
def gen_variance_gamma(t_grid, S0, theta1, sigma, nu, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)
    
    paths = np.zeros((N, num_steps))
    G0 = np.random.gamma(shape=t0 / nu, scale=nu, size=N)
    Z0 = np.random.normal(size=N)
    paths[:, 0] = S0 + theta1 * G0 + sigma * np.sqrt(G0) * Z0

    if num_steps > 1:
        dG = np.random.gamma(shape=dt / nu, scale=nu, size=(N, num_steps - 1))
        Z = np.random.normal(size=(N, num_steps - 1))
        increments = theta1 * dG + sigma * np.sqrt(dG) * Z
        paths[:, 1:] = paths[:, [0]] + np.cumsum(increments, axis=1)
    
    return np.squeeze(paths)

def char_exp_variance_gamma(theta_grid, t_grid, S0, theta1, sigma, nu):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    arg = 1.0 - 1j * theta * theta1 * nu + 0.5 * (sigma**2) * (theta**2) * nu
    return 1j * theta * S0 - (t / nu) * np.log(arg)

# =====================================================================
# 9. Symmetric α-Stable Process
# =====================================================================

def _sample_sym_alpha_stable(alpha, size):
    V = np.random.uniform(-np.pi / 2.0, np.pi / 2.0, size=size)
    W = np.random.exponential(scale=1.0, size=size)

    numerator = np.sin(alpha * V)
    denominator = np.cos(V) ** (1.0 / alpha)
    factor = (np.cos((1.0 - alpha) * V) / W) ** ((1.0 - alpha) / alpha)

    return (numerator / denominator) * factor

def gen_alpha_stable(t_grid, S0, alpha, sigma, N=1):
    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    if np.any(t_grid <= 1.0):
        raise ValueError("t_grid must have all points > 1.0 for this generator.")

    if alpha == 2:
        return gen_brownian(t_grid, S0, mu=0.0, sigma=sigma * np.sqrt(2.0), N=N)

    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)

    paths = np.zeros((N, num_steps), dtype=float)
    Y0 = _sample_sym_alpha_stable(alpha, size=N)
    paths[:, 0] = S0 + sigma * (t0 ** (1.0 / alpha)) * Y0

    if num_steps > 1:
        Y = _sample_sym_alpha_stable(alpha, size=(N, num_steps - 1))
        increments = sigma * (dt ** (1.0 / alpha)) * Y
        paths[:, 1:] = paths[:, [0]] + np.cumsum(increments, axis=1)

    return np.squeeze(paths)

def char_exp_alpha_stable(theta_grid, t_grid, S0, alpha, sigma):
    theta, t = _prepare_inputs(theta_grid, t_grid, dtype=float)
    return 1j * theta * S0 - (sigma**alpha) * t * (np.abs(theta)**alpha)

def grahovac_psi_alpha_stable(theta_grid, alpha, sigma):
    return 1j * theta_grid/alpha

# ==============================================
# multi-fractal examples
# ==============================================
# =====================================================================
# 10: L-Multifractal Brownian Analog on t in [1, inf)
# =====================================================================
def _gen_stationary_ou_log_grid(s_grid, lam, y0_std=1.0, N=1):
    """
    Simulates a stationary Ornstein-Uhlenbeck process Y(s) on s_grid = log(t)
    with covariance Cov(Y(s1), Y(s2)) = y0_std^2 * exp(-lam * |s1 - s2|).
    """
    s_grid = np.asarray(s_grid, dtype=float).ravel()
    N_s = s_grid.size
    Y = np.zeros((N, N_s), dtype=float)
    if N_s == 0:
        return Y

    # Stationary initial draw at s_grid[0]
    Y[:, 0] = np.random.normal(0.0, y0_std, size=N)
    if N_s == 1:
        return Y

    ds = np.diff(s_grid)
    if np.any(ds < 0.0):
        raise ValueError("s_grid must be non-decreasing.")

    decay = np.exp(-lam * ds)
    cond_std = y0_std * np.sqrt(np.maximum(0.0, 1.0 - decay ** 2))
    Z = np.random.normal(size=(N, N_s - 1))
    for k in range(N_s - 1):
        Y[:, k + 1] = decay[k] * Y[:, k] + cond_std[k] * Z[:, k]
    return Y


def gen_l_multifractal_bm_dilation(
    t_grid,
    sigma_L=0.35,
    mu_L=None,
    ou_lambda=0.5,
    y0_std=1.0,
    N=1,
    return_components=False,
):
    """
    Dilation-domain (t >= 1, s = log(t) >= 0) analog of Grahovac's L-multifractal
    Brownian construction:
      - Y(s): stationary OU process on s = log(t) (known analytically in law)
      - L(s): Brownian motion with drift mu_L and diffusion sigma_L (Re(Psi) != 0)
      - X(t): reconstructed via log|X(t)| = log|Y(s)| - L(s) so that
              log|Y(s)| = L(s) + log|X(e^s)| under your inverse Lamperti transform.
    """
    t_grid = np.asarray(t_grid, dtype=float).ravel()
    if np.any(t_grid < 1.0):
        raise ValueError("t_grid must satisfy t >= 1.0 for the dilation domain.")

    s_grid = np.log(t_grid)
    N_s = s_grid.size

    # Default drift mirrors the paper's quadratic-tilt structure while keeping
    # Re(Psi) = -0.5 * sigma_L^2 * theta^2 active for Fourier inversion tests.
    if mu_L is None:
        mu_L = -0.5 * (sigma_L ** 2)

    # 1. Stationary OU target Y(s)
    Y = _gen_stationary_ou_log_grid(s_grid, lam=max(ou_lambda, 1e-6), y0_std=y0_std, N=N)

    # 2. Scaling Levy process L(s) starting at 0
    L = np.zeros((N, N_s), dtype=float)
    if N_s > 1:
        ds = np.diff(s_grid)
        dL = mu_L * ds[None, :] + sigma_L * np.sqrt(ds)[None, :] * np.random.normal(
            size=(N, N_s - 1)
        )
        L[:, 1:] = np.cumsum(dL, axis=1)

    # 3. Planted multifractal process X(t) with known Y(s)
    sign_Y = np.where(Y >= 0.0, 1.0, -1.0)
    log_abs_X = np.log(np.maximum(np.abs(Y), 1e-12)) - L
    X = sign_Y * np.exp(np.clip(log_abs_X, -700.0, 700.0))

    X_out = np.squeeze(X)
    if not return_components:
        return X_out
    return X_out, Y, L

def grahovac_psi_l_multifractal_bm(theta_grid, mu_L=-0.06125, sigma_L=0.35):
    """
    Analytical scaling exponent Psi(theta) = i * mu_L * theta - 0.5 * sigma_L^2 * theta^2
    for the L-multifractal Brownian analog (non-zero real decay for sigma_L > 0).
    """
    theta = np.asarray(theta_grid, dtype=float)
    # opposite sign of imaginary part to match CEMT on log|X| = log|Y| - L
    return -1j * mu_L * theta - 0.5 * (sigma_L ** 2) * (theta ** 2)

def analytical_Y_l_multifractal_bm(t_grid, y0_std=1.0, N=1, Y_planted=None):
    """
    Analytical stationary target Y(s) for the L-multifractal BM dilation benchmark.
    If Y_planted is provided, returns it directly; otherwise returns moments/reference
    matching the stationary OU target (mean 0, variance y0_std^2).
    """
    if Y_planted is not None:
        return np.asarray(Y_planted, dtype=float)
    s_grid = np.log(np.asarray(t_grid, dtype=float))
    return _gen_stationary_ou_log_grid(s_grid, lam=0.5, y0_std=y0_std, N=N)

# =====================================================================
# 11: Planted-Pair L-Multifractals (Grahovac Theorem 4.1 / 4.2 Benchmark)
# =====================================================================
def _sample_levy_increments(ds, driver, params, N):
    """
    Samples independent increments dL_k of shape (N, len(ds)) for supported
    non-trivial characteristic exponents Psi(theta):
      - 'variance_gamma': params = {'theta1': ..., 'sigma': ..., 'nu': ...}
      - 'merton_jd':      params = {'mu': ..., 'sigma': ..., 'lam': ..., 'jump_mu': ..., 'jump_std': ...}
      - 'gamma':          params = {'shape_rate': ..., 'scale': ...}
    """
    ds = np.asarray(ds, dtype=float).ravel()
    M = ds.size
    if M == 0:
        return np.zeros((N, 0), dtype=float)

    if driver == "variance_gamma":
        theta1 = float(params.get("theta1", -0.1))
        sigma = float(params.get("sigma", 0.25))
        nu = float(params.get("nu", 0.3))
        dG = np.random.gamma(shape=ds[None, :] / nu, scale=nu, size=(N, M))
        Z = np.random.normal(size=(N, M))
        return theta1 * dG + sigma * np.sqrt(dG) * Z

    if driver == "merton_jd":
        mu = float(params.get("mu", -0.05))
        sigma = float(params.get("sigma", 0.2))
        lam = float(params.get("lam", 1.5))
        jump_mu = float(params.get("jump_mu", -0.1))
        jump_std = float(params.get("jump_std", 0.25))
        dW = mu * ds[None, :] + sigma * np.sqrt(ds)[None, :] * np.random.normal(size=(N, M))
        counts = np.random.poisson(lam * ds[None, :], size=(N, M))
        # Vectorized compound normal jumps
        max_k = int(np.max(counts)) if counts.size else 0
        jumps = np.zeros((N, M), dtype=float)
        if max_k > 0:
            draws = np.random.normal(jump_mu, jump_std, size=(N, M, max_k))
            mask = np.arange(max_k)[None, None, :] < counts[:, :, None]
            jumps = np.sum(draws * mask, axis=2)
        return dW + jumps

    if driver == "gamma":
        rate = float(params.get("rate", 1.0))
        scale = float(params.get("scale", 0.2))
        return np.random.gamma(shape=rate * ds[None, :], scale=scale, size=(N, M))

    raise ValueError(f"Unsupported Lévy driver: {driver}")


def gen_planted_pair_l_multifractal(
    t_grid,
    driver="variance_gamma",
    driver_params=None,
    y_generator=None,
    N=1,
    return_components=True,
):
    """
    Constructs a planted-pair multifractal benchmark on t >= 1 with known
    stationary target Y(s), known scaling exponent Psi(theta), and synthetic
    L(s) so you can validate Fourier inversion + Lamperti recovery in law.
    """
    t_grid = np.asarray(t_grid, dtype=float).ravel()
    if np.any(t_grid < 1.0):
        raise ValueError("t_grid must satisfy t >= 1.0.")

    s_grid = np.log(t_grid)
    N_s = s_grid.size
    params = dict(driver_params or {})

    if y_generator is None:
        Y = _gen_stationary_ou_log_grid(s_grid, lam=0.5, y0_std=1.0, N=N)
    else:
        Y = np.asarray(y_generator(s_grid, N), dtype=float)
        if Y.ndim == 1:
            Y = np.broadcast_to(Y[None, :], (N, N_s)).copy()

    L = np.zeros((N, N_s), dtype=float)
    if N_s > 1:
        ds = np.diff(s_grid)
        dL = _sample_levy_increments(ds, driver=driver, params=params, N=N)
        L[:, 1:] = np.cumsum(dL, axis=1)

    sign_Y = np.where(Y >= 0.0, 1.0, -1.0)
    log_abs_X = np.log(np.maximum(np.abs(Y), 1e-12)) - L
    X = sign_Y * np.exp(np.clip(log_abs_X, -700.0, 700.0))

    psi_true = lambda th: grahovac_psi_planted_pair(th, driver=driver, params=params)
    if not return_components:
        return np.squeeze(X)
    return np.squeeze(X), Y, L, psi_true

def grahovac_psi_planted_pair(theta_grid, driver="variance_gamma", params=None):
    """
    Analytical characteristic exponent Psi(theta) = log E[exp(i * theta * L(1))]
    for the planted Lévy driver.
    """
    theta = np.asarray(theta_grid, dtype=float)
    cfg = params or {}
    if driver == "variance_gamma":
        theta1 = float(cfg.get("theta1", -0.1))
        sigma = float(cfg.get("sigma", 0.25))
        nu = float(cfg.get("nu", 0.3))
        arg = 1.0 - 1j * theta * theta1 * nu + 0.5 * (sigma ** 2) * (theta ** 2) * nu
        psi = -(1.0 / nu) * np.log(arg)

    if driver == "merton_jd":
        mu = float(cfg.get("mu", -0.05))
        sigma = float(cfg.get("sigma", 0.2))
        lam = float(cfg.get("lam", 1.5))
        jump_mu = float(cfg.get("jump_mu", -0.1))
        jump_std = float(cfg.get("jump_std", 0.25))
        jump_cf = np.exp(1j * theta * jump_mu - 0.5 * (jump_std ** 2) * (theta ** 2))
        psi = 1j * theta * mu - 0.5 * (sigma ** 2) * (theta ** 2) + lam * (jump_cf - 1.0)

    if driver == "gamma":
        rate = float(cfg.get("rate", 1.0))
        scale = float(cfg.get("scale", 0.2))
        psi = -rate * np.log(1.0 - 1j * theta * scale)

    if driver in ["variance_gamma", "merton_jd", "gamma"]:
        return np.conj(psi)
    else:
        raise ValueError(f"Unsupported Lévy driver: {driver}")


def analytical_Y_planted_pair(t_grid, Y_planted=None, y0_std=1.0, N=1):
    """
    Analytical stationary target Y(s) for the planted-pair L-multifractal benchmark.
    Returns Y_planted when available; otherwise draws from the default OU law.
    """
    if Y_planted is not None:
        return np.asarray(Y_planted, dtype=float)
    s_grid = np.log(np.asarray(t_grid, dtype=float))
    return _gen_stationary_ou_log_grid(s_grid, lam=0.5, y0_std=y0_std, N=N)


# ====================================================================
# correlated brownian motion
# ====================================================================

def gen_correlated_brownian(t_grid, S0, mu, sigma, rho=0.0, N=1, rng=None):
    """
    Generates a pair (X1, X2) of correlated Brownian motions on t_grid with
    marginal laws matching gen_brownian(t_grid, S0, mu, sigma, N=N) and
    increment/innovation correlation rho in [-1, 1].
    """
    if not (-1.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [-1, 1], got {rho}.")

    t_grid = np.asarray(t_grid, dtype=float).squeeze()
    t0 = t_grid[0]
    dt = np.diff(t_grid)
    num_steps = len(t_grid)

    generator = np.random if rng is None else rng

    if abs(rho) == 0.0 and rng is None:
        X1 = np.atleast_2d(gen_brownian(t_grid, S0, mu, sigma, N=N))
        X2 = np.atleast_2d(gen_brownian(t_grid, S0, mu, sigma, N=N))
        return np.squeeze(X1), np.squeeze(X2)

    Z0_1 = generator.normal(size=N)
    Z0_2 = generator.normal(size=N)
    W0_1 = rho * Z0_1 + np.sqrt(max(0.0, 1.0 - rho**2)) * Z0_2

    X1 = np.zeros((N, num_steps), dtype=float)
    X2 = np.zeros((N, num_steps), dtype=float)
    X1[:, 0] = S0 + mu * t0 + sigma * np.sqrt(t0) * Z0_1
    X2[:, 0] = S0 + mu * t0 + sigma * np.sqrt(t0) * W0_1

    if num_steps > 1:
        Z1 = generator.normal(size=(N, num_steps - 1))
        Z2 = generator.normal(size=(N, num_steps - 1))
        W1 = rho * Z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * Z2

        inc1 = mu * dt + sigma * np.sqrt(dt) * Z1
        inc2 = mu * dt + sigma * np.sqrt(dt) * W1
        X1[:, 1:] = X1[:, [0]] + np.cumsum(inc1, axis=1)
        X2[:, 1:] = X2[:, [0]] + np.cumsum(inc2, axis=1)

    return np.squeeze(X1), np.squeeze(X2)


# =====================================================================
# Execution and Visualization Block
# =====================================================================
if __name__ == "__main__":
    np.random.seed(42)
    
    N_t = 100
    N_fft = 200
    N_samples = 5

    # 1. t_grid of shape (N_t,)
    t_grid = np.linspace(1.0, 2.0, N_t)
    
    # 2. theta_grid of shape (N_t, N_fft)
    theta_single = np.linspace(-4.0, 4.0, N_fft)
    theta_grid = np.tile(theta_single, (N_t, 1))  # Shape: (N_t, N_fft)

    # Process configurations
    process_list = [
        {
            "name": "Brownian Motion",
            "gen": lambda: gen_brownian(t_grid, S0=0.0, mu=0.1, sigma=0.2, N=N_samples),
            "char": lambda: char_exp_brownian(theta_grid, t_grid, S0=0.0, mu=0.1, sigma=0.2)
        },
        {
            "name": "Geometric Brownian Motion",
            "gen": lambda: gen_gbm(t_grid, mu=0.05, sigma=0.2, N=N_samples),
            "char": lambda: char_exp_gbm(theta_grid, t_grid, mu=0.05, sigma=0.2)
        },
        {
            "name": "Fractional Brownian Motion",
            "gen": lambda: gen_fbm(t_grid, H=0.7, N=N_samples),
            "char": lambda: char_exp_fbm(theta_grid, t_grid, H=0.7)
        },
        {
            "name": "Ornstein-Uhlenbeck",
            "gen": lambda: gen_ou(t_grid, S0=10.0, kappa=1.5, mu=5.0, sigma=1.0, N=N_samples),
            "char": lambda: char_exp_ou(theta_grid, t_grid, S0=10.0, kappa=1.5, mu=5.0, sigma=1.0)
        },
        {
            "name": "Cox-Ingersoll-Ross",
            "gen": lambda: gen_cir(t_grid, S0=2.0, kappa=2.0, mu=2.0, sigma=0.5, N=N_samples),
            "char": lambda: char_exp_cir(theta_grid, t_grid, S0=2.0, kappa=2.0, mu=2.0, sigma=0.5)
        },
        {
            "name": "Cauchy Process",
            "gen": lambda: gen_cauchy(t_grid, S0=0.0, gamma=1.0, N=N_samples),
            "char": lambda: char_exp_cauchy(theta_grid, t_grid, S0=0.0,gamma=1.0)
        },
        {
            "name": "Gamma Process",
            "gen": lambda: gen_gamma(t_grid, S0=0.0, gamma=2.0, lambda_param=1.0, N=N_samples),
            "char": lambda: char_exp_gamma(theta_grid, t_grid, S0=0.0, gamma=2.0, lambda_param=1.0)
        },
        {
            "name": "Variance Gamma",
            "gen": lambda: gen_variance_gamma(t_grid, S0=0.0, theta1=0.1, sigma=0.2, nu=0.2, N=N_samples),
            "char": lambda: char_exp_variance_gamma(theta_grid, t_grid, S0=0.0, theta1=0.1, sigma=0.2, nu=0.2)
        },
        {
            "name": "Alpha-Stable",
            "gen": lambda: gen_alpha_stable(t_grid, S0=0.0, alpha=1.5, sigma=1.0, N=N_samples),
            "char": lambda: char_exp_alpha_stable(theta_grid, t_grid, S0=0.0, alpha=1.5, sigma=1.0)
        }
    ]

    fig, axes = plt.subplots(len(process_list), 2, figsize=(14, 3 * len(process_list)))

    t_first_val = t_grid[0]
    t_last_val = t_grid[-1]

    for idx, proc in enumerate(process_list):
        # Plot sample paths
        paths = proc["gen"]()
        ax_path = axes[idx, 0]
        for i in range(N_samples):
            ax_path.plot(t_grid, paths[i, :], lw=1.2)
            
        ax_path.set_title(f"{proc['name']} - Sample Paths (N={N_samples})")
        ax_path.set_xlabel("Time t")
        ax_path.set_ylabel("S_t")
        ax_path.grid(True, linestyle="--", alpha=0.5)

        # Compute characteristic exponent matrix -> Shape: (N_t, N_fft)
        psi_matrix = proc["char"]()
        print(f"{proc['name']} output shape: {psi_matrix.shape}")  # Outputs (100, 200)

        # Slice for t_first and t_last
        psi_first = psi_matrix[0, :]
        psi_last = psi_matrix[-1, :]
        theta_vec = theta_grid[0, :]

        ax_char = axes[idx, 1]
        ax_char.plot(theta_vec, np.real(psi_first), 'b-', label=f"Re(Ψ) @ t={t_first_val:.2f}")
        ax_char.plot(theta_vec, np.imag(psi_first), 'b--', label=f"Im(Ψ) @ t={t_first_val:.2f}")
        ax_char.plot(theta_vec, np.real(psi_last), 'r-', label=f"Re(Ψ) @ t={t_last_val:.2f}")
        ax_char.plot(theta_vec, np.imag(psi_last), 'r--', label=f"Im(Ψ) @ t={t_last_val:.2f}")

        ax_char.set_title(f"{proc['name']} - Characteristic Exponent Ψ(t, θ)")
        ax_char.set_xlabel("θ")
        ax_char.set_ylabel("Ψ(t, θ)")
        ax_char.legend(fontsize=8, loc="best")
        ax_char.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()
# %%
