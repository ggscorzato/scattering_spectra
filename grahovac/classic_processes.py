from networkx import sigma
import numpy as np
import matplotlib.pyplot as plt
from sympy import arg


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
