import numpy as np
import matplotlib.pyplot as plt
from classic_processes import gen_brownian, grahovac_psi_brownian
from compute_Y_from_X import compute_cemt, extract_psi, compute_L_multifractal_dilation

np.random.seed(42)

# Wider log-time range gives much cleaner slope regression against log(t)
t_grid = np.geomspace(1.0, 20.0, 80)
s_grid = np.log(t_grid)
N_samples = 100000
sigma = 1.0
H = 0.5

X = gen_brownian(t_grid, S0=0.0, mu=0.0, sigma=sigma, N=N_samples)

# --- CHECK 1: Empirical psi_hat vs analytical psi_true ---
theta_pos = np.linspace(0.05, 1.0, 100)
M_hat = compute_cemt(X, theta_pos, c=1.0)
psi_hat = extract_psi(M_hat, t_grid, c=1.0)
psi_true = grahovac_psi_brownian(theta_pos, sigma)

# Fit imaginary slope Im(psi_hat) ~ slope * theta
est_slope_imag = np.polyfit(theta_pos, np.imag(psi_hat), 1)[0]
max_re_err = np.max(np.abs(np.real(psi_hat) - np.real(psi_true)))
max_im_err = np.max(np.abs(np.imag(psi_hat) - np.imag(psi_true)))

print("=== CHECK 1: Exponent Estimation ===")
print(f"Estimated Im slope: {est_slope_imag:.5f} (theoretical H = {H:.5f})")
print(f"Max |Re(psi_hat) - Re(psi_true)|: {max_re_err:.5f}")
print(f"Max |Im(psi_hat) - Im(psi_true)|: {max_im_err:.5f}")

# --- CHECK 2: Analytical inverse Lamperti baseline Y_det(s) = exp(-H*s) * X(exp(s)) ---
L_det = -H * s_grid[None, :]  # Deterministic log-scaling for H-self-similar BM
Y_det = compute_L_multifractal_dilation(X, t_grid, L_det, s_grid)

mean_det = np.mean(Y_det, axis=0)
std_det = np.std(Y_det, axis=0)

print("\n=== CHECK 2: Deterministic Inverse Lamperti Baseline ===")
print(f"Mean(Y_det) min / max: {np.min(mean_det):.5f} / {np.max(mean_det):.5f}")
print(f"Std(Y_det)  min / max: {np.min(std_det):.5f} / {np.max(std_det):.5f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(theta_pos, np.imag(psi_hat), "g-", label="Estimated Im($\\hat{\\psi}$)")
axes[0].plot(theta_pos, np.imag(psi_true), "m--", label="Theoretical Im($\\psi$) = $0.5\\theta$")
axes[0].plot(theta_pos, np.real(psi_hat), "b-", label="Estimated Re($\\hat{\\psi}$)")
axes[0].set_title("Check 1: $\\hat{\\psi}$ vs Theoretical on Wider Log-Time")
axes[0].set_xlabel("$\\theta$")
axes[0].set_ylabel("$\\psi$")
axes[0].legend(fontsize="small")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].plot(s_grid, mean_det, "b-", label="Mean $\\mathbb{E}[Y_{\\mathrm{det}}(s)]$")
axes[1].plot(s_grid, std_det, "r-", label="Std $\\sigma[Y_{\\mathrm{det}}(s)]$")
axes[1].set_title("Check 2: Analytical Baseline $Y_{\\mathrm{det}}(s) = e^{-0.5s}X(e^s)$")
axes[1].set_xlabel("Log-Time $s = \\log(t)$")
axes[1].set_ylabel("Value")
axes[1].legend(fontsize="small")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

### How to Read What This Tells You
#* **If Check 1 is tight and Check 2 is flat:** Your exponent estimator and Grahovac's inverse-Lamperti formula for self-similarity are working as expected, and any drift or variance spike in your full run is coming from the **Fourier inversion + discrete inverse-CDF random-walk sampling** (`compute_increment_cdf_fft` + `sample_levy_process`)[cite: 2, 21, 34].
#* **If Check 1 already shows a slope offset:** Check `extract_psi` and the `log(t)` span—small slope errors get multiplied by `s` / `ds` when reconstructing $L(s)$[cite: 2, 34].

#If you run this, share the printed numbers and what you see—we can use that exact baseline to pin down the remaining variance in `L_paths`.