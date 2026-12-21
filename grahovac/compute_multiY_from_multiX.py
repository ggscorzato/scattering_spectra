import numpy as np

from classic_processes import  (gen_brownian, gen_gbm, gen_fbm, gen_cir, 
                                gen_cauchy, gen_gamma, gen_variance_gamma, gen_alpha_stable,
                                gen_l_multifractal_bm_dilation, gen_planted_pair_l_multifractal,
                                grahovac_psi_brownian, grahovac_psi_fbm, grahovac_psi_cauchy, grahovac_psi_alpha_stable,
                                grahovac_psi_l_multifractal_bm, grahovac_psi_planted_pair,
                                analytical_Y_brownian, analytical_Y_cauchy, 
                                analytical_Y_l_multifractal_bm,analytical_Y_planted_pair)
from estimate_grids import estimate_fft_grids_timerange
from cdf_refinements import (compute_increment_cdf_guarded, estimate_x_grid_from_psi)
from cdf_integrations import (compute_increment_cdf_fft,
                              compute_increment_cdf_fft_gil_pelaez, 
                              compute_increment_cdf_fft_phase_gl, 
                              compute_increment_cdf_fft_tikhonov)
from levy_copula_qmc import sample_coupled_levy_processes
from compute_Y_from_X import compute_L_multifractal_dilation, compute_cemt, extract_psi

from classic_processes import gen_correlated_brownian


def compute_multiY_from_multiX(X_list, t_grid, times_used, c_shift=0.0, cfg=None):
    """
    Compute multiple Y processes from multiple X processes using the Grahovac method.

    Parameters:
    - X_list: List of input processes (each as a 2D array).
    - t_grid: Time grid for the processes.
    - times_used: Indices of the time grid to be used.
    - c_shift: Shift parameter for the computation.
    - cfg: Configuration dictionary for additional parameters.

    Returns:
    - Y_results: List of computed Y processes corresponding to each X process.
    """
    s_grid = np.log(t_grid)
    t_grid_sub = t_grid[times_used]
    s_grid_sub = s_grid[times_used]

    series_specs = []
    X_subs = []
    for X_i in X_list:
        X_i = np.atleast_2d(np.asarray(X_i, dtype=float))
        X_i_sub = X_i[:, times_used]
        X_subs.append(X_i_sub)

        grid_i = estimate_fft_grids_timerange(X_i, t_grid, times_used)
        theta_i = grid_i["theta_grid"]
        mask_i = np.abs(theta_i) <= grid_i["theta_max"]

        M_hat_i = np.zeros((len(theta_i), len(times_used)), dtype=np.complex128)
        M_hat_i[mask_i, :] = compute_cemt(X_i_sub, theta_i[mask_i], c=c_shift, max_memory_gb=16)

        psi_hat_i = np.zeros(len(theta_i), dtype=complex)
        psi_hat_i[mask_i] = extract_psi(M_hat_i[mask_i, :], t_grid_sub, c=c_shift, noise_floor=grid_i["noise_floor"])

        cdf_i, x_grid_i = compute_increment_cdf_guarded(
            compute_increment_cdf_fft_gil_pelaez, psi_hat_i, theta_i, s_grid_sub, x_grid=None
        )
        series_specs.append((cdf_i, x_grid_i))

    L_paths_list = sample_coupled_levy_processes(series_specs, s_grid_sub, N_paths=1000, config=cfg)

    Y_results = [
        compute_L_multifractal_dilation(X_subs[i], t_grid_sub, L_paths_list[i], s_grid_sub, max_exp_arg=700.0)
        for i in range(len(X_list))
    ]
    return Y_results
# ==============================================
# TEST
# ==============================================


if __name__ == "__main__":
    import inspect
    from levy_copula_qmc import CouplingConfig

    rng = np.random.default_rng(42)

    # 1. Shared time grid (t >= 1.0 for dilation domain) and path dimensions
    t_grid = np.linspace(1.0, 10.0, 100)
    times_used = np.arange(1, len(t_grid))  # drop t=1.0 so log(t) increments are positive
    N_paths = 1000
    target_rho = 0.8
    sigma_1, sigma_2 = 0.35, 0.35

    # 2. Generate two correlated Brownian motions X_1(t), X_2(t) via Cholesky on increments
    X1, X2 = gen_correlated_brownian(
        t_grid, S0=0.0, mu=0.0, sigma=sigma_1, rho=target_rho, N=N_paths, rng=rng
    )
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)

    # Guard against exact zeros in log-space diagnostics
    eps_x = 1e-12
    X1_safe = np.where(np.abs(X1) > eps_x, X1, eps_x)
    X2_safe = np.where(np.abs(X2) > eps_x, X2, eps_x)

    # 3. Configure coupled Lévy sampler (accepts either CouplingConfig or dict if adapted)
    cfg_params = inspect.signature(CouplingConfig).parameters
    if "rho" in cfg_params:
        cfg = CouplingConfig(copula="student_t", sampling="mc", rho=target_rho, df=5.0, seed=123)
    else:
        cfg = {"copula": "student_t", "sampling": "mc", "rho": target_rho, "df": 5.0, "seed": 123}

    # 4. Run multi-series inverse Lamperti transform
    Y_results = compute_multiY_from_multiX(
        [X1_safe, X2_safe],
        t_grid=t_grid,
        times_used=times_used,
        c_shift=1.0,
        cfg=cfg,
    )
    Y1_lin, log_abs_Y1, _ = Y_results[0]
    Y2_lin, log_abs_Y2, _ = Y_results[1]

    def _mean_time_corr(A, B):
        corrs = []
        for k in range(A.shape[1]):
            a, b = A[:, k], B[:, k]
            mask = np.isfinite(a) & np.isfinite(b)
            if np.sum(mask) > 2 and np.std(a[mask]) > 0 and np.std(b[mask]) > 0:
                corrs.append(np.corrcoef(a[mask], b[mask])[0, 1])
        return float(np.mean(corrs)) if corrs else np.nan

    def _pooled_corr(A, B):
        a, b = A.ravel(), B.ravel()
        mask = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[mask], b[mask])[0, 1])

    X1_sub, X2_sub = X1_safe[:, times_used], X2_safe[:, times_used]
    print(f"Input  X corr  (pooled / mean-t): {_pooled_corr(X1_sub, X2_sub):.4f} / {_mean_time_corr(X1_sub, X2_sub):.4f}")
    print(f"Output Y_lin   (pooled / mean-t): {_pooled_corr(Y1_lin, Y2_lin):.4f} / {_mean_time_corr(Y1_lin, Y2_lin):.4f}")
    print(f"Output log|Y|  (pooled / mean-t): {_pooled_corr(log_abs_Y1, log_abs_Y2):.4f} / {_mean_time_corr(log_abs_Y1, log_abs_Y2):.4f}")
    print(f"Output d(log|Y|) pooled corr      : {_pooled_corr(np.diff(log_abs_Y1, axis=1), np.diff(log_abs_Y2, axis=1)):.4f}")