"""
levy_copula_qmc.py

Increment-Level Copula / QMC coupling sampler for generating multiple
co-jumping Lévy processes {L_i(s)} on a shared s_grid while preserving
each series' independent (cdf_i, x_grid_i) marginal laws.
"""

from dataclasses import dataclass
from typing import Literal, Sequence, Tuple
import numpy as np
from scipy.stats import norm, t as student_t

try:
    from scipy.stats.qmc import Sobol
    _HAS_SOBOL = True
except ImportError:  # pragma: no cover
    _HAS_SOBOL = False


CopulaFamily = Literal["student_t", "gaussian", "independence"]
SamplingMode = Literal["qmc_sobol", "mc"]


@dataclass
class CouplingConfig:
    copula: CopulaFamily = "student_t"
    sampling: SamplingMode = "qmc_sobol"
    # Correlation matrix (M, M) for the latent copula; defaults to equicorrelated 0.7
    corr: np.ndarray | None = None
    rho: float = 0.7
    # Degrees of freedom for Student-t copula (lower => stronger tail co-jumps)
    df: float = 3.0
    # Clamp uniforms away from {0, 1} to prevent infinite inverse-CDF/t quantiles
    u_eps: float = 1e-5
    # Optional seed for reproducibility (used by PRNG and Sobol scrambling)
    seed: int | None = None
    # If True, use a fresh QMC/MC block per step k (preserves independent increments)
    scramble_per_step: bool = True


def _sanitize_cdf_rows(cdfs: np.ndarray, n_x: int, expected_steps: int) -> np.ndarray:
    cdfs = np.asarray(cdfs, dtype=float)
    if cdfs.ndim != 2 or cdfs.shape[0] != expected_steps or cdfs.shape[1] != n_x:
        raise ValueError(
            f"Expected CDF shape ({expected_steps}, {n_x}), got {cdfs.shape}."
        )
    out = np.empty_like(cdfs)
    for k in range(expected_steps):
        row = np.nan_to_num(cdfs[k, :], nan=0.0, posinf=1.0, neginf=0.0)
        row = np.maximum.accumulate(np.clip(row, 0.0, 1.0))
        row[-1] = 1.0
        out[k, :] = row
    return out


def _build_corr_matrix(M: int, corr: np.ndarray | None, rho: float) -> np.ndarray:
    if corr is not None:
        R = np.asarray(corr, dtype=float)
        if R.shape != (M, M):
            raise ValueError(f"corr must have shape ({M}, {M}), got {R.shape}.")
        return R
    R = np.full((M, M), float(rho), dtype=float)
    np.fill_diagonal(R, 1.0)
    return R


def _draw_copula_uniforms_step(
    M: int,
    N_paths: int,
    cfg: CouplingConfig,
    R: np.ndarray,
    rng: np.random.Generator,
    sobol: Sobol | None,
) -> np.ndarray:
    """
    Returns coupled uniforms U of shape (N_paths, M) for a single step k.
    """
    eps = float(cfg.u_eps)

    if cfg.copula == "independence":
        if cfg.sampling == "qmc_sobol" and sobol is not None:
            base_u = sobol.random(N_paths)
            return np.clip(base_u, eps, 1.0 - eps)
        return rng.uniform(eps, 1.0 - eps, size=(N_paths, M))

    # Latent M-dimensional uniform draws (either QMC Sobol or PRNG)
    if cfg.sampling == "qmc_sobol":
        if not _HAS_SOBOL or sobol is None:
            raise RuntimeError("scipy.stats.qmc.Sobol is unavailable; use sampling='mc'.")
        z_u = np.clip(sobol.random(N_paths), eps, 1.0 - eps)
    else:
        z_u = rng.uniform(eps, 1.0 - eps, size=(N_paths, M))

    L_chol = np.linalg.cholesky(R)

    if cfg.copula == "gaussian":
        Z = norm.ppf(z_u)                      # (N_paths, M)
        Z_corr = Z @ L_chol.T
        U = norm.cdf(Z_corr)
    elif cfg.copula == "student_t":
        nu = float(cfg.df)
        if nu <= 0:
            raise ValueError("Student-t copula degrees of freedom df must be > 0.")
        # Map first M columns to correlated normals, plus 1 shared chi-square clock
        # for tail co-jumping across all series
        Z = norm.ppf(z_u)
        Z_corr = Z @ L_chol.T
        if cfg.sampling == "qmc_sobol" and sobol is not None:
            chi_u = np.clip(sobol.random(N_paths)[:, 0], eps, 1.0 - eps)
            # Invert chi-square via gamma(df/2, scale=2) approximation using normal/inverse
            from scipy.special import gammaincinv
            chi2_draws = 2.0 * gammaincinv(0.5 * nu, chi_u)
        else:
            chi2_draws = rng.chisquare(df=nu, size=N_paths)
        scale = np.sqrt(nu / np.maximum(chi2_draws, 1e-12))[:, None]
        T_corr = Z_corr * scale
        U = student_t.cdf(T_corr, df=nu)
    else:
        raise ValueError(f"Unsupported copula family: {cfg.copula}")

    return np.clip(U, eps, 1.0 - eps)


def sample_coupled_levy_processes(
    series_specs: Sequence[Tuple[np.ndarray, np.ndarray]],
    s_grid: np.ndarray,
    N_paths: int = 1000,
    config: CouplingConfig | None = None,
) -> list[np.ndarray]:
    """
    Generates M coupled Lévy processes {L_i(s)}_{i=1}^M on a shared s_grid.

    Parameters
    ----------
    series_specs : sequence of (cdfs_i, x_grid_i)
        Each entry gives the step-dependent increment CDFs of shape (M_steps, n_x_i)
        and its own spatial grid x_grid_i of shape (n_x_i,).
    s_grid : ndarray
        Shared log-time grid of shape (K_times,), so M_steps = K_times - 1.
    N_paths : int
        Number of trajectories to simulate per series.
    config : CouplingConfig, optional
        Copula / QMC coupling settings.

    Returns
    -------
    L_paths_list : list of ndarray
        List of length M, each of shape (N_paths, len(s_grid)).
    """
    cfg = config if config is not None else CouplingConfig()
    s_grid = np.asarray(s_grid, dtype=float)
    K_times = s_grid.size
    M_steps = K_times - 1
    if M_steps < 1:
        raise ValueError("s_grid must contain at least 2 points.")

    M = len(series_specs)
    if M == 0:
        return []

    R = _build_corr_matrix(M, cfg.corr, cfg.rho)
    rng = np.random.default_rng(cfg.seed)

    # Sanitize all series CDFs upfront and cache x_grids
    cdfs_mono = []
    x_grids = []
    for cdfs_i, x_i in series_specs:
        x_arr = np.asarray(x_i, dtype=float).ravel()
        cdf_arr = _sanitize_cdf_rows(cdfs_i, x_arr.size, M_steps)
        cdfs_mono.append(cdf_arr)
        x_grids.append(x_arr)

    L_paths_list = [np.zeros((N_paths, K_times), dtype=float) for _ in range(M)]

    sobol_dim = M + (1 if cfg.copula == "student_t" else 0)
    sobol = Sobol(d=sobol_dim, scramble=True, seed=cfg.seed) if (cfg.sampling == "qmc_sobol" and _HAS_SOBOL) else None

    for k in range(M_steps):
        if cfg.scramble_per_step and sobol is not None:
            step_seed = None if cfg.seed is None else int(rng.integers(0, 2**31 - 1))
            sobol_k = Sobol(d=sobol_dim, scramble=True, seed=step_seed)
        else:
            sobol_k = sobol

        U_k = _draw_copula_uniforms_step(M, N_paths, cfg, R, rng, sobol_k)

        for i in range(M):
            idx = np.searchsorted(cdfs_mono[i][k, :], U_k[:, i], side="left")
            idx = np.clip(idx, 0, x_grids[i].size - 1)
            delta_L = x_grids[i][idx]
            L_paths_list[i][:, k + 1] = L_paths_list[i][:, k] + delta_L

    return L_paths_list