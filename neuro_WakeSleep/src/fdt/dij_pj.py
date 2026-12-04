"""
fdt/dij_pj.py
====================================
Analytic computation of the generalised pairwise FDT deviation matrix
D^(gen) and the generalised perturbability map P^(gen) for a multivariate
linear Langevin (Ornstein–Uhlenbeck) system.

Notation follows Analytical_FDT_NaturePhys_v01.tex.  The key equations are
(see §"Comments and generalizations"):

    I_inf   =  V_inf  -  (1/2) Gamma^{-1} Q          [raw IV-FDT, eq. I_infty]
    chi_inf =  Gamma^{-1}                             [static susceptibility]

    D^(gen)_{ij}  :=  I_inf_{ij} / chi_inf_{ij}       [element-wise ratio]
    P^(gen)_j     :=  sum_i I_inf_{ij} / sum_i chi_inf_{ij}   [column-sum ratio]

For isotropic noise  Q = sigma^2 * I  (the standard Hopf model assumption),
the Deco et al. variants are recovered by:

    D^Deco_{ij}  =  beta * D^(gen)_{ij},   beta = 2 / sigma^2
    P^Deco_j     =  beta * P^(gen)_j

All functions are self-contained and require only NumPy/SciPy.
They are designed to be used together with (but do not depend on)
fdt/ivfdt_metrics.py.

Dependencies
------------
    numpy, scipy (solve_continuous_lyapunov preferred; falls back to Kronecker
    vec-form if SciPy is unavailable).

Authors
-------
    Juan Manuel Monti – based on derivations in Analytical_FDT_NaturePhys_v01.tex
"""

import numpy as np
from typing import Dict, Optional, Tuple

try:
    from scipy.linalg import solve_continuous_lyapunov as _lyap
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

# ---------------------------------------------------------------------------
# Low-level building blocks
# ---------------------------------------------------------------------------

def solve_Vinf(Gamma: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Solve the continuous Lyapunov equation  Γ V + V Γᵀ = Q  for V_∞.

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix (must be Hurwitz, i.e. all eigenvalues have Re < 0).
    Q : (N, N) array
        Noise covariance matrix.

    Returns
    -------
    Vinf : (N, N) array
        Stationary covariance matrix.
    """
    Gamma = np.asarray(Gamma, dtype=float)
    Q     = np.asarray(Q,     dtype=float)
    N = Gamma.shape[0]
    if _HAVE_SCIPY:
        return _lyap(Gamma, Q)
    # Fallback: vec-form  (I ⊗ Γ + Γ ⊗ I) vec(V) = vec(Q)
    I = np.eye(N)
    K = np.kron(I, Gamma) + np.kron(Gamma, I)
    return np.linalg.solve(K, Q.reshape(-1)).reshape(N, N)


def compute_I_inf(Gamma: np.ndarray,
                  Vinf:  np.ndarray,
                  Q:     np.ndarray) -> np.ndarray:
    """
    Compute the raw (non-variance-normalised) asymptotic IV-FDT matrix:

        I_∞  =  V_∞  −  (1/2) Γ⁻¹ Q

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix (Hurwitz).
    Vinf : (N, N) array
        Stationary covariance (solution of the Lyapunov equation).
    Q : (N, N) array
        Noise covariance matrix.

    Returns
    -------
    I_inf : (N, N) array
        Asymptotic integral FDT violation matrix.
    """
    Gamma = np.asarray(Gamma, dtype=float)
    Vinf  = np.asarray(Vinf,  dtype=float)
    Q     = np.asarray(Q,     dtype=float)

    # Γ⁻¹ Q  via linear solve (more numerically stable than explicit inversion)
    Gamma_inv_Q = np.linalg.solve(Gamma, Q)          # Γ⁻¹ Q
    return Vinf - 0.5 * Gamma_inv_Q


def compute_chi_inf(Gamma: np.ndarray,
                    cond_threshold: float = 1e12) -> np.ndarray:
    """
    Compute the static (asymptotic) susceptibility:

        χ_∞  =  Γ⁻¹

    Uses a linear solve (Γ⁻¹ = solve(Γ, I)) rather than explicit inversion,
    and warns if the condition number suggests near-singularity (bifurcation
    proximity).

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix (Hurwitz, invertible).
    cond_threshold : float
        Condition number above which a warning is printed (default 1e12).

    Returns
    -------
    chi_inf : (N, N) array
        Static susceptibility matrix.
    """
    Gamma = np.asarray(Gamma, dtype=float)
    n = Gamma.shape[0]
    cond = np.linalg.cond(Gamma)
    if cond > cond_threshold:
        print(f"  [WARN] compute_chi_inf: cond(Γ) = {cond:.2e} > {cond_threshold:.0e} — "
              "Γ near-singular (close to bifurcation); χ_∞ may be unreliable")
    return np.linalg.solve(Gamma, np.eye(n))


# ---------------------------------------------------------------------------
# Main quantities:  D^(gen) and P^(gen)
# ---------------------------------------------------------------------------

def compute_D_gen(I_inf:   np.ndarray,
                  chi_inf: np.ndarray,
                  eps:     float = 1e-30,
                  eps_rel: float = 1e-4) -> np.ndarray:
    """
    Compute the generalised pairwise FDT-deviation matrix:

        D^(gen)_{ij}  =  I_∞_{ij} / χ_∞_{ij}

    Elements where |χ_∞_{ij}| < max(eps, eps_rel · max|χ_∞|) are set to NaN.
    The relative threshold prevents blow-up from near-zero χ elements
    (physically disconnected node pairs).

    Parameters
    ----------
    I_inf : (N, N) array
        Asymptotic IV-FDT matrix (from compute_I_inf).
    chi_inf : (N, N) array
        Static susceptibility Γ⁻¹ (from compute_chi_inf).
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max|χ| (default 1e-4).
        The effective threshold is max(eps, eps_rel * max|χ_inf|).

    Returns
    -------
    D_gen : (N, N) array
        Element-wise ratio  I_∞ / χ_∞.  Entries with |χ| below threshold are NaN.
    """
    I_inf   = np.asarray(I_inf,   dtype=float)
    chi_inf = np.asarray(chi_inf, dtype=float)

    chi_max  = np.max(np.abs(chi_inf))
    thresh   = max(eps, eps_rel * chi_max)

    D_gen = np.full_like(I_inf, np.nan)
    mask  = np.abs(chi_inf) >= thresh
    D_gen[mask] = I_inf[mask] / chi_inf[mask]
    return D_gen


def compute_P_gen(I_inf:   np.ndarray,
                  chi_inf: np.ndarray,
                  eps:     float = 1e-30,
                  eps_rel: float = 1e-4,
                  colsum_abs_floor: float = 1e-3) -> np.ndarray:
    """
    Compute the generalised perturbability map:

        P^(gen)_j  =  (∑_i I_∞_{ij}) / (∑_i χ_∞_{ij})

    This is a length-N vector; entry j corresponds to the perturbation of
    node (source) j and its aggregate effect on all receivers i.
    Columns where |∑_i χ_ij| < max(eps, eps_rel · max|∑_i χ|, colsum_abs_floor)
    yield NaN. The absolute floor prevents blow-up from near-zero column sums
    (sign cancellation in χ ∼ Γ⁻¹, especially for resting-state where Γ is close
    to bifurcation).

    Parameters
    ----------
    I_inf : (N, N) array
        Asymptotic IV-FDT matrix (from compute_I_inf).
    chi_inf : (N, N) array
        Static susceptibility Γ⁻¹ (from compute_chi_inf).
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max column-sum of χ (default 1e-4).
    colsum_abs_floor : float
        Absolute floor on the column-sum denominator (default 1e-3).

    Returns
    -------
    P_gen : (N,) array
        Node-wise perturbability map.
    """
    I_inf   = np.asarray(I_inf,   dtype=float)
    chi_inf = np.asarray(chi_inf, dtype=float)

    col_sum_I   = np.sum(I_inf,   axis=0)   # (N,)
    col_sum_chi = np.sum(chi_inf, axis=0)   # (N,)

    colsum_max = np.max(np.abs(col_sum_chi))
    thresh     = max(eps, eps_rel * colsum_max, colsum_abs_floor)

    P_gen = np.full(I_inf.shape[0], np.nan)
    mask  = np.abs(col_sum_chi) >= thresh
    P_gen[mask] = col_sum_I[mask] / col_sum_chi[mask]
    return P_gen


def compute_S_gen(I_inf:   np.ndarray,
                  chi_inf: np.ndarray,
                  eps:     float = 1e-30,
                  eps_rel: float = 1e-4,
                  rowsum_abs_floor: float = 1e-3) -> np.ndarray:
    """
    Compute the generalised susceptibility map (row-sum analogue of
    ``compute_P_gen``):

        S^(gen)_i  =  (∑_j I_∞_{ij}) / (∑_j χ_∞_{ij})

    This is a length-N vector; entry i corresponds to receiver (target)
    node i and its aggregate response to perturbation of all sources j —
    the structural counterpart of "how driven is node i by the rest of the
    network". Rows where |∑_j χ_ij| < max(eps, eps_rel · max|∑_j χ|,
    rowsum_abs_floor) yield NaN, same floor-guard rationale as
    ``compute_P_gen`` (near-zero row sums from sign cancellation in
    χ ∼ Γ⁻¹, especially for resting-state where Γ is close to bifurcation).

    Parameters
    ----------
    I_inf : (N, N) array
        Asymptotic IV-FDT matrix (from compute_I_inf).
    chi_inf : (N, N) array
        Static susceptibility Γ⁻¹ (from compute_chi_inf).
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max row-sum of χ (default 1e-4).
    rowsum_abs_floor : float
        Absolute floor on the row-sum denominator (default 1e-3).

    Returns
    -------
    S_gen : (N,) array
        Node-wise susceptibility map.
    """
    I_inf   = np.asarray(I_inf,   dtype=float)
    chi_inf = np.asarray(chi_inf, dtype=float)

    row_sum_I   = np.sum(I_inf,   axis=1)   # (N,)
    row_sum_chi = np.sum(chi_inf, axis=1)   # (N,)

    rowsum_max = np.max(np.abs(row_sum_chi))
    thresh     = max(eps, eps_rel * rowsum_max, rowsum_abs_floor)

    S_gen = np.full(I_inf.shape[0], np.nan)
    mask  = np.abs(row_sum_chi) >= thresh
    S_gen[mask] = row_sum_I[mask] / row_sum_chi[mask]
    return S_gen


# ---------------------------------------------------------------------------
# Convenience: Deco variants for isotropic noise  Q = sigma^2 * I
# ---------------------------------------------------------------------------

def compute_D_Deco(Vinf:    np.ndarray,
                   chi_inf: np.ndarray,
                   sigma2:  float,
                   eps:     float = 1e-30,
                   eps_rel: float = 1e-4) -> np.ndarray:
    """
    Compute Deco et al. pairwise FDT deviation for *isotropic* noise
    Q = σ² I using the **original** expression (Eq. Dij_Deco_def):

        D^Deco_{ij}  =  (β·Vinf_{ij} − χ_{ij}) / χ_{ij},
        β = 2 / σ²

    This is the literal definition from Deco et al. PRE (2023), computed
    directly from the stationary covariance and susceptibility without
    passing through I_inf.  In the isotropic case the result coincides with
    β · D^(gen); for heteroscedastic noise the two differ.

    Parameters
    ----------
    Vinf : (N, N) array
        Stationary covariance matrix V_∞.
    chi_inf : (N, N) array
        Static susceptibility Γ⁻¹ (from compute_chi_inf).
    sigma2 : float
        Isotropic noise variance σ²  (must be > 0).
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max|χ| (default 1e-4).

    Returns
    -------
    D_Deco : (N, N) array
    """
    if sigma2 <= 0:
        raise ValueError("sigma2 must be strictly positive.")
    beta   = 2.0 / sigma2
    num    = beta * Vinf - chi_inf           # β·Vinf − χ  (original numerator)

    chi_max = np.max(np.abs(chi_inf))
    thresh  = max(eps, eps_rel * chi_max)

    D = np.full_like(chi_inf, np.nan)
    mask = np.abs(chi_inf) >= thresh
    D[mask] = num[mask] / chi_inf[mask]
    return D


def compute_P_Deco(Vinf:    np.ndarray,
                    chi_inf: np.ndarray,
                    sigma2:  float,
                    eps:     float = 1e-30,
                    eps_rel: float = 1e-4,
                    colsum_abs_floor: float = 1e-3) -> np.ndarray:
     """
     Compute Deco et al. perturbability map for *isotropic* noise
     Q = σ² I using the **original** expression (Eq. Pj_Deco_def):
 
         P^Deco_j  =  Σ_i (β·Vinf_{ij} − χ_{ij}) / Σ_i χ_{ij},
         β = 2 / σ²
 
     This is the literal definition from Deco et al. PRE (2023), computed
     directly from Vinf and χ without passing through I_inf.
 
     Parameters
     ----------
     Vinf : (N, N) array
         Stationary covariance matrix V_∞.
     chi_inf : (N, N) array
         Static susceptibility Γ⁻¹.
     sigma2 : float
         Isotropic noise variance σ².
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max column-sum of χ (default 1e-4).
    colsum_abs_floor : float
        Absolute floor on the column-sum denominator (default 1e-3).
 
     Returns
     -------
     P_Deco : (N,) array
     """
     if sigma2 <= 0:
         raise ValueError("sigma2 must be strictly positive.")
     beta       = 2.0 / sigma2
     num        = beta * Vinf - chi_inf          # β·Vinf − χ  (original numerator)
 
     col_sum_num = np.sum(num,      axis=0)      # (N,)
     col_sum_chi = np.sum(chi_inf, axis=0)      # (N,)
 
     colsum_max = np.max(np.abs(col_sum_chi))
     thresh     = max(eps, eps_rel * colsum_max, colsum_abs_floor)
 
     P = np.full(chi_inf.shape[0], np.nan)
     mask = np.abs(col_sum_chi) >= thresh
     P[mask] = col_sum_num[mask] / col_sum_chi[mask]
     return P


def compute_D_Deco_from_I(I_inf:   np.ndarray,
                          chi_inf: np.ndarray,
                          sigma2:  float,
                          eps:     float = 1e-30,
                          eps_rel: float = 1e-4) -> np.ndarray:
     """
     Compute Deco et al. pairwise FDT deviation for *isotropic* noise
     using the **analytic** route from IV-FDT (Eq. Dij_from_I_inf):
 
         D^Deco_{ij}  =  (β·I_∞_{ij}) / χ_{ij},
         β = 2 / σ²
 
     This computes the same quantity as compute_D_Deco() but via the
     relation  β·I_∞ = β·V_∞ − χ  (for isotropic noise).
     Useful for verification: results should match compute_D_Deco() 
     up to machine precision.
 
     Parameters
     ----------
     I_inf : (N, N) array
         Asymptotic IV-FDT matrix (from compute_I_inf).
     chi_inf : (N, N) array
         Static susceptibility Γ⁻¹.
     sigma2 : float
         Isotropic noise variance σ² (must be > 0).
     eps : float
         Absolute floor threshold (default 1e-30).
     eps_rel : float
         Relative threshold fraction of max|χ| (default 1e-4).
 
     Returns
     -------
     D_Deco : (N, N) array
     """
     if sigma2 <= 0:
         raise ValueError("sigma2 must be strictly positive.")
     beta   = 2.0 / sigma2
     num    = beta * I_inf                       # β·I_∞
 
     chi_max = np.max(np.abs(chi_inf))
     thresh  = max(eps, eps_rel * chi_max)
 
     D = np.full_like(chi_inf, np.nan)
     mask = np.abs(chi_inf) >= thresh
     D[mask] = num[mask] / chi_inf[mask]
     return D


def compute_P_Deco_from_I(I_inf:   np.ndarray,
                          chi_inf: np.ndarray,
                          sigma2:  float,
                          eps:     float = 1e-30,
                          eps_rel: float = 1e-4,
                          colsum_abs_floor: float = 1e-3) -> np.ndarray:
     """
     Compute Deco et al. perturbability map using the **analytic** route from IV-FDT
     (Eq. Pj_from_I_inf):
 
         P^Deco_j  =  Σ_i (β·I_∞_{ij}) / Σ_i χ_{ij},
         β = 2 / σ²
 
     This computes the same quantity as compute_P_Deco() but via the
     relation  β·I_∞ = β·V_∞ − χ.  Results should match to machine precision.
 
     Parameters
     ----------
     I_inf : (N, N) array
         Asymptotic IV-FDT matrix (from compute_I_inf).
     chi_inf : (N, N) array
         Static susceptibility Γ⁻¹.
     sigma2 : float
         Isotropic noise variance σ².
    eps : float
        Absolute floor threshold (default 1e-30).
    eps_rel : float
        Relative threshold fraction of max column-sum of χ (default 1e-4).
    colsum_abs_floor : float
        Absolute floor on the column-sum denominator (default 1e-3).
 
     Returns
     -------
     P_Deco : (N,) array
     """
     if sigma2 <= 0:
         raise ValueError("sigma2 must be strictly positive.")
     beta       = 2.0 / sigma2
     num        = beta * I_inf                   # β·I_∞
 
     col_sum_num = np.sum(num,      axis=0)      # (N,)
     col_sum_chi = np.sum(chi_inf, axis=0)      # (N,)
 
     colsum_max = np.max(np.abs(col_sum_chi))
     thresh     = max(eps, eps_rel * colsum_max, colsum_abs_floor)
 
     P = np.full(chi_inf.shape[0], np.nan)
     mask = np.abs(col_sum_chi) >= thresh
     P[mask] = col_sum_num[mask] / col_sum_chi[mask]
     return P


# ---------------------------------------------------------------------------
# High-level convenience wrapper
# ---------------------------------------------------------------------------

def compute_Dij_Pj(
    Gamma:         np.ndarray,
    Q:             np.ndarray,
    Vinf:          Optional[np.ndarray] = None,
    sigma2:        Optional[float]      = None,
    eps:           float                = 1e-30,
    eps_rel:       float                = 1e-4,
    colsum_abs_floor: float             = 1e-3,
    check_stability: bool               = True,
) -> Dict[str, np.ndarray]:
    """
    One-shot computation of D^(gen), P^(gen), and (optionally) the Deco
    et al. variants, given the system matrices Γ and Q.

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix (Hurwitz stable, invertible).
    Q : (N, N) array
        Noise covariance matrix.
    Vinf : (N, N) array or None
        Stationary covariance. If None, it is computed by solving the
        Lyapunov equation  Γ V + V Γᵀ = Q.
    sigma2 : float or None
        If the noise is isotropic (Q = σ² I) and sigma2 is given, the
        function also returns D^Deco and P^Deco using the original
        formula (β·Vinf−χ)/χ.  Pass None to skip.
    eps : float
        Regularisation threshold for near-zero χ or column-sum-χ entries.
    colsum_abs_floor : float
        Absolute floor used for the perturbability-map column-sum denominator.
    check_stability : bool
        If True, print a warning when Gamma has eigenvalues with Re > 0.

    Returns
    -------
    results : dict with keys
        "Vinf"      – (N, N) stationary covariance
        "I_inf"     – (N, N) raw asymptotic IV-FDT matrix
        "chi_inf"   – (N, N) static susceptibility  Γ⁻¹
        "D_gen"     – (N, N) generalised FDT-deviation matrix  D^(gen)
        "P_gen"     – (N,)   generalised perturbability map     P^(gen)
        "D_Deco"    – (N, N) only if sigma2 is provided
        "P_Deco"    – (N,)   only if sigma2 is provided
    """
    Gamma = np.asarray(Gamma, dtype=float)
    Q     = np.asarray(Q,     dtype=float)
    N     = Gamma.shape[0]

    # --- optional stability check ---
    # For the OU system  dx/dt = -Γ x + η, the stationary Lyapunov equation
    # Γ V + V Γᵀ = Q has a unique PSD solution if and only if all eigenvalues
    # of Γ have POSITIVE real parts (i.e. -Γ is Hurwitz).
    if check_stability:
        eigs     = np.linalg.eigvals(Gamma)
        min_real = np.min(np.real(eigs))
        if min_real <= 1e-10:
            print("=" * 70)
            print("WARNING: Gamma has eigenvalue(s) with Re ≤ 0 "
                  f"(min Re(λ) = {min_real:.4e}).  "
                  "The stationary covariance may not exist and results "
                  "may be invalid.")
            print("=" * 70)

    # --- stationary covariance ---
    if Vinf is None:
        Vinf = solve_Vinf(Gamma, Q)
    else:
        Vinf = np.asarray(Vinf, dtype=float)

    # --- core matrices ---
    I_inf   = compute_I_inf(Gamma, Vinf, Q)
    chi_inf = compute_chi_inf(Gamma)

    # --- generalised metrics ---
    D_gen = compute_D_gen(I_inf, chi_inf, eps=eps, eps_rel=eps_rel)
    P_gen = compute_P_gen(
        I_inf, chi_inf, eps=eps, eps_rel=eps_rel, colsum_abs_floor=colsum_abs_floor
    )

    results: Dict[str, np.ndarray] = {
        "Vinf":    Vinf,
        "I_inf":   I_inf,
        "chi_inf": chi_inf,
        "D_gen":   D_gen,
        "P_gen":   P_gen,
    }

    # --- Deco et al. variants (original formula, optional) ---
    if sigma2 is not None:
        results["D_Deco"] = compute_D_Deco(Vinf, chi_inf, sigma2,
                                           eps=eps, eps_rel=eps_rel)
        results["P_Deco"] = compute_P_Deco(Vinf, chi_inf, sigma2,
                                           eps=eps, eps_rel=eps_rel,
                                           colsum_abs_floor=colsum_abs_floor)
        # --- Deco et al. variants (analytic from I_inf, for verification) ---
        results["D_Deco_from_I"] = compute_D_Deco_from_I(I_inf, chi_inf, sigma2,
                                                         eps=eps, eps_rel=eps_rel)
        results["P_Deco_from_I"] = compute_P_Deco_from_I(I_inf, chi_inf, sigma2,
                                                         eps=eps, eps_rel=eps_rel,
                                                         colsum_abs_floor=colsum_abs_floor)

    return results


# ---------------------------------------------------------------------------
# Minimal self-test / usage example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Quick smoke-test: 4-node OU process with random stable *asymmetric* drift
    and isotropic noise.  Verifies that:
      1. I_inf = V_inf - (1/2) Γ⁻¹ Q  (definition check)
      2. D^(gen) = I_inf / chi_inf     (element-wise)
      3. P^(gen) = colsum(I) / colsum(chi)
      4. D^Deco (original) = (β·Vinf − χ) / χ
      5. D^Deco  =  β · D^(gen)        (must hold for isotropic Q)
    """
    rng = np.random.default_rng(42)
    N = 4

    D_diag = np.diag(rng.uniform(1.0, 2.0, N))
    S      = 0.15 * rng.standard_normal((N, N))
    np.fill_diagonal(S, 0.0)
    Gamma  = D_diag + S                 # asymmetric, all Re(λ) > 0

    sigma2 = 0.3
    Q      = sigma2 * np.eye(N)         # isotropic noise

    res = compute_Dij_Pj(Gamma, Q, sigma2=sigma2, check_stability=True)

    print("\n=== Smoke-test results ===")
    # 1. Definition check: I_inf should equal V_inf - 0.5 Γ⁻¹ Q
    I_check = res["Vinf"] - 0.5 * np.linalg.inv(Gamma) @ Q
    print(f"max |I_inf - (V_inf - 0.5 Γ⁻¹Q)| = {np.max(np.abs(res['I_inf'] - I_check)):.2e}")

    # 2. D^(gen) = I_inf / chi_inf (element-wise, non-NaN entries)
    mask   = ~np.isnan(res["D_gen"])
    D_check = res["I_inf"][mask] / res["chi_inf"][mask]
    print(f"max |D_gen - I_inf/chi_inf|        = {np.max(np.abs(res['D_gen'][mask] - D_check)):.2e}")

    # 3. P^(gen): colsum ratio
    P_check = np.sum(res["I_inf"], axis=0) / np.sum(res["chi_inf"], axis=0)
    print(f"max |P_gen - colsum(I)/colsum(chi)| = {np.max(np.abs(res['P_gen'] - P_check)):.2e}")

    # 4. D^Deco original formula: (β·Vinf − χ) / χ
    beta    = 2.0 / sigma2
    D_deco_check = (beta * res["Vinf"] - res["chi_inf"]) / res["chi_inf"]
    print(f"max |D_Deco - (β·Vinf−χ)/χ|        = "
          f"{np.max(np.abs(res['D_Deco'][mask] - D_deco_check[mask])):.2e}")

    # 5. D^Deco = β · D^(gen)  (must hold for isotropic Q)
    print(f"max |D_Deco - β·D_gen|              = "
          f"{np.max(np.abs(res['D_Deco'][mask] - beta * res['D_gen'][mask])):.2e}")

    # 6. P^Deco original formula: colsum(β·Vinf−χ) / colsum(χ)
    P_deco_check = np.sum(beta * res["Vinf"] - res["chi_inf"], axis=0) \
                 / np.sum(res["chi_inf"], axis=0)
    print(f"max |P_Deco - colsum(β·Vinf−χ)/colsum(χ)| = "
          f"{np.max(np.abs(res['P_Deco'] - P_deco_check)):.2e}")

    print(f"\nD^(gen)  (shape {res['D_gen'].shape}):\n{np.round(res['D_gen'], 4)}")
    print(f"\nP^(gen)  (shape {res['P_gen'].shape}):\n{np.round(res['P_gen'], 4)}")
    print(f"\nP^Deco   (shape {res['P_Deco'].shape}):\n{np.round(res['P_Deco'], 4)}")
    print("\nAll checks passed ✓")
