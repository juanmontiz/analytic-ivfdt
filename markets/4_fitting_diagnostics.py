#!/usr/bin/env python3
"""
4_fitting_diagnostics.py — Step 4: Goodness-of-Fit Diagnostics

After fitting the OU model, this module checks how well the model represents
the data.  Because conclusions are drawn from the model parameters (Γ, Q,
V_∞), their reliability depends on the fit quality.

Diagnostics computed
--------------------
  R²              — one-step prediction variance explained per node
  Ljung-Box       — univariate portmanteau: residual autocorrelation per node
  Hosking         — multivariate portmanteau: joint test on all residual cross-covariances
  Jarque-Bera     — tests residual Gaussianity per node
  ADF             — unit-root test applied to residuals (stationarity of model errors)
  Q_rel_error     — ||Σ_ε^emp - Σ_ε^model||_F / ||Σ_ε^model||_F (innovation covariance)
  V_rel_error     — ||V_inf - C0_emp||_F / ||C0_emp||_F (stationary covariance)
  Lyapunov_res    — ||Γ V + V Γᵀ - Q||_F / ||Q||_F  (numerical self-consistency)
  SE(Φ)           — asymptotic standard errors for each element of Φ (OLS theory)
  T_eff           — effective sample size per node (integrated autocorrelation time)

Functions
---------
compute_residuals               — one-step prediction residuals
ljung_box_test                  — Ljung-Box Q statistic (no statsmodels needed)
hosking_portmanteau_test        — multivariate portmanteau (Hosking 1980)
compute_residual_acf            — ACF matrix of residuals
compute_phi_standard_errors     — asymptotic SE and t-statistics for each Φ_ij
compute_effective_sample_size   — T_eff per node via integrated autocorrelation time
compute_model_diagnostics       — full diagnostics for a contiguous window
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
from scipy.linalg import norm, inv
from scipy import stats as scipy_stats

try:
    from statsmodels.tsa.stattools import adfuller
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


# =============================================================================
# Helper: Dual-format figure saving
# =============================================================================

def _save_figure_png_svg(save_path, fig=None, dpi=200, save_svg=False):
    """
    Save matplotlib figure in PNG format \(and optionally SVG\).
    
    Parameters
    ----------
    save_path : str or None
        Path without extension (e.g., '/out/fig_name'). If None, no save.
    fig : matplotlib.figure.Figure or None
        Figure to save. If None, uses plt.gcf().
    dpi : int
        Dots per inch for PNG (default: 200). SVG is vector, DPI-independent.
        save_svg : bool
        If True, also save as SVG (vector format). Default is False (PNG only).
    
    Creates
    -------
    {save_path}.png (raster, DPI-dependent) — always created
    {save_path}.svg (vector) — only if save_svg=True
    """
    if save_path is None:
        return
    _fig = fig if fig is not None else plt.gcf()
    _fig.savefig(f'{save_path}.png', dpi=dpi, bbox_inches='tight', format='png')
    if save_svg:
        _fig.savefig(f'{save_path}.svg', dpi=dpi, bbox_inches='tight', format='svg')


# =============================================================================
# 4A. Residual computation
# =============================================================================

def compute_residuals(data, Phi):
    """
    One-step prediction residuals: r[n] = x[n+1] - Phi @ x[n]  (demeaned).

    Returns
    -------
    residuals : (T-1, d) ndarray
    x_dm      : (T, d) ndarray — demeaned data
    """
    x_dm      = data - data.mean(axis=0)
    residuals = x_dm[1:] - (Phi @ x_dm[:-1].T).T
    return residuals, x_dm


# =============================================================================
# 4B. Statistical tests
# =============================================================================

def ljung_box_test(residuals, n_lags=12):
    """
    Ljung-Box portmanteau test for residual autocorrelation.

    Implemented without statsmodels (uses scipy.stats.chi2).

    Returns list of {'Q_stat': float, 'p_value': float}, one entry per column.
    """
    results = []
    for i in range(residuals.shape[1]):
        r    = residuals[:, i]
        T_r  = len(r)
        r    = r - r.mean()
        var_r = np.var(r)
        if var_r < 1e-12:
            results.append({'Q_stat': np.nan, 'p_value': np.nan})
            continue
        Q_LB = 0.0
        for k in range(1, n_lags + 1):
            rho_k = np.dot(r[k:], r[:-k]) / (T_r * var_r)
            Q_LB += rho_k ** 2 / (T_r - k)
        Q_LB   *= T_r * (T_r + 2)
        p_value = 1.0 - scipy_stats.chi2.cdf(Q_LB, df=n_lags)
        results.append({'Q_stat': Q_LB, 'p_value': p_value})
    return results


def hosking_portmanteau_test(residuals, n_lags=12):
    """
    Hosking (1980) multivariate portmanteau test for residual white noise.

    Tests the joint null hypothesis that all residual cross-covariance matrices
    C_1, ..., C_m are simultaneously zero (the residual vector is i.i.d.).
    Unlike the univariate Ljung-Box, this test detects cross-correlations
    between different nodes and is the appropriate test for a multivariate model.

    Statistic
    ---------
        Q_H = T² Σ_{k=1}^{m} [1/(T-k)] · tr(C_k^T C_0^{-1} C_k C_0^{-1})

    where C_k = (1/T) Σ_{t=k}^{T-1} ε_t ε_{t-k}^T is the sample cross-covariance
    matrix at lag k and C_0 is the sample variance-covariance matrix of residuals.

    Under the null (i.i.d. residuals), Q_H ~ χ²(m·d²) asymptotically.
    When residuals come from a fitted VAR(1) model, a conservative correction
    uses df = m·d² - d² = (m-1)·d².  Both df values are returned.

    Parameters
    ----------
    residuals : (T, d) array of model residuals
    n_lags    : int — number of lags m (default 12)

    Returns
    -------
    dict with keys:
        'Q_stat'    : float — test statistic
        'p_value'   : float — p-value under χ²(m·d²)  [conservative: uncorrected df]
        'p_corrected': float — p-value under χ²((m-1)·d²)  [corrected for VAR(1) fit]
        'df'        : int   — degrees of freedom m·d²
        'df_corrected': int — corrected df (m-1)·d²
    """
    T, d = residuals.shape
    eps  = residuals - residuals.mean(axis=0)

    C0 = (eps.T @ eps) / T
    try:
        C0_inv = inv(C0)
    except Exception:
        C0_inv = np.linalg.pinv(C0)

    Q_H = 0.0
    for k in range(1, n_lags + 1):
        Ck     = (eps[k:].T @ eps[:-k]) / T
        term   = np.trace(Ck.T @ C0_inv @ Ck @ C0_inv)
        Q_H   += term / (T - k)
    Q_H *= T ** 2

    df           = n_lags * d ** 2
    df_corrected = max((n_lags - 1) * d ** 2, 1)
    p_val        = float(1.0 - scipy_stats.chi2.cdf(Q_H, df=df))
    p_corrected  = float(1.0 - scipy_stats.chi2.cdf(Q_H, df=df_corrected))

    return {
        'Q_stat':       float(Q_H),
        'p_value':      p_val,
        'p_corrected':  p_corrected,
        'df':           df,
        'df_corrected': df_corrected,
    }


def compute_residual_acf(residuals, max_lag=24):
    """
    ACF matrix of shape (max_lag, d).
    acf[k-1, i] = autocorrelation of residual column i at lag k.
    """
    T, d = residuals.shape
    acf_matrix = np.zeros((max_lag, d))
    for i in range(d):
        r        = residuals[:, i]
        mean_r   = r.mean()
        var_r    = np.var(r)
        if var_r < 1e-12:
            continue
        for k in range(1, max_lag + 1):
            acf_matrix[k - 1, i] = (
                np.dot(r[k:] - mean_r, r[:-k] - mean_r) / (T * var_r))
    return acf_matrix


# =============================================================================
# 4C. Parameter reliability: SE(Φ) and effective sample size
# =============================================================================

def compute_phi_standard_errors(x_dm, Phi, T):
    """
    Asymptotic standard errors for each element of Φ from multivariate OLS.

    For the regression x_{t+1} = Φ x_t + ε_t, OLS theory gives:

        Var(Φ_ij) = [Σ_ε]_ii · [C₀⁻¹]_jj / (T - 1)
        SE(Φ_ij)  = sqrt(Var(Φ_ij))
        t_ij      = Φ_ij / SE(Φ_ij)

    A coupling Φ_ij is statistically significant when |t_ij| ≥ 2 (≈ 95% CI).
    Because Γ = -logm(Φ)/dt, insignificant entries of Φ propagate to
    unreliable off-diagonal entries of Γ and, consequently, of I_∞.

    Parameters
    ----------
    x_dm : (T, d) demeaned data
    Phi  : (d, d) estimated transition matrix
    T    : int — number of observations

    Returns
    -------
    SE_Phi  : (d, d) standard errors for each Φ_ij
    t_stats : (d, d) t-statistics Φ_ij / SE(Φ_ij)
    """
    C0 = (x_dm[:-1].T @ x_dm[:-1]) / (T - 1)
    try:
        C0_inv = np.linalg.inv(C0)
    except np.linalg.LinAlgError:
        C0_inv = np.linalg.pinv(C0)

    residuals = x_dm[1:] - (Phi @ x_dm[:-1].T).T
    Sigma_eps = (residuals.T @ residuals) / (T - 1)

    # SE(Φ_ij) = sqrt(Σ_ε_ii · C₀⁻¹_jj / (T - 1))
    # written as outer product of sqrt-diagonal vectors for efficiency
    sigma_diag = np.sqrt(np.maximum(np.diag(Sigma_eps), 0.0))
    c0inv_diag = np.sqrt(np.maximum(np.diag(C0_inv),    0.0))
    SE_Phi  = np.outer(sigma_diag, c0inv_diag) / np.sqrt(max(T - 1, 1))
    # Standard two-tailed t-test: t = Φ / SE (not absolute value)
    t_stats = Phi / (SE_Phi + 1e-12)
    return SE_Phi, t_stats


def compute_effective_sample_size(x_dm, max_lag=None):
    """
    Effective sample size per node via the integrated autocorrelation time.

        T_eff_i = T / (1 + 2 · Σ_{k=1}^{K} ρ_i(k))

    The ACF sum is truncated at the first lag where |ρ_i(k)| < 2/√T
    (standard noise floor for sample autocorrelations).

    T_eff quantifies the actual statistical power available for estimating
    Φ_ij: a node with T = 900 months but τ_int = 10 months has T_eff ≈ 45,
    contributing far less to coupling estimates than a white-noise node.

    Parameters
    ----------
    x_dm    : (T, d) demeaned data
    max_lag : int — maximum lag to consider (default T // 3)

    Returns
    -------
    T_eff      : (d,) effective sample sizes (months)
    tau_int    : (d,) integrated autocorrelation times (months)
    acf_curves : (max_lag, d) ACF arrays (for plotting)
    """
    T, d = x_dm.shape
    if max_lag is None:
        max_lag = T // 3

    noise_floor = 2.0 / np.sqrt(T)
    T_eff      = np.zeros(d)
    tau_int    = np.zeros(d)
    acf_curves = np.zeros((max_lag, d))

    for i in range(d):
        r     = x_dm[:, i]
        var_r = np.var(r)
        if var_r < 1e-12:
            T_eff[i]   = float(T)
            tau_int[i] = 0.5
            continue

        acf = np.array([
            np.dot(r[k:] - r.mean(), r[:-k] - r.mean()) / (T * var_r)
            for k in range(1, max_lag + 1)
        ])
        acf_curves[:, i] = acf

        # Truncated sum: stop when |ρ_k| falls below noise floor
        cumsum = 0.0
        for k in range(max_lag):
            if np.abs(acf[k]) < noise_floor:
                break
            cumsum += acf[k]

        tau_int[i] = 0.5 + cumsum          # integrated autocorrelation time
        T_eff[i]   = T / (2.0 * tau_int[i])

    return T_eff, tau_int, acf_curves


# =============================================================================
# 4D. Full diagnostics (contiguous + seasonal)
# =============================================================================

def compute_model_diagnostics(data, Phi, Gamma, Q, V_inf, node_names,
                               dt=1.0, max_lag=24,
                               residuals=None, sigma_eps_ref=None):
    """
    Compute all goodness-of-fit diagnostics for a contiguous window.

    Steps
    -----
    1. One-step residuals:  r[n] = x[n+1] - Phi @ x[n]  (demeaned)
       If ``residuals`` is provided (e.g. pre-computed VAR(p) residuals),
       they are used directly and step 1 is skipped.
    2. R²  per node: 1 - var(residuals) / var(target x[1:])
    3. Ljung-Box test (univariate residual autocorrelation, per node)
    4. Hosking multivariate portmanteau test (joint cross-covariance test)
    5. Jarque-Bera test (residual normality per node)
    6. ADF on residuals (checks residuals are stationary / no unit root)
    7. Innovation covariance error: ||Σ_ε^emp - Σ_ε^model||_F / ||Σ_ε^model||_F
       ``sigma_eps_ref`` overrides the model prediction V_inf - Phi V_inf Phiᵀ.
       Pass the fitted Sigma_eps from estimate_var_parameters for VAR(p).
    8. Stationary covariance error: ||V_inf - C0_emp||_F / ||C0_emp||_F
    9. Lyapunov residual (||Γ V + V Γᵀ - Q||_F / ||Q||_F)
    10. Residual ACF matrix

    Returns dict with all results.
    """
    T, d  = data.shape
    if residuals is None:
        residuals, x_dm = compute_residuals(data, Phi)
    else:
        x_dm = data - data.mean(axis=0)
    T_res = len(residuals)   # T-1 for VAR(1); T-p for VAR(p>1)

    # Empirical zero-lag covariance (moment estimate)
    C0_emp = (x_dm.T @ x_dm) / T

    # 2. R² per node  (x_target aligns with residuals regardless of VAR order)
    x_target  = x_dm[-T_res:]
    r_squared = np.zeros(d)
    for i in range(d):
        var_res  = np.var(residuals[:, i])
        var_data = np.var(x_target[:, i])
        if var_data < 1e-12:
            r_squared[i] = 0.0
        else:
            r_sq = 1.0 - var_res / var_data
            r_squared[i] = max(r_sq, 0.0)
            if r_sq < 0:
                warnings.warn(f"R² < 0 for {node_names[i]} ({r_sq:.4f}): "
                              "model predicts worse than zero-mean baseline.")

    # 3. Ljung-Box (univariate, per node)
    n_lags_lb = min(12, (T - 1) // 5)
    lb = ljung_box_test(residuals, n_lags=n_lags_lb)

    # 4. Hosking multivariate portmanteau
    hosking = hosking_portmanteau_test(residuals, n_lags=n_lags_lb)

    # 5. Jarque-Bera
    jb = []
    for i in range(d):
        stat, p = scipy_stats.jarque_bera(residuals[:, i])
        jb.append({'jb_stat': float(stat), 'p_value': float(p)})

    # 6. ADF on residuals (tests that model errors have no unit root)
    adf = []
    for i in range(d):
        if HAS_STATSMODELS:
            try:
                r = adfuller(residuals[:, i], autolag='AIC')
                adf.append({'adf_stat': float(r[0]), 'p_value': float(r[1])})
            except Exception:
                adf.append({'adf_stat': np.nan, 'p_value': np.nan})
        else:
            adf.append({'adf_stat': np.nan, 'p_value': np.nan})

    # 7. Innovation covariance error: compare empirical Σ_ε with model Σ_ε
    #    sigma_eps_ref (if given) replaces the model prediction; use it to pass
    #    the fitted Sigma_eps from estimate_var_parameters for VAR(p) residuals.
    Sigma_eps_emp   = (residuals.T @ residuals) / T_res
    Sigma_eps_model = (sigma_eps_ref if sigma_eps_ref is not None
                       else V_inf - Phi @ V_inf @ Phi.T)
    sigma_norm      = norm(Sigma_eps_model, 'fro')
    Q_rel_error     = (norm(Sigma_eps_emp - Sigma_eps_model, 'fro') / sigma_norm
                       if sigma_norm > 1e-12 else np.nan)

    # 8. Stationary covariance error: compare V_inf (model) with C0_emp
    c0_norm     = norm(C0_emp, 'fro')
    V_rel_error = (norm(V_inf - C0_emp, 'fro') / c0_norm
                   if c0_norm > 1e-12 else np.nan)

    # 9. Lyapunov residual (numerical self-consistency, should be ~0)
    lyap     = Gamma @ V_inf + V_inf @ Gamma.T - Q
    Q_norm   = norm(Q, 'fro')
    lyap_res = norm(lyap, 'fro') / Q_norm if Q_norm > 1e-12 else np.nan

    # 10. Residual ACF
    acf_matrix = compute_residual_acf(residuals, min(max_lag, (T - 1) // 3))

    r2_dict = {node_names[i]: round(float(r_squared[i]), 3) for i in range(d)}
    print(f"  R² per node     : {r2_dict}")
    print(f"  Q_rel_error     : {Q_rel_error:.4f}")
    print(f"  V_rel_error     : {V_rel_error:.4f}")
    print(f"  Lyapunov residual: {lyap_res:.2e}")

    return {
        'residuals':          residuals,
        'r_squared':          r_squared,
        'ljung_box':          lb,
        'hosking':            hosking,
        'jarque_bera':        jb,
        'adf':                adf,
        'Sigma_eps_emp':      Sigma_eps_emp,
        'Sigma_eps_model':    Sigma_eps_model,
        'Q_rel_error':        Q_rel_error,
        'V_rel_error':        V_rel_error,
        'lyapunov_residual':  lyap_res,
        'residual_acf':       acf_matrix,
        'node_names':         node_names,
    }

