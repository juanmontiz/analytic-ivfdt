#!/usr/bin/env python3
"""
3_ou_parameters_fitting.py — Step 3: OU (Linear Langevin) Parameter Estimation


Fits a multivariate Ornstein-Uhlenbeck process to the processed time series:

    dx/dt = -Γ x + η(t),    ⟨η(t) η(s)ᵀ⟩ = Q δ(t-s)

Five estimation methods are provided, all returning (Γ, Q, V_∞, Φ):
  'yule-walker'  — method of moments (fastest, default)
  'mle'          — conditional MLE via discrete Lyapunov for V_∞
  'lse'          — OLS with degrees-of-freedom correction
  'em'           — Kalman filter + RTS smoother EM algorithm
  'robust'       — self-weighted estimator (down-weights outliers)

VAR(p) extension (companion-embedding approach):
  select_var_order                — AIC/BIC lag-order selection
  estimate_var_parameters         — fit VAR(p) and build companion OU system

Functions
---------
estimate_ou_parameters          — public dispatcher (all five methods)
compare_estimation_methods      — compare all methods on the same dataset
select_var_order                — AIC/BIC order selection for VAR(p)
estimate_var_parameters         — VAR(p) fit → companion (Γ, Q, V_∞, Φ)
refine_ou_gamma_gradient_descent — joint L-BFGS-B optimisation of Gamma and Q
refine_ou_gamma_multistart       — multi-start wrapper for the optimisation

Internal helpers (prefix _):
  _ou_phi_to_gamma, _ou_check_phi, _ou_q_psd, _psd_project,
  _v_from_discrete_lyapunov, _build_var_design_matrix,
  _estimate_ou_yw, _estimate_ou_mle, _estimate_ou_lse,
  _estimate_ou_em, _estimate_ou_robust,
  _ou_normalize_lag_cov,
  _ou_gd_predict, _ou_gd_loss_terms, _ou_project_gamma_stable
"""

import numpy as np
import warnings
import pandas as pd
from scipy.linalg import (logm, solve_discrete_lyapunov, solve_continuous_lyapunov,
                           expm, expm_frechet, eigh, inv, norm)
from scipy.linalg import eigvals
from scipy.optimize import minimize


# =============================================================================
# 3A. Shared numerical utilities
# =============================================================================

def _ou_phi_to_gamma(Phi, dt):
    """Recover continuous-time Γ from discrete Φ via matrix logarithm."""
    Phi_clean = np.real(Phi)
    try:
        Gamma = -np.real(logm(Phi_clean)) / dt
    except Exception as e:
        warnings.warn(f"logm failed: {e}. Using (I - Phi)/dt fallback.")
        Gamma = (np.eye(len(Phi)) - Phi_clean) / dt
    return Gamma


def _ou_check_phi(Phi, verbose=False):
    """Warn if Φ has unit-circle eigenvalues (non-stationarity signal)."""
    phi_eigs = eigvals(Phi)
    if verbose:
        print(f"  Phi |eigenvalues|: {np.sort(np.abs(phi_eigs))[::-1]}")
    if np.any(np.abs(phi_eigs) >= 1.0):
        warnings.warn("Some Phi eigenvalues have |lambda| >= 1 — "
                      "system may be non-stationary.")
    return phi_eigs


def _ou_q_psd(Gamma, V_inf, label=''):
    """Compute Q = Γ V + V Γᵀ and project to PSD if needed."""
    Q = Gamma @ V_inf + V_inf @ Gamma.T
    Q = 0.5 * (Q + Q.T)
    q_eigs = eigvals(Q)
    if np.any(np.real(q_eigs) < 0):
        msg = "Q has negative eigenvalues — projecting to PSD."
        if label:
            msg = f"[{label}] " + msg
        warnings.warn(msg)
        ev, evec = eigh(Q)
        ev = np.maximum(ev, 1e-10)
        Q  = evec @ np.diag(ev) @ evec.T
    return Q


def _psd_project(M):
    """Symmetrise M and clip negative eigenvalues to 1e-12."""
    M = 0.5 * (M + M.T)
    ev, evec = eigh(M)
    ev = np.maximum(ev, 1e-12)
    return evec @ np.diag(ev) @ evec.T


def _v_from_discrete_lyapunov(Phi, Sigma_eps):
    """
    Solve the discrete Lyapunov equation for the stationary covariance:
        V_inf = Phi @ V_inf @ Phi^T + Sigma_eps
    Uses scipy.linalg.solve_discrete_lyapunov.
    """
    Sigma_eps = _psd_project(Sigma_eps)
    V_inf = solve_discrete_lyapunov(Phi, Sigma_eps)
    return 0.5 * (V_inf + V_inf.T)


# =============================================================================
# 3B. Individual estimators (private)
# =============================================================================

def _estimate_ou_yw(x, T, d, dt, verbose=False):
    """
    Yule-Walker estimator (method of moments).

    V_inf is set equal to the empirical zero-lag covariance C0.
    This is the classical moment-matching approach.
    """
    C0  = (x[:-1].T @ x[:-1]) / (T - 1)
    C1  = (x[1:].T  @ x[:-1]) / (T - 1)
    Phi = C1 @ inv(C0)
    _ou_check_phi(Phi, verbose)
    Gamma = _ou_phi_to_gamma(Phi, dt)
    if verbose:
        print(f"  [YW] Gamma Re(eigs): {np.sort(np.real(eigvals(Gamma)))}")
    V_inf = C0
    Q     = _ou_q_psd(Gamma, V_inf)
    return Gamma, Q, V_inf, Phi


def _estimate_ou_mle(x, T, d, dt, verbose=False):
    """
    Conditional Maximum Likelihood Estimator.

    For the Gaussian multivariate OU observed at discrete times, the profile
    conditional MLE has the same Phi as OLS/YW, but V_inf is recovered from
    the residual noise covariance via the discrete Lyapunov equation rather
    than being set to the empirical C0:

        x_{t+1} | x_t ~ N(Phi x_t, Sigma_eps)
        Sigma_eps_hat = (1 / (T-1)) * sum_t  r_t r_t^T      (MLE variance)
        V_inf  = solve  V - Phi V Phi^T = Sigma_eps_hat      (discrete Lyapunov)
        Q      = Gamma V_inf + V_inf Gamma^T                  (continuous Lyapunov)

    This consistently estimates V_inf even when the empirical C0 differs from
    the true stationary covariance due to finite-sample drift.
    """
    C0  = (x[:-1].T @ x[:-1]) / (T - 1)
    C1  = (x[1:].T  @ x[:-1]) / (T - 1)
    Phi = C1 @ inv(C0)
    _ou_check_phi(Phi, verbose)
    Gamma = _ou_phi_to_gamma(Phi, dt)

    residuals = x[1:] - (Phi @ x[:-1].T).T
    Sigma_eps = (residuals.T @ residuals) / (T - 1)

    V_inf = _v_from_discrete_lyapunov(Phi, Sigma_eps)
    Q     = _ou_q_psd(Gamma, V_inf, 'MLE')
    return Gamma, Q, V_inf, Phi


def _estimate_ou_lse(x, T, d, dt, verbose=False):
    """
    Least Squares Estimator with degrees-of-freedom correction.

    Fits the Euler-Maruyama discretisation  x_{t+1} = Phi x_t + eps_t  by
    OLS with an unbiased noise-covariance estimate:

        Sigma_eps_hat = (1 / (T - 1 - d)) * sum_t r_t r_t^T    (DOF-corrected)
        V_inf = solve  V - Phi V Phi^T = Sigma_eps_hat
        Q     = Gamma V_inf + V_inf Gamma^T

    The degrees-of-freedom correction improves Q estimates in short windows
    (T close to d), where the MLE's (T-1) denominator under-estimates noise.
    """
    C0  = (x[:-1].T @ x[:-1]) / (T - 1)
    C1  = (x[1:].T  @ x[:-1]) / (T - 1)
    Phi = C1 @ inv(C0)
    _ou_check_phi(Phi, verbose)
    Gamma = _ou_phi_to_gamma(Phi, dt)

    residuals = x[1:] - (Phi @ x[:-1].T).T
    dof       = max(T - 1 - d, 1)
    Sigma_eps = (residuals.T @ residuals) / dof

    V_inf = _v_from_discrete_lyapunov(Phi, Sigma_eps)
    Q     = _ou_q_psd(Gamma, V_inf, 'LSE')
    return Gamma, Q, V_inf, Phi


def _estimate_ou_em(x, T, d, dt, n_iter=100, tol=1e-6,
                    obs_noise_frac=1e-3, verbose=False):
    """
    EM algorithm with Kalman forward pass + Rauch-Tung-Striebel backward smoother.

    State-space model:
        z_{t+1} = Phi z_t + w_t,   w_t ~ N(0, Sigma_w)    [state dynamics]
        x_t     = z_t   + v_t,     v_t ~ N(0, R)           [observation]

    R = obs_noise_frac * mean_var * I  adds a small regularising observation
    noise.  As obs_noise_frac -> 0 the EM converges to the conditional MLE; a
    small positive value (default 1e-3) regularises ill-conditioned windows.

    E-step  : Kalman filter + RTS smoother → smoothed sufficient statistics
    M-step  : closed-form updates for Phi and Sigma_w
    Converges when ||Phi_new - Phi_old||_F / ||Phi_old||_F < tol.
    """
    # Observation noise (regularisation)
    R = obs_noise_frac * np.var(x, axis=0).mean() * np.eye(d)

    # Initialise from OLS (same as MLE start)
    C0  = (x[:-1].T @ x[:-1]) / (T - 1)
    C1  = (x[1:].T  @ x[:-1]) / (T - 1)
    Phi = np.real(C1 @ inv(C0))

    resid   = x[1:] - (Phi @ x[:-1].T).T
    Sigma_w = _psd_project((resid.T @ resid) / (T - 1))

    I_d = np.eye(d)

    for iteration in range(n_iter):
        Phi_old = Phi.copy()

        # ── E-step: Kalman forward filter ──────────────────────────────────
        mu_f = np.zeros((T, d))
        P_f  = np.zeros((T, d, d))
        mu_f[0] = x[0]
        P_f[0]  = R.copy()

        for t in range(T - 1):
            mu_pred = Phi @ mu_f[t]
            P_pred  = Phi @ P_f[t] @ Phi.T + Sigma_w

            S = P_pred + R
            try:
                K = P_pred @ inv(S)
            except np.linalg.LinAlgError:
                K = P_pred @ np.linalg.pinv(S)
            innov       = x[t + 1] - mu_pred
            mu_f[t + 1] = mu_pred + K @ innov
            P_f[t + 1]  = (I_d - K) @ P_pred

        # ── E-step: RTS backward smoother ──────────────────────────────────
        mu_s    = np.zeros((T, d))
        P_s     = np.zeros((T, d, d))
        P_cross = np.zeros((T - 1, d, d))   # E[z_{t+1} z_t^T | x_{0:T-1}]

        mu_s[-1] = mu_f[-1]
        P_s[-1]  = P_f[-1]

        for t in range(T - 2, -1, -1):
            P_pred = Phi @ P_f[t] @ Phi.T + Sigma_w
            try:
                G = P_f[t] @ Phi.T @ inv(P_pred)
            except np.linalg.LinAlgError:
                G = P_f[t] @ Phi.T @ np.linalg.pinv(P_pred)

            mu_s[t] = mu_f[t] + G @ (mu_s[t + 1] - Phi @ mu_f[t])
            P_s[t]  = P_f[t] + G @ (P_s[t + 1] - P_pred) @ G.T

            P_cross[t] = P_s[t + 1] @ G.T + np.outer(mu_s[t + 1], mu_s[t])

        # ── M-step: update Phi and Sigma_w ─────────────────────────────────
        S_zt_zt   = sum(P_s[t]     + np.outer(mu_s[t],     mu_s[t])
                        for t in range(T - 1))
        S_zt1_zt  = sum(P_cross[t] for t in range(T - 1))
        S_zt1_zt1 = sum(P_s[t + 1] + np.outer(mu_s[t + 1], mu_s[t + 1])
                        for t in range(T - 1))

        try:
            Phi = S_zt1_zt @ inv(S_zt_zt)
        except np.linalg.LinAlgError:
            Phi = S_zt1_zt @ np.linalg.pinv(S_zt_zt)

        Sigma_w = _psd_project(
            (S_zt1_zt1 - Phi @ S_zt1_zt.T) / (T - 1))

        delta = (norm(Phi - Phi_old, 'fro')
                 / (norm(Phi_old, 'fro') + 1e-12))
        if verbose and iteration % 10 == 0:
            print(f"    EM iter {iteration:3d}  delta_Phi={delta:.2e}")
        if delta < tol:
            if verbose:
                print(f"    EM converged at iteration {iteration}.")
            break

    _ou_check_phi(Phi, verbose)
    Gamma = _ou_phi_to_gamma(Phi, dt)
    V_inf = _v_from_discrete_lyapunov(Phi, Sigma_w)
    Q     = _ou_q_psd(Gamma, V_inf, 'EM')
    return Gamma, Q, V_inf, Phi


def _estimate_ou_robust(x, T, d, dt, bandwidth=None, verbose=False):
    """
    Self-weighted robust estimator for the multivariate OU process.

    Inspired by self-weighting (Ling, 2005, JRSS B 67:381-393): each
    lag-1 pair (x_t, x_{t+1}) is down-weighted by

        w_t = 1 / (1 + ||x_t||^2 / h^2)

    where h = median(||x_t||) by default.  Large observations receive lower
    weight, making Phi robust to outliers and heavy-tailed innovations.

    Phi_robust = (sum_t w_t x_{t+1} x_t^T) @ inv(sum_t w_t x_t x_t^T)
    Sigma_eps  = weighted residual covariance
    V_inf      = solve  V - Phi V Phi^T = Sigma_eps
    Q          = Gamma V_inf + V_inf Gamma^T
    """
    x0 = x[:-1]
    x1 = x[1:]

    norms_sq = np.sum(x0 ** 2, axis=1)
    if bandwidth is None:
        med = np.median(norms_sq)
        h2  = med if med > 0 else 1.0
    else:
        h2 = bandwidth ** 2

    w = 1.0 / (1.0 + norms_sq / h2)

    xw   = x0 * w[:, None]
    S_00 = xw.T @ x0
    S_10 = (x1 * w[:, None]).T @ x0

    try:
        Phi = S_10 @ inv(S_00)
    except np.linalg.LinAlgError:
        Phi = S_10 @ np.linalg.pinv(S_00)

    _ou_check_phi(Phi, verbose)
    Gamma = _ou_phi_to_gamma(Phi, dt)

    residuals = x1 - (Phi @ x0.T).T
    w_sum     = w.sum()
    Sigma_eps = (residuals * w[:, None]).T @ residuals / w_sum

    V_inf = _v_from_discrete_lyapunov(Phi, Sigma_eps)
    Q     = _ou_q_psd(Gamma, V_inf, 'Robust')
    return Gamma, Q, V_inf, Phi


# =============================================================================
# 3C. Public dispatcher
# =============================================================================

def estimate_ou_parameters(data, dt=1.0, method='yule-walker',
                            verbose=False, **kwargs):
    """
    Estimate continuous-time OU parameters (Γ, Q, V_∞, Φ) from a
    multivariate time series.

    Parameters
    ----------
    data   : (T, d) array — raw (un-demeaned) observations
    dt     : float — sampling interval (default 1 month)
    method : str — one of:

        'yule-walker'  (default)
            Moment-matching: C0, C1 → Phi = C1 C0^{-1},
            V_inf = C0, Q from continuous Lyapunov.
            Fast, unbiased for stationary series.

        'mle'
            Conditional MLE (Gaussian): same Phi as YW, but V_inf solved
            from the discrete Lyapunov equation using residual noise
            covariance.  More consistent than YW when finite-sample C0
            deviates from the true stationary covariance.

        'lse'
            Ordinary Least Squares with degrees-of-freedom correction
            (denominator T-1-d instead of T-1 for Sigma_eps).
            Reduces bias in Q for short windows (T ≈ d).

        'em'
            EM algorithm with Kalman forward filter and RTS backward
            smoother.  Adds small observation noise R = obs_noise_frac *
            var(x) * I for regularisation.
            kwargs: n_iter (default 100), tol (1e-6), obs_noise_frac (1e-3).

        'robust'
            Self-weighted estimator: down-weights observations with large
            ||x_t|| to reduce the influence of outliers / heavy tails.
            kwargs: bandwidth (default = median ||x_t||).

    Returns
    -------
    Gamma, Q, V_inf, Phi  — all (d, d) float64 ndarrays
    """
    T, d = data.shape
    x    = data - data.mean(axis=0)

    if method in ('yule-walker', 'yw'):
        return _estimate_ou_yw(x, T, d, dt, verbose)
    elif method == 'mle':
        return _estimate_ou_mle(x, T, d, dt, verbose)
    elif method == 'lse':
        return _estimate_ou_lse(x, T, d, dt, verbose)
    elif method == 'em':
        return _estimate_ou_em(
            x, T, d, dt,
            n_iter         = kwargs.get('n_iter',         100),
            tol            = kwargs.get('tol',            1e-6),
            obs_noise_frac = kwargs.get('obs_noise_frac', 1e-3),
            verbose        = verbose)
    elif method == 'robust':
        return _estimate_ou_robust(
            x, T, d, dt,
            bandwidth = kwargs.get('bandwidth', None),
            verbose   = verbose)
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            "Choose: 'yule-walker', 'mle', 'lse', 'em', 'robust'.")


# =============================================================================
# 3D. VAR(p) companion embedding
# =============================================================================

def _build_var_design_matrix(x, p):
    """
    Stack lagged predictors for a VAR(p) OLS regression.

    For t = p, ..., T-1 the model is x_t = Φ_1 x_{t-1} + ... + Φ_p x_{t-p} + ε_t.

    Returns
    -------
    Y : (T-p, d)  — responses  x_t
    Z : (T-p, pd) — predictors [x_{t-1}, ..., x_{t-p}] stacked column-wise
    """
    T, d = x.shape
    Y = x[p:]
    Z = np.hstack([x[p - k - 1: T - k - 1] for k in range(p)])
    return Y, Z

def estimate_var_parameters(data, p, dt=1.0, verbose=False):
    """
    Fit a VAR(p) and return OU parameters via moment-matched recovery.

    The companion stationary covariance V_comp is solved from the discrete
    Lyapunov equation.  Its top-left d×d block is the VAR(p)-implied lag-0
    covariance C₀ = V_comp[:d, :d]; the block shifted by d columns is the
    implied lag-1 covariance C₁ = V_comp[:d, d:2d].  A Yule-Walker step

        Φ_eff = C₁ @ inv(C₀)
        Γ_eff = -logm(Φ_eff) / Δt

    then recovers a *valid* d-dimensional drift matrix.  Because C₀ and C₁
    inherit the multi-lag structure of the VAR(p), Γ_eff captures dynamics
    beyond lag-1 while remaining a proper OU drift (all Re(λ) > 0).

    Parameters
    ----------
    data    : (T, d) array — raw (un-demeaned) observations
    p       : int — VAR order (use select_var_order to choose)
    dt      : float — sampling interval
    verbose : bool

    Returns
    -------
    result : dict with keys
        'Phi_list'  : list of p (d, d) coefficient matrices Φ_1 … Φ_p
        'Sigma_eps' : (d, d) residual noise covariance of the VAR
        'Phi_comp'  : (pd, pd) companion transition matrix
        'Gamma_comp': (pd, pd) companion drift matrix
        'Q_comp'    : (pd, pd) companion diffusion matrix
        'V_comp'    : (pd, pd) companion stationary covariance
        'Gamma'     : (d, d) drift matrix (moment-matched)
        'Q'         : (d, d) diffusion matrix
        'V_inf'     : (d, d) stationary covariance (= C₀)
        'Phi'       : (d, d) discrete transition matrix exp(-Γ Δt)
        'residuals' : (T-p, d) OLS residuals
        'r_squared' : (d,) per-node R² of the VAR fit
        'p'         : p
        'd_orig'    : d
    """
    T, d  = data.shape
    x     = data - data.mean(axis=0)
    pd_   = p * d

    # ── 1. OLS ────────────────────────────────────────────────────────────────
    Y, Z = _build_var_design_matrix(x, p)
    T_p  = len(Y)
    try:
        B = np.linalg.solve(Z.T @ Z, Z.T @ Y)      # (pd, d)
    except np.linalg.LinAlgError:
        B = np.linalg.lstsq(Z, Y, rcond=None)[0]

    Phi_list  = [B[k * d:(k + 1) * d, :].T for k in range(p)]   # each (d,d)
    residuals = Y - Z @ B                                          # (T-p, d)
    dof       = max(T_p - p * d, 1)
    Sigma_eps = _psd_project((residuals.T @ residuals) / dof)

    # ── 2. Companion transition matrix ────────────────────────────────────────
    Phi_comp = np.zeros((pd_, pd_))
    for k in range(p):
        Phi_comp[:d, k * d:(k + 1) * d] = Phi_list[k]
    for k in range(1, p):
        Phi_comp[k * d:(k + 1) * d, (k - 1) * d: k * d] = np.eye(d)

    eigs_phi    = eigvals(Phi_comp)
    max_abs_eig = float(np.max(np.abs(eigs_phi)))
    if max_abs_eig >= 1.0:
        # Shrink all eigenvalues proportionally so the largest lands at 0.999.
        # This is necessary before the discrete Lyapunov solve: if |λ| ≥ 1 the
        # equation V = Φ V Φᵀ + Σ has no unique solution and V_comp will be
        # inaccurate, propagating through to a corrupted moment-matched Γ.
        shrink   = 0.999 / max_abs_eig
        print(f"  [VAR({p})] Near-unit-root companion (max|λ|={max_abs_eig:.6f}); "
              f"deflating Phi_comp by {shrink:.6f} before Lyapunov solve.")
        if verbose:
            print(f"  VAR({p}) companion |eigs| (raw OLS): "
                  f"{np.round(np.sort(np.abs(eigs_phi))[::-1][:min(6, pd_)], 6)}")
        Phi_comp = Phi_comp * shrink
        eigs_phi = eigvals(Phi_comp)   # recompute after deflation
    if verbose:
        print(f"  VAR({p}) companion |eigs|: "
              f"{np.round(np.sort(np.abs(eigs_phi))[::-1][:min(6, pd_)], 6)}")

    # ── 3. Continuous drift: Γ_comp = -logm(Φ_comp)/dt ──────────────────────
    Gamma_comp = _ou_phi_to_gamma(Phi_comp, dt)
    if verbose:
        gc_re = np.sort(np.real(eigvals(Gamma_comp)))[::-1]
        print(f"  Gamma_comp Re(eigs): {np.round(gc_re[:min(6, pd_)], 4)}")

    # ── 4. Companion noise matrix (noise only in top-left block) ─────────────
    # Sigma_eps is already PSD-projected; do NOT call _psd_project on the full
    # companion matrix — that would smear noise into the zero (lag-shift) blocks.
    Sigma_comp = np.zeros((pd_, pd_))
    Sigma_comp[:d, :d] = Sigma_eps

    # ── 5. Stationary covariance (discrete Lyapunov on companion) ────────────
    V_comp = _v_from_discrete_lyapunov(Phi_comp, Sigma_comp)

    # ── 6. Continuous noise covariance Q_comp ────────────────────────────────
    Q_comp = Gamma_comp @ V_comp + V_comp @ Gamma_comp.T
    Q_comp = 0.5 * (Q_comp + Q_comp.T)
    ev, evec = eigh(Q_comp)
    if np.any(ev < 0):
        ev     = np.maximum(ev, 1e-10)
        Q_comp = evec @ np.diag(ev) @ evec.T

    # ── 7. Moment-matched recovery (Yule-Walker on VAR(p)-implied C₀, C₁) ───
    C0   = V_comp[:d, :d]
    C1   = V_comp[:d, d:2 * d]
    Phi  = C1 @ inv(C0)
    Gamma = _ou_phi_to_gamma(Phi, dt)
    # Safety: project to stability so downstream GD always starts from a valid seed.
    # (Negative Re-eigenvalues can still occur from matrix-log numerics even after
    # Phi_comp shrinkage, especially for near-unit-root VAR fits.)
    Gamma = _ou_project_gamma_stable(Gamma)
    V_inf = C0
    Q     = _ou_q_psd(Gamma, V_inf, label=f'VAR({p})')

    # ── 8. Per-node R² ───────────────────────────────────────────────────────
    r2 = np.zeros(d)
    for i in range(d):
        var_res  = np.var(residuals[:, i])
        var_data = np.var(x[p:, i])
        r2[i] = 1.0 - var_res / var_data if var_data > 1e-12 else 0.0

    if verbose:
        print(f"  Gamma Re(eigs): {np.sort(np.real(eigvals(Gamma)))}")
        print(f"  Stable (all Re>0): {np.all(np.real(eigvals(Gamma)) > 0)}")
        print(f"  R² per node: {[round(float(v), 3) for v in r2]}")
        print(f"  Mean R²: {r2.mean():.4f}")

    return {
        'Phi_list':  Phi_list,
        'Sigma_eps': Sigma_eps,
        'Phi_comp':  Phi_comp,
        'Gamma_comp': Gamma_comp,
        'Q_comp':    Q_comp,
        'V_comp':    V_comp,
        'Gamma':     Gamma,
        'Q':         Q,
        'V_inf':     V_inf,
        'Phi':       Phi,
        'residuals': residuals,
        'r_squared': r2,
        'p':         p,
        'd_orig':    d,
    }

# =============================================================================
# 3F. Joint optimisation of Gamma and Q (OU effective connectivity)
# =============================================================================
#
# Analogous to the Hopf effective-connectivity fitting in
# z_Ceff_fitting_LinHopf/hopf_linfit_Ceff_sigma_v5.py:
#   * Hopf: iteratively updates the coupling matrix C to match empirical FC
#           and lagged correlation, using the Lyapunov-solved V_inf analytically.
#   * Here: jointly optimises the OU drift matrix Gamma and noise covariance Q
#           so that the analytical stationary statistics match the empirical ones.
#
# The optimisation uses scipy.optimize.minimize (L-BFGS-B) with Gamma as the
# sole free parameter; Q is held fixed at the value supplied by the caller.
#
# The algorithm is most useful when Gamma carries structural constraints (via
# support_mask), or when tau_lag > 1 adds a lag-2+ constraint beyond Yule-Walker.


def _ou_normalize_lag_cov(C_lag, V_ref):
    """
    Normalize lag covariance by reference variances.

    C_lag_norm_{ij} = C_lag_{ij} / sqrt(V_ref_{ii} * V_ref_{jj})
    """
    std = np.sqrt(np.maximum(np.diag(V_ref), 0.0))
    denom = np.outer(std, std)
    return np.divide(C_lag, denom, out=np.zeros_like(C_lag), where=denom > 1e-12)


def _ou_gd_predict(Gamma, Q, dt, tau_lags, sigma_outer=None):
    """
    Analytical predictions for a list of lags given current Gamma and Q.

    Solves the continuous Lyapunov equation once to obtain V_inf, then
    computes the predicted lag-tau normalised covariance for each requested lag.

    Parameters
    ----------
    Gamma       : (d, d) drift matrix
    Q           : (d, d) noise covariance (symmetric PSD)
    dt          : float -- sampling interval
    tau_lags    : list of int -- lags in units of dt
    sigma_outer : (d, d) or None -- fixed normalisation denominator
        outer(std_i, std_j) used to compute C_tau_norm = C_tau / sigma_outer.
        When None the model's own V_inf standard deviations are used (legacy;
        scale-invariant).  Pass outer(sqrt(diag(C0_emp))) to make the
        normalisation scale-sensitive and consistent with the empirical side.

    Returns
    -------
    V_inf : (d, d) stationary covariance from Lyapunov solve
    preds : list of (C_tau_raw, C_tau_norm) — one tuple per lag in tau_lags
    """
    Q_sym = 0.5 * (Q + Q.T)
    V_inf = solve_continuous_lyapunov(Gamma, Q_sym)
    V_inf = 0.5 * (V_inf + V_inf.T)

    if sigma_outer is None:
        std = np.sqrt(np.maximum(np.diag(V_inf), 0.0))
        if np.any(std < 1e-12):
            V_inf = _psd_project(V_inf)
            std = np.sqrt(np.maximum(np.diag(V_inf), 0.0))
        so = np.outer(std, std)
    else:
        so = sigma_outer

    preds = []
    for tau in tau_lags:
        Phi_tau    = expm(-Gamma * (tau * dt))
        C_tau      = Phi_tau @ V_inf
        C_tau_norm = np.divide(C_tau, so,
                               out=np.zeros_like(C_tau), where=so > 1e-12)
        preds.append((C_tau, C_tau_norm))

    return V_inf, preds


def _ou_gd_loss_terms(C_norm_emp, C_norm_sim,
                       loss_type, i_upper, j_upper, norm_ref):
    """
    Compute the scalar loss and its gradient w.r.t. C_norm_sim for one lag-tau pair.

    Parameters
    ----------
    C_norm_emp : (d, d) -- empirical normalised lag-tau covariance
    C_norm_sim : (d, d) -- model-predicted normalised lag-tau covariance
    loss_type  : str -- 'mse' | 'mse_norm' | 'pearson'
    i_upper, j_upper : upper-triangle index arrays (k=1, excluding diagonal)
    norm_ref   : float -- normalisation denominator for 'mse_norm'

    Returns
    -------
    loss : float -- scalar loss for this lag
    G    : (d, d) -- gradient ∂loss/∂C_norm_sim
    """
    diff = C_norm_emp - C_norm_sim
    N    = C_norm_emp.shape[0]
    d2   = float(N * N)

    if loss_type == 'mse':
        return float(np.mean(diff ** 2)), -2.0 * diff / d2

    elif loss_type == 'mse_norm':
        return float(np.mean(diff ** 2)) / norm_ref, -2.0 * diff / (d2 * norm_ref)

    elif loss_type == 'pearson':
        n_tri   = len(i_upper)
        e       = C_norm_emp[i_upper, j_upper]
        s       = C_norm_sim[i_upper, j_upper]
        e_c     = e - e.mean()
        s_c     = s - s.mean()
        sigma_e = np.sqrt(np.dot(e_c, e_c) / n_tri) + 1e-12
        sigma_s = np.sqrt(np.dot(s_c, s_c) / n_tri) + 1e-12
        r       = float(np.clip(np.dot(e_c, s_c) / (n_tri * sigma_e * sigma_s),
                                -1.0, 1.0))
        # ∂(1-r)/∂s_j = -(z_e_j - r · z_s_j) / (n_tri · σ_s)
        dL_ds   = -((e_c / sigma_e) - r * (s_c / sigma_s)) / (n_tri * sigma_s)
        G       = np.zeros((N, N))
        G[i_upper, j_upper] = dL_ds
        return 1.0 - r, G

    else:
        raise ValueError(
            f"loss_type must be 'mse', 'mse_norm', or 'pearson'; got '{loss_type}'")


def _ou_project_gamma_stable(Gamma, eps_stab=1e-6):
    """
    Project Gamma to have all Re(eigenvalues) >= eps_stab.

    Adds a scalar shift to the diagonal when the smallest real eigenvalue is too
    small.
    """
    min_re = np.min(np.real(eigvals(Gamma)))
    if min_re < eps_stab:
        Gamma = Gamma + (eps_stab - min_re) * np.eye(Gamma.shape[0])
    return Gamma


def refine_ou_gamma_gradient_descent(data, Gamma_init, Q_init, dt=1.0,
                                      tau_lag1=1, tau_lag2=2,
                                      max_iter=10000,
                                      iter_check=50, loss_type='mse_norm',
                                      support_mask=None, eps_stab=1e-6,
                                      lambda_gamma=0.0,
                                      use_analytical_grad=True,
                                      verbose=False):
    """
    Refine ONLY Gamma by gradient descent, keeping Q fixed at Q_init.

    Model
    -----
    The multivariate OU process is::

        dx/dt = -Gamma x + eta(t),   <eta(t) eta(s)^T> = Q delta(t-s)

    Starting from an initial estimate (Gamma_init, Q_init) -- from Yule-Walker,
    MLE, LSE, or another estimator -- this function adjusts ONLY Gamma so that
    the analytical lag-tau correlation matrices better match the empirical ones.
    Q is held fixed throughout, which preserves the overall signal amplitude.

    Why fix Q?
    ----------
    Q (noise covariance) controls the overall variance of the process via the
    stationary covariance V_inf = Lyapunov(Gamma, Q).  If Q is also optimised,
    the loss can inadvertently inflate or deflate V_inf, breaking the amplitude
    of simulated trajectories and making the parameters inconsistent with the
    empirical zero-lag covariance.  Fixing Q to the value returned by the chosen
    estimator (which already matches the empirical variance) avoids this.

    At each optimiser step:
      1. Apply the support mask and stability projection to the candidate Gamma.
      2. Solve the continuous Lyapunov equation with the fixed Q:
             V_inf = Lyapunov(Gamma, Q_init)
      3. Compute the predicted lag-tau1 and lag-tau2 normalised covariances.
      4. Return the combined loss comparing both to the empirical targets.

    Loss function
    -------------
    ::
        L = w1 * ||C_tau1_norm_emp - C_tau1_norm_sim||^2
          + w2 * ||C_tau2_norm_emp - C_tau2_norm_sim||^2
          + lambda_gamma * ||Gamma - Gamma_init||_F^2

    where both normalised covariances use the fixed empirical denominator::

        C_tauk_norm[i,j] = C_tauk[i,j] / sqrt(C0_emp[i,i] * C0_emp[j,j])

    Loss-type weights:
      'mse'      : w1 = w2 = 1
      'mse_norm' : w1 = 1/||C_tau1_norm_emp||^2,  w2 = 1/||C_tau2_norm_emp||^2
      'pearson'  : w_k = 1 - Pearson-r(triu(C_tauk_norm_emp), triu(C_tauk_norm_sim))

    Why two lags?
    -------------
    For a Yule-Walker seed, lag-1 is trivially near zero at the starting point
    (YW solves Phi = C_tau1 C0^{-1} exactly), so only tau_lag2 provides new
    information.  For MLE/LSE seeds both lags are unconstrained and both
    contribute.  Using two lags ensures convergence is driven by independent
    constraints.

    Analytical gradient (dL/dGamma only)
    -------------------------------------
    When use_analytical_grad=True (default), the gradient is computed
    analytically for all three loss types.  For each lag k,
    _ou_gd_loss_terms returns G_k = ∂loss_k/∂C_norm_sim; dividing by
    sigma_outer_emp gives H_k = ∂loss_k/∂C_tau_k.  For 'pearson':

        ∂(1-r)/∂s_j = -(z_e_j - r·z_s_j) / (n_tri·σ_s)

    where z_e, z_s are z-scores of the upper-triangle entries, n_tri is
    the number of those entries (d*(d-1)/2), and σ_s is the population
    standard deviation of the model upper-triangle values.  Pearson needs
    d >= 3 (at least 2 upper-triangle elements); for d < 3 the loss falls
    back automatically to 'mse_norm' with a warning.

    The chain rule from H_k to dL/dGamma is the same for all loss types:

    1. Frechet derivative of the matrix exponential for the Phi_k paths:
           dL/dGamma|_{Phi_k} = -tau_k dt * expm_frechet(A_k^T, H_k @ V_inf)
       where A_k = -tau_k dt Gamma.

    2. Adjoint Lyapunov equation for the V_inf path (Q fixed):
           dL/dGamma|_{V_inf} = -2 Lambda V_inf
       where Lambda solves  Gamma^T Lambda + Lambda Gamma = dL/dV_inf.

    Parameters
    ----------
    data          : (T, d) array -- raw (un-demeaned) observations
    Gamma_init    : (d, d) -- initial drift matrix
    Q_init        : (d, d) -- noise covariance, kept fixed throughout optimisation
    dt            : float -- sampling interval (default 1)
    tau_lag1      : int -- first lag in units of dt (default 1)
    tau_lag2      : int -- second lag in units of dt (default 2)
    max_iter      : int -- L-BFGS-B maximum iterations (default 10000)
    iter_check    : int -- print progress every this many iterations (default 50)
    loss_type     : str -- 'mse' | 'mse_norm' | 'pearson' (default 'mse_norm')
    support_mask  : (d, d) bool array or None -- True where Gamma entries may change
    eps_stab      : float -- minimum Re(eigenvalue) of Gamma (default 1e-6)
    lambda_gamma  : float -- L2 regularisation on Gamma (default 0; use 0.01–0.1
                    for short windows to prevent over-fitting)
    use_analytical_grad : bool -- exact gradient (default True; all loss types)
    verbose       : bool -- print loss at every iter_check step

    Returns
    -------
    Gamma  : (d, d) refined drift matrix
    Q      : (d, d) = Q_init (unchanged)
    V_inf  : (d, d) stationary covariance Lyapunov(Gamma, Q_init)
    Phi    : (d, d) = exp(-Gamma * dt)
    info   : dict with keys 'loss', 'error_tau1', 'error_tau2'
    """
    T, d = data.shape
    x    = data - data.mean(axis=0)

    # -- Fixed Q and empirical targets ----------------------------------------
    Q_fixed = 0.5 * (Q_init + Q_init.T)

    C0_emp = x.T @ x / (T - 1)

    for tau, name in [(tau_lag1, 'tau_lag1'), (tau_lag2, 'tau_lag2')]:
        if tau >= T - 1:
            raise ValueError(f"{name}={tau} must be < T-1={T-1}.")

    C_tau1_raw      = (x[tau_lag1:].T @ x[:-tau_lag1]) / (T - tau_lag1)
    C_tau1_norm_emp = _ou_normalize_lag_cov(C_tau1_raw, C0_emp)

    C_tau2_raw      = (x[tau_lag2:].T @ x[:-tau_lag2]) / (T - tau_lag2)
    C_tau2_norm_emp = _ou_normalize_lag_cov(C_tau2_raw, C0_emp)

    norm_tau1 = max(float(np.mean(C_tau1_norm_emp ** 2)), 1e-12)
    norm_tau2 = max(float(np.mean(C_tau2_norm_emp ** 2)), 1e-12)
    i_upper, j_upper = np.triu_indices(d, k=1)
    if loss_type == 'pearson' and len(i_upper) < 2:
        warnings.warn(
            f"loss_type='pearson' requires d >= 3 (d={d} gives {len(i_upper)} "
            "upper-triangle element — Pearson correlation needs >= 2 points). "
            "Falling back to 'mse_norm'.", stacklevel=2)
        loss_type = 'mse_norm'

    sigma_diag_emp  = np.sqrt(np.maximum(np.diag(C0_emp), 1e-24))
    sigma_outer_emp = np.outer(sigma_diag_emp, sigma_diag_emp)

    if support_mask is None:
        support_mask = np.ones((d, d), dtype=bool)

    # -- Initial parameter vector: Gamma only --------------------------------
    x0 = Gamma_init.ravel().copy()

    # -- Callback state -------------------------------------------------------
    info = {'loss': [], 'error_tau1': [], 'error_tau2': []}
    iter_count = [0]

    def _gamma_from_params(params):
        Gamma_cur = Gamma_init.copy()
        Gamma_cur[support_mask] = params.reshape(d, d)[support_mask]
        return _ou_project_gamma_stable(Gamma_cur, eps_stab)

    # -- Objective (numerical-gradient fallback) ------------------------------
    def _objective(params):
        Gamma_cur = _gamma_from_params(params)
        try:
            _, preds = _ou_gd_predict(
                Gamma_cur, Q_fixed, dt, [tau_lag1, tau_lag2], sigma_outer_emp)
        except Exception:
            return 1e10
        _, C_tau1_norm_sim = preds[0]
        _, C_tau2_norm_sim = preds[1]
        err1, _ = _ou_gd_loss_terms(
            C_tau1_norm_emp, C_tau1_norm_sim, loss_type, i_upper, j_upper, norm_tau1)
        err2, _ = _ou_gd_loss_terms(
            C_tau2_norm_emp, C_tau2_norm_sim, loss_type, i_upper, j_upper, norm_tau2)
        reg = lambda_gamma * float(np.sum((Gamma_cur - Gamma_init) ** 2)) if lambda_gamma > 0 else 0.0
        return err1 + err2 + reg

    # -- Objective + exact gradient -------------------------------------------
    def _objective_and_grad(params):
        Gamma_cur = _gamma_from_params(params)
        try:
            # ── Forward pass ─────────────────────────────────────────────────
            V_inf = solve_continuous_lyapunov(Gamma_cur, Q_fixed)
            V_inf = 0.5 * (V_inf + V_inf.T)

            A1 = -(tau_lag1 * dt) * Gamma_cur
            A2 = -(tau_lag2 * dt) * Gamma_cur
            Phi1, Phi2 = expm(A1), expm(A2)

            C_tau1 = Phi1 @ V_inf
            C_tau2 = Phi2 @ V_inf
            C_norm1 = C_tau1 / sigma_outer_emp
            C_norm2 = C_tau2 / sigma_outer_emp

            # ── Loss + gradient w.r.t. C_norm ────────────────────────────────
            loss1, G1 = _ou_gd_loss_terms(
                C_tau1_norm_emp, C_norm1, loss_type, i_upper, j_upper, norm_tau1)
            loss2, G2 = _ou_gd_loss_terms(
                C_tau2_norm_emp, C_norm2, loss_type, i_upper, j_upper, norm_tau2)

            reg = lambda_gamma * float(np.sum((Gamma_cur - Gamma_init) ** 2)) if lambda_gamma > 0 else 0.0
            total_loss = loss1 + loss2 + reg

            # ── Backward pass (dL/dGamma only, Q is fixed) ───────────────────
            # sigma_outer_emp is constant → H_k = G_k / sigma_outer_emp
            H1 = G1 / sigma_outer_emp
            H2 = G2 / sigma_outer_emp

            # From V_inf path (Q fixed): dL/dV = sum_k Phi_k^T H_k, then symmetrise
            dL_dV = Phi1.T @ H1 + Phi2.T @ H2
            P     = 0.5 * (dL_dV + dL_dV.T)
            Lambda = solve_continuous_lyapunov(Gamma_cur.T, P)
            Lambda = 0.5 * (Lambda + Lambda.T)
            dL_dGamma = -2.0 * Lambda @ V_inf

            # From Phi_k path (expm Frechet)
            dL_dGamma -= (tau_lag1 * dt) * expm_frechet(A1.T, H1 @ V_inf, compute_expm=False)
            dL_dGamma -= (tau_lag2 * dt) * expm_frechet(A2.T, H2 @ V_inf, compute_expm=False)

            if lambda_gamma > 0:
                dL_dGamma += 2.0 * lambda_gamma * (Gamma_cur - Gamma_init)

            grad = np.zeros((d, d))
            grad[support_mask] = dL_dGamma[support_mask]
            return total_loss, grad.ravel()

        except Exception:
            return 1e10, np.zeros(d * d)

    # -- Callback -------------------------------------------------------------
    def _callback(params):
        iter_count[0] += 1
        it = iter_count[0]
        if verbose and it % iter_check == 0:
            Gamma_cur = _gamma_from_params(params)
            try:
                _, preds = _ou_gd_predict(
                    Gamma_cur, Q_fixed, dt, [tau_lag1, tau_lag2], sigma_outer_emp)
                _, C1s = preds[0]; _, C2s = preds[1]
                err1, _ = _ou_gd_loss_terms(
                    C_tau1_norm_emp, C1s, loss_type, i_upper, j_upper, norm_tau1)
                err2, _ = _ou_gd_loss_terms(
                    C_tau2_norm_emp, C2s, loss_type, i_upper, j_upper, norm_tau2)
                loss_now = err1 + err2
            except Exception:
                loss_now = err1 = err2 = 1e10
            info['loss'].append(loss_now)
            info['error_tau1'].append(err1)
            info['error_tau2'].append(err2)
            print(f"  GD {it:5d}/{max_iter}  loss({loss_type})={loss_now:.6e}"
                  f"  [tau{tau_lag1}={err1:.6e}  tau{tau_lag2}={err2:.6e}]")

    # -- Select gradient mode ------------------------------------------------
    use_grad = use_analytical_grad and (loss_type in ('mse', 'mse_norm', 'pearson'))
    if use_analytical_grad and not use_grad:
        warnings.warn(
            f"Analytical gradient not available for loss_type='{loss_type}'; "
            "falling back to L-BFGS-B finite differences.", stacklevel=2)

    # -- Run optimiser -------------------------------------------------------
    lbfgsb_opts = {'maxiter': max_iter, 'maxfun': max_iter * 20,
                   'ftol': 1e-12, 'gtol': 1e-8}
    if use_grad:
        result = minimize(_objective_and_grad, x0, method='L-BFGS-B',
                          jac=True, callback=_callback, options=lbfgsb_opts)
    else:
        result = minimize(_objective, x0, method='L-BFGS-B',
                          callback=_callback, options=lbfgsb_opts)

    # -- Extract final Gamma -------------------------------------------------
    Gamma = _gamma_from_params(result.x)

    # Fill info if callback never fired (max_iter very small)
    if not info['loss']:
        try:
            _, preds = _ou_gd_predict(Gamma, Q_fixed, dt, [tau_lag1, tau_lag2], sigma_outer_emp)
            _, C1s = preds[0]; _, C2s = preds[1]
            err1, _ = _ou_gd_loss_terms(
                C_tau1_norm_emp, C1s, loss_type, i_upper, j_upper, norm_tau1)
            err2, _ = _ou_gd_loss_terms(
                C_tau2_norm_emp, C2s, loss_type, i_upper, j_upper, norm_tau2)
            info['loss'].append(err1 + err2)
            info['error_tau1'].append(err1)
            info['error_tau2'].append(err2)
        except Exception:
            info['loss'].append(result.fun)
            info['error_tau1'].append(result.fun)
            info['error_tau2'].append(0.0)

    if verbose:
        mode_str = "analytical" if use_grad else "numerical (FD)"
        tag = "converged" if result.success else f"stopped ({result.message})"
        print(f"  GD: {tag} after {result.nit} iter  "
              f"final loss={result.fun:.6e}  [{mode_str} gradient]")

    # -- Return (Gamma refined, Q unchanged, V_inf consistent) ---------------
    Q     = Q_fixed.copy()
    V_inf = solve_continuous_lyapunov(Gamma, Q_fixed)
    V_inf = 0.5 * (V_inf + V_inf.T)
    Phi   = expm(-Gamma * dt)

    return Gamma, Q, V_inf, Phi, info


def refine_ou_gamma_multistart(data, Gamma_init, Q_init, dt=1.0,
                                n_starts=5, perturb_scale=20.0,
                                perturbation='multiplicative',
                                rng_seed=42, loss_type='mse_norm',
                                verbose=False, **kwargs):
    """
    Multi-start wrapper for refine_ou_gamma_gradient_descent.

    Runs the optimiser from n_starts different initialisations and returns the
    result with the lowest final total loss.  Start 0 always uses the unperturbed
    (Gamma_init, Q_init).  Subsequent starts perturb both Gamma and Q.

    Perturbation modes
    ------------------
    'multiplicative' : M_k = M * (1 + perturb_scale/100 * N(0,1))
                       perturb_scale is a percentage std-dev per element.
    'additive'       : M_k = M + scale * N(0,1),
                       scale = perturb_scale * ||M||_F / sqrt(d*d)

    Parameters
    ----------
    data          : (T, d) array -- raw observations
    Gamma_init    : (d, d) -- seed drift matrix
    Q_init        : (d, d) -- seed noise covariance (symmetric PSD)
    dt            : float -- sampling interval
    n_starts      : int -- number of random initialisations (default 5)
    perturb_scale : float -- perturbation magnitude (default 20 -> 20% for multiplicative)
    perturbation  : str -- 'multiplicative' | 'additive'
    rng_seed      : int -- random seed for reproducibility
    loss_type     : str -- loss function forwarded to refine_ou_gamma_gradient_descent
    verbose       : bool -- print per-start summary
    **kwargs      : forwarded to refine_ou_gamma_gradient_descent

    Returns
    -------
    Gamma, Q, V_inf, Phi, info -- result of the best-loss start
    """
    if perturbation not in ('additive', 'multiplicative'):
        raise ValueError(
            f"perturbation must be 'additive' or 'multiplicative'; got '{perturbation}'")

    rng = np.random.default_rng(rng_seed)
    d = Gamma_init.shape[0]

    def _perturb(M):
        if perturbation == 'additive':
            sc = perturb_scale * norm(M, 'fro') / d
            return M + sc * rng.standard_normal(M.shape)
        else:
            return M * (1.0 + (perturb_scale / 100.0) * rng.standard_normal(M.shape))

    best_result = None
    best_loss   = np.inf

    for k in range(n_starts):
        if k == 0:
            Gamma_k = Gamma_init.copy()
            Q_k     = Q_init.copy()
        else:
            Gamma_k = _perturb(Gamma_init)
            Q_k     = _perturb(Q_init)
            Q_k     = _psd_project(Q_k)
        Gamma_k = _ou_project_gamma_stable(Gamma_k)

        print(f"  [Multi-start GD] Run {k + 1}/{n_starts}...")

        result = refine_ou_gamma_gradient_descent(
            data, Gamma_k, Q_k, dt=dt, loss_type=loss_type,
            verbose=verbose, **kwargs)
        final_loss = result[4]['loss'][-1] if result[4]['loss'] else np.inf

        print(f"  [Multi-start GD] Run {k + 1}/{n_starts}: "
              f"final_loss({loss_type}) = {final_loss:.6e}")

        if final_loss < best_loss:
            best_loss   = final_loss
            best_result = result

    print(f"  [Multi-start GD] Best loss({loss_type}) "
          f"across {n_starts} starts: {best_loss:.6e}")

    return best_result


# =============================================================================
# UNUSED — Not wired to any notebook or pipeline
# =============================================================================

def select_var_order(data, dt=1.0, p_max=12, criterion='bic', verbose=True,
                     min_t_over_k=5):
    """
    Select the VAR lag order p by minimising AIC or BIC, subject to T/k ≥
    min_t_over_k to avoid overfitting.

    For each p = 1 … p_max the VAR(p) is estimated by OLS and the
    information criterion is computed as

        AIC(p) = (T-p)·log|Σ_ε(p)| + 2·p·d²
        BIC(p) = (T-p)·log|Σ_ε(p)| + p·d²·log(T-p)

    where Σ_ε(p) is the DOF-corrected residual covariance with denominator
    T - p - p·d.  The order p is further constrained to keep T/k ≥ min_t_over_k,
    where the total parameter count is k = p·d² + d(d+1)/2.

    Parameters
    ----------
    data         : (T, d) array — raw (un-demeaned) observations
    dt           : float — sampling interval (unused here, reserved for future)
    p_max        : int — maximum lag order to test
    criterion    : 'aic' or 'bic'
    verbose      : bool — print comparison table
    min_t_over_k : float — minimum T/k ratio (default 5).  Only p values
                   meeting this threshold are considered as candidates for
                   the best order.  Set to 0 to disable.

    Returns
    -------
    best_p  : int — selected lag order (None if no p meets T/k ≥ min_t_over_k)
    ic_vals : dict {p: float} — information criterion values for all feasible p
    """
    T, d = data.shape
    x    = data - data.mean(axis=0)
    crit = criterion.lower()
    n_cov = d * (d + 1) // 2   # free params in symmetric Σ_ε

    ic_vals = {}
    t_over_k = {}
    for p in range(1, p_max + 1):
        T_p = T - p
        if T_p <= p * d:          # too few observations for this order
            break
        Y, Z = _build_var_design_matrix(x, p)
        try:
            B = np.linalg.solve(Z.T @ Z, Z.T @ Y)
        except np.linalg.LinAlgError:
            B = np.linalg.lstsq(Z, Y, rcond=None)[0]

        resid     = Y - Z @ B
        dof       = max(T_p - p * d, 1)
        Sigma_eps = (resid.T @ resid) / dof
        sign, logdet = np.linalg.slogdet(Sigma_eps)
        if sign <= 0:
            continue

        n_params = p * d * d
        tot_params = n_params + n_cov
        t_over_k[p] = T / tot_params

        if crit == 'aic':
            ic_vals[p] = T_p * logdet + 2 * n_params
        else:
            ic_vals[p] = T_p * logdet + n_params * np.log(T_p)

    if not ic_vals:
        warnings.warn("No valid VAR order found — defaulting to p=1.")
        return 1, {}

    # Best among those meeting T/k constraint
    feasible = {p: v for p, v in ic_vals.items()
                if t_over_k.get(p, 0) >= min_t_over_k}
    best_p = min(feasible, key=feasible.get) if feasible else None
    unconstrained_best = min(ic_vals, key=ic_vals.get)

    if verbose:
        tag = criterion.upper()
        constraint = f"  (T/k ≥ {min_t_over_k})" if min_t_over_k > 0 else ""
        heading = f"\n── VAR order selection ({tag}){constraint} ────────────────"
        if min_t_over_k > 0:
            heading += "\n" + f"  {'p':>4s}  {tag:>12s}  {'p·d²':>6s}  {'T/k':>6s}  {'?':>4s}"
        else:
            heading += "\n" + f"  {'p':>4s}  {tag:>12s}  {'T/k':>6s}"
        print(heading)
        for pp in sorted(ic_vals):
            tok = t_over_k.get(pp, 0)
            ok  = tok >= min_t_over_k
            ok_str = '✅' if ok else '✗'
            flag = ''
            if best_p is not None and pp == best_p:
                flag = '  ◄ best'
            elif pp == unconstrained_best and min_t_over_k > 0:
                flag = '  (BIC min)'
            if min_t_over_k > 0:
                print(f"  {pp:>4d}  {ic_vals[pp]:>12.2f}  {pp * d * d:>6d}"
                      f"  {tok:>6.1f}  {ok_str:>4s}{flag}")
            else:
                print(f"  {pp:>4d}  {ic_vals[pp]:>12.2f}  {tok:>6.1f}{flag}")
        print(f"────────────────────────────────────────────────────────────────")
        if min_t_over_k > 0 and best_p is not None and best_p != unconstrained_best:
            print(f"  Note: unconstrained BIC minimum is p={unconstrained_best}, "
                  f"but T/k={t_over_k[unconstrained_best]:.1f} < {min_t_over_k}.")
        elif min_t_over_k > 0 and best_p is None:
            print(f"  No p meets T/k ≥ {min_t_over_k}.  Consider longer windows.")

    return best_p, ic_vals



# =============================================================================
# 3E. Method comparison
# =============================================================================

def compare_estimation_methods(data, dt=1.0, node_names=None, verbose=True):
    """
    Run all five OU estimators on the same dataset and print a comparison table.

    Reported per method:
      - ||Gamma||_F, ||Q||_F, ||V_inf||_F
      - Q_rel_error  = ||Q_res - Q||_F / ||Q||_F
      - Lyapunov_res = ||Gamma V + V Gamma^T - Q||_F / ||Q||_F
      - R²_mean      (mean one-step prediction R² across nodes)

    Returns a DataFrame with one row per method.
    """
    methods = ['yule-walker', 'mle', 'lse', 'em', 'robust']
    T, d    = data.shape
    if node_names is None:
        node_names = [f'x{i}' for i in range(d)]

    rows = []
    for m in methods:
        try:
            Gamma, Q, V_inf, Phi = estimate_ou_parameters(
                data, dt=dt, method=m, verbose=False)

            x_dm  = data - data.mean(axis=0)
            resid = x_dm[1:] - (Phi @ x_dm[:-1].T).T
            Q_res = (resid.T @ resid) / (T - 1)
            q_rel = norm(Q_res - Q, 'fro') / (norm(Q, 'fro') + 1e-12)
            lyap  = Gamma @ V_inf + V_inf @ Gamma.T - Q
            lyap_r = norm(lyap, 'fro') / (norm(Q, 'fro') + 1e-12)

            r2_vals = []
            for i in range(d):
                var_res  = np.var(resid[:, i])
                var_data = np.var(x_dm[1:, i])
                r2_vals.append(1.0 - var_res / var_data if var_data > 1e-12 else 0.0)

            rows.append({
                'method':      m,
                '||Gamma||_F': norm(Gamma, 'fro'),
                '||Q||_F':     norm(Q,     'fro'),
                '||V_inf||_F': norm(V_inf, 'fro'),
                'Q_rel_err':   q_rel,
                'Lyap_res':    lyap_r,
                'R2_mean':     float(np.mean(r2_vals)),
            })
        except Exception as e:
            rows.append({'method': m, 'error': str(e)})

    df_cmp = pd.DataFrame(rows).set_index('method')
    if verbose:
        print("\n── OU Estimator Comparison ─────────────────────────────────────")
        print(df_cmp.to_string(float_format=lambda v: f"{v:.5f}"))
        print("────────────────────────────────────────────────────────────────")
    return df_cmp

