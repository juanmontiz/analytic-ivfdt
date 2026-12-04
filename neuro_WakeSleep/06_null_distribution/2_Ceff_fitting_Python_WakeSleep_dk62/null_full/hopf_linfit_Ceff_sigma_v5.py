import numpy as np
from scipy import linalg

from hopf_int import hopf_int, corrcoef_from_cov


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def _loss_terms(
    FCemp, FCsim, COVtauemp, COVtausim,
    loss_type, i_upper, j_upper, norm_FC, norm_COVtau,
):
    """
    Returns (errorFC, errorCOVtau, dFC, dCOVtau) for the chosen loss type.

    errorFC / errorCOVtau  — scalar convergence metrics for each term.
    dFC    / dCOVtau       — residual matrices used in the Ceff update step.

    loss_type options
    -----------------
    "mse"       : plain MSE (identical to v4 behaviour).
    "mse_norm"  : MSE divided by mean(empirical²) — dimensionless relative error.
    "pearson"   : 1 − Pearson r of upper-triangle elements; update uses
                  z-scored upper-triangle residuals broadcast symmetrically.
    """
    res_FC = FCemp - FCsim
    res_COVtau = COVtauemp - COVtausim

    if loss_type == "mse":
        errorFC = float(np.mean(res_FC ** 2))
        errorCOVtau = float(np.mean(res_COVtau ** 2))
        dFC = res_FC
        dCOVtau = res_COVtau

    elif loss_type == "mse_norm":
        mse_FC = float(np.mean(res_FC ** 2))
        mse_COVtau = float(np.mean(res_COVtau ** 2))
        errorFC = mse_FC / norm_FC
        errorCOVtau = mse_COVtau / norm_COVtau
        dFC = res_FC / norm_FC
        dCOVtau = res_COVtau / norm_COVtau

    elif loss_type == "pearson":
        N = FCemp.shape[0]

        fc_e = FCemp[i_upper, j_upper]
        fc_s = FCsim[i_upper, j_upper]
        mask_offdiag = ~np.eye(N, dtype=bool)
        cov_e = COVtauemp[mask_offdiag]
        cov_s = COVtausim[mask_offdiag]

        r_FC = float(np.corrcoef(fc_e, fc_s)[0, 1])
        r_COVtau = float(np.corrcoef(cov_e, cov_s)[0, 1])
        # Guard against NaN when one vector has zero variance
        errorFC = 1.0 - (r_FC if np.isfinite(r_FC) else 0.0)
        errorCOVtau = 1.0 - (r_COVtau if np.isfinite(r_COVtau) else 0.0)

        # Update direction: z-scored upper-triangle residuals broadcast symmetrically.
        # This is proportional to the gradient of (1 - r) w.r.t. FCsim near r ≈ 1.
        res_tri = res_FC[i_upper, j_upper]
        std_tri = res_tri.std() + 1e-12
        z_tri = (res_tri - res_tri.mean()) / std_tri
        dFC = np.zeros((N, N))
        dFC[i_upper, j_upper] = z_tri
        dFC[j_upper, i_upper] = z_tri

        res_cov_all = res_COVtau[mask_offdiag]
        std_cov_all = res_cov_all.std() + 1e-12
        dCOVtau = (res_COVtau - res_cov_all.mean()) / std_cov_all
        dCOVtau[~mask_offdiag] = 0.0

    else:
        raise ValueError(f"loss_type must be 'mse', 'mse_norm', or 'pearson'; got '{loss_type}'")

    return errorFC, errorCOVtau, dFC, dCOVtau


# ---------------------------------------------------------------------------
# Core fitting function
# ---------------------------------------------------------------------------

def hopf_linfit_Ceff_sigma(
    tsdata,
    C: np.ndarray,
    NPARCELS: int,
    TR: float,
    f_diff: np.ndarray,
    sigma,
    a_bifurc,
    *,
    Tau: int = 1,
    fit_Ceff: bool = True,
    competitive_coupling: bool = False,
    fit_sigma: bool = False,
    sigma_reset: bool = False,
    epsFC_Ceff: float = 8e-5,
    epsCOVtau_Ceff: float = 3e-5,
    epsFC_sigma: float = 8e-5,
    epsCOVtau_sigma: float = 3e-5,
    MAXiter: int = 10_000,
    error_tol: float = 5e-4,
    Ceff_norm: bool = True,
    maxC: float = 0.2,
    iter_check: int = 100,
    loss_type: str = "mse",
):
    sigma = np.full(NPARCELS, float(sigma)) if np.isscalar(sigma) else np.array(sigma, dtype=float)
    a_vec = np.full(NPARCELS, float(a_bifurc)) if np.isscalar(a_bifurc) else np.array(a_bifurc, dtype=float)

    # Handle both 3D array (NSUB, NPARCELS, T) and list of 2D arrays [(NPARCELS, T), ...]
    if isinstance(tsdata, list):
        NSUB = len(tsdata)
        # Validate each subject's data
        for sub in range(NSUB):
            ts = np.asarray(tsdata[sub], dtype=float)
            if ts.ndim != 2:
                raise ValueError(f"Subject {sub}: expected 2D array (NPARCELS, T), got shape {ts.shape}")
            if ts.shape[0] != NPARCELS:
                raise ValueError(f"Subject {sub}: expected {NPARCELS} parcels, got {ts.shape[0]}")
    else:
        tsdata = np.asarray(tsdata)
        if tsdata.ndim == 2:
            tsdata = tsdata.reshape(1, *tsdata.shape)
        elif tsdata.ndim != 3:
            raise ValueError(f"tsdata must be 3D array or list of 2D arrays, got shape {tsdata.shape}")
        NSUB = tsdata.shape[0]
        if tsdata.shape[1] != NPARCELS:
            raise ValueError(f"Expected {NPARCELS} parcels, got {tsdata.shape[1]}")

    N = NPARCELS

    FCPB = np.zeros((NSUB, N, N))
    COVPB = np.zeros_like(FCPB)
    COVtauPB = np.zeros_like(FCPB)

    for sub in range(NSUB):
        if isinstance(tsdata, list):
            ts = np.asarray(tsdata[sub], dtype=float)
        else:
            ts = np.squeeze(tsdata[sub, :, :])
        ts2 = ts[:, 9:-10]  # match MATLAB: 10:end-10 (1-based) = 9:-10 (0-based)
        tst = ts2.T  # T x N

        COVemp_sub = cov_matrix(tst)
        FCemp_sub = corrcoef_from_cov(COVemp_sub)
        FCPB[sub] = FCemp_sub
        COVPB[sub] = COVemp_sub

        # COVtauemp[i,j] = E[x_i(t+τ)·x_j(t)]: i is the future variable.
        # Matches xcov(x_i, x_j, Tau) at lags==Tau in MATLAB and expm(Aτ)@C0 convention.
        T = tst.shape[0]
        mu = tst.mean(axis=0)
        x_lead = tst[: T - Tau, :] - mu   # x(t)
        y_lag = tst[Tau:, :] - mu          # x(t+τ)
        COVtauemp_sub = (y_lag.T @ x_lead) / T

        std_emp = np.sqrt(np.maximum(np.diag(COVemp_sub), 0.0))
        denom_emp = np.outer(std_emp, std_emp)
        with np.errstate(divide="ignore", invalid="ignore"):
            COVtauemp_sub = np.divide(COVtauemp_sub, denom_emp,
                                      out=np.zeros_like(COVtauemp_sub), where=denom_emp > 0)
        COVtauPB[sub] = COVtauemp_sub

    FCemp = FCPB.mean(axis=0)
    COVemp = COVPB.mean(axis=0)
    COVtauemp = COVtauPB.mean(axis=0)
    COVemp_diag = np.diag(COVemp)

    # Precompute quantities that are fixed throughout the loop.
    antidiag_mask = np.eye(N, dtype=bool)[:, ::-1]
    update_mask = (C > 0) | antidiag_mask
    i_upper, j_upper = np.triu_indices(N, k=1)
    # Empirical norms for mse_norm; FC uses off-diagonal only (diagonal is always 1).
    norm_FC = max(float(np.mean(FCemp[i_upper, j_upper] ** 2)), 1e-15)
    norm_COVtau = max(float(np.mean(COVtauemp ** 2)), 1e-15)

    Ceff_new = C.copy()
    sigma_ini = sigma.copy()
    sigma_new = sigma.copy()
    error_old = 1e5
    error_iter = []
    error_iter_FC = []
    error_iter_COVtau = []

    # State at the last successful convergence check — used for rollback on divergence.
    Ceff_check = Ceff_new.copy()
    sigma_check = sigma_ini.copy()
    FCsim_check = np.zeros((N, N))
    COVtausim_check = np.zeros((N, N))

    for it in range(1, MAXiter + 1):
        try:
            FCsim, COVsim, COVsimtotal, A = hopf_int(Ceff_new, f_diff, sigma_new, a_vec)
        except Exception:
            print(f"Iter {it:4d}/{MAXiter}: system unstable, rolling back to last check.")
            return (Ceff_check, sigma_check, FCemp, FCsim_check,
                    COVtauemp, COVtausim_check,
                    error_iter, error_iter_FC, error_iter_COVtau)

        COVtausim_full = linalg.expm((Tau * TR) * A) @ COVsimtotal
        COVtausim = COVtausim_full[:N, :N]
        std_sim = np.sqrt(np.maximum(np.diag(COVsim), 0.0))
        denom_sim = np.outer(std_sim, std_sim)
        with np.errstate(divide="ignore", invalid="ignore"):
            COVtausim = np.divide(COVtausim, denom_sim,
                                  out=np.zeros_like(COVtausim), where=denom_sim > 0)

        # Plain MSE — always computed; used by sigma update and printed in log.
        errorFC_mse = float(np.mean((FCemp - FCsim) ** 2))
        errorCOVtau_mse = float(np.mean((COVtauemp - COVtausim) ** 2))

        # Loss-type-specific errors and update residuals.
        errorFC, errorCOVtau, dFC, dCOVtau = _loss_terms(
            FCemp, FCsim, COVtauemp, COVtausim,
            loss_type, i_upper, j_upper, norm_FC, norm_COVtau,
        )

        if it % iter_check == 0:
            error_now = errorFC + errorCOVtau
            error_tol_now = (error_old - error_now) / max(error_now, 1e-15)
            error_iter.append(error_now)
            error_iter_FC.append(errorFC)
            error_iter_COVtau.append(errorCOVtau)
            print(
                f"Iter {it:4d}/{MAXiter}, "
                f"loss({loss_type}): {error_now:.7f}  "
                f"[MSE FC: {errorFC_mse:.7f}, MSE COVtau: {errorCOVtau_mse:.7f}], "
                f"tol: {error_tol_now:.7f}"
            )

            if error_old < error_now:
                print(f"Iter {it:4d}/{MAXiter}, error_old < error_now --> EXIT (return last check value)")
                return Ceff_check, sigma_check, FCemp, FCsim_check, COVtauemp, COVtausim_check, error_iter, error_iter_FC, error_iter_COVtau

            if error_tol_now < error_tol:
                print(f"Iter {it:4d}/{MAXiter}, achieved convergence --> EXIT (return present value)")
                return Ceff_new, sigma_new, FCemp, FCsim, COVtauemp, COVtausim, error_iter, error_iter_FC, error_iter_COVtau
            error_old = error_now
            Ceff_check = Ceff_new.copy()
            sigma_check = sigma_new.copy()
            FCsim_check = FCsim.copy()
            COVtausim_check = COVtausim.copy()

        if fit_Ceff:
            delta = epsFC_Ceff * dFC + epsCOVtau_Ceff * dCOVtau
            Ceff_new[update_mask] += delta[update_mask]
            if not competitive_coupling:
                Ceff_new = np.maximum(Ceff_new, 0.0)
            Ceff_new = np.where(np.isfinite(Ceff_new), Ceff_new, 0.0)
            if Ceff_norm:
                maxabs = np.abs(Ceff_new).max()
                if maxabs > 0:
                    Ceff_new = Ceff_new / maxabs * maxC

        if fit_sigma:
            # Sigma update always uses raw MSE residuals (sum of row residuals).
            deltaFC = np.sum(FCemp - FCsim, axis=1)
            deltaCOVtau = np.sum(COVtauemp - COVtausim, axis=1)
            sigma_new -= epsFC_sigma * deltaFC + epsCOVtau_sigma * deltaCOVtau
            neg = sigma_new < 0
            if sigma_reset:
                sigma_new[neg] = sigma_ini[neg]
            else:
                sigma_new[neg] = 0.0
            _, COVsim_tmp, _, _ = hopf_int(Ceff_new, f_diff, sigma_new, a_vec)
            normalization_factor = COVemp_diag.sum() / np.diag(COVsim_tmp).sum()
            sigma_new *= np.sqrt(normalization_factor)

    print(f"Reached max. iterations: {MAXiter}")
    FCsim, COVsim, COVsimtotal, A = hopf_int(Ceff_new, f_diff, sigma_new, a_vec)
    COVtausim_full = linalg.expm((Tau * TR) * A) @ COVsimtotal
    COVtausim = COVtausim_full[:N, :N].copy()
    std_sim = np.sqrt(np.maximum(np.diag(COVsim), 0.0))
    denom_sim = np.outer(std_sim, std_sim)
    with np.errstate(divide="ignore", invalid="ignore"):
        COVtausim = np.divide(COVtausim, denom_sim,
                              out=np.zeros_like(COVtausim), where=denom_sim > 0)
    return Ceff_new, sigma_new, FCemp, FCsim, COVtauemp, COVtausim, error_iter, error_iter_FC, error_iter_COVtau


# ---------------------------------------------------------------------------
# Multi-start wrapper
# ---------------------------------------------------------------------------

def hopf_linfit_multistart(
    tsdata,
    C: np.ndarray,
    NPARCELS: int,
    TR: float,
    f_diff: np.ndarray,
    sigma,
    a_bifurc,
    *,
    n_starts: int = 5,
    perturb_scale: float = 2.0,
    perturbation: str = "multiplicative",
    rng_seed: int = 42,
    loss_type: str = "mse",
    **kwargs,
):
    """
    Runs hopf_linfit_Ceff_sigma from n_starts different initialisations and
    returns the result with the lowest final total loss (measured with loss_type).

    Start 0 always uses C unperturbed (the original seed).
    Starts 1..n_starts-1 perturb C according to `perturbation`:
      - "additive":       C_init = C + noise_scale * N(0,1),
                          noise_scale = perturb_scale * ||C||_F / sqrt(N)
      - "multiplicative": C_init = C * (1 + perturb_scale/100 * N(0,1)),
                          i.e. perturb_scale is a percentage std dev per element
    All values are clamped to >= 0.
    """
    rng = np.random.default_rng(rng_seed)
    N = NPARCELS

    if perturbation not in ("additive", "multiplicative"):
        raise ValueError(f"perturbation must be 'additive' or 'multiplicative', got '{perturbation}'")

    noise_scale = perturb_scale * np.linalg.norm(C, "fro") / np.sqrt(N)
    i_upper, j_upper = np.triu_indices(N, k=1)

    best_result = None
    best_loss = np.inf

    for k in range(n_starts):
        if k == 0:
            C_init = C.copy()
        elif perturbation == "additive":
            C_init = np.maximum(C + noise_scale * rng.standard_normal(C.shape), 0.0)
        else:
            C_init = np.maximum(C * (1 + (perturb_scale / 100) * rng.standard_normal(C.shape)), 0.0)

        print(f"  [Multi-start] Run {k + 1}/{n_starts}...")
        result = hopf_linfit_Ceff_sigma(
            tsdata, C_init, NPARCELS, TR, f_diff, sigma, a_bifurc,
            loss_type=loss_type, **kwargs,
        )

        # Evaluate final loss using the same metric used during optimisation.
        FCemp_r, FCsim_r, COVtauemp_r, COVtausim_r = result[2], result[3], result[4], result[5]
        norm_FC_r = float(np.mean(FCemp_r ** 2))
        norm_COVtau_r = float(np.mean(COVtauemp_r ** 2))
        errorFC_r, errorCOVtau_r, _, _ = _loss_terms(
            FCemp_r, FCsim_r, COVtauemp_r, COVtausim_r,
            loss_type, i_upper, j_upper, norm_FC_r, norm_COVtau_r,
        )
        final_loss = errorFC_r + errorCOVtau_r

        print(f"  [Multi-start] Run {k + 1}/{n_starts}: final_loss({loss_type}) = {final_loss:.7f}")
        if final_loss < best_loss:
            best_loss = final_loss
            best_result = result

    print(f"  [Multi-start] Best loss({loss_type}) across {n_starts} starts: {best_loss:.7f}")
    return best_result


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def cov_matrix(X: np.ndarray) -> np.ndarray:
    T = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / (T - 1)
