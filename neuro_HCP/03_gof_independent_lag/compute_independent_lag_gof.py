"""Independent-lag GoF check for the linearised Hopf/OU fit (HCP, dk62).

The Ceff-fitting pipeline (02_gof_fixed_lag/, and the fit itself in
06_null_distribution/2_Ceff_fitting_Python_HCP_dk62/hopf_linfit_Ceff_sigma_v5.py)
optimises Ceff to match empirical FC (lag 0) and lagged covariance at a single
fitting lag (TAU_FIT, from fdt.config.FIT_TAU). Both r_FC and r_COVtau at that
lag are therefore in-sample: the fit was optimised to make them high. Neither
is a genuine validation that the linear model captures real temporal structure.

This script computes r_COVtau at an INDEPENDENT lag (TAU_INDEP TR) that the
fit never saw:
  - Model side: free, analytic, no refit -- reuses the already-fitted
    Ceff_sub/a_sub/sigma_sub/f_diff_sub and just evaluates the propagator at
    the new lag: COV_model(tau) = expm(tau*TR*A) @ V_stationary.
  - Empirical side: computed directly from the real preprocessed BOLD time
    series (HCP_dk62_TS_prepro/), using the *exact* trimming, lag, and
    normalisation convention as the fitting code, so the two lags are
    apples-to-apples comparable.

Output: per-subject r_COVtau_indep for all 8 tasks, saved to
output/, plus a printed median/IQR summary table.
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import expm

# Reuse the project's canonical A-construction / Lyapunov solver -- same
# functions used throughout FDT_Calculations_HCP, not reimplemented here.

from fdt.ivfdt_metrics import (
    construct_matrix_A,
    solve_Vinf_from_Lyapunov,
)
from fdt.gof_metrics import full_offdiag_mask, pearson_r_masked
from fdt.config import FIT_TAU, INDEP_TAU, FIT_TAG, require_file

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
NPARCELS = 62
TR = 0.72          # s
GCONST = 1.0       # fixed constant throughout this project (confirmed 2026-07-31)

TAU_FIT = FIT_TAU  # TR -- the lag the Ceff fit already targets (not recomputed here)
TAU_INDEP = INDEP_TAU  # TR -- held-out lag, never seen by the fit. Fixed at 1
                       # (fdt.config), NOT tracking FIT_TAU: scoring every fit
                       # on the same held-out lag is what makes the tau=2 and
                       # tau=3 numbers comparable. config raises if it ever
                       # coincides with FIT_TAU.

HERE = Path(__file__).resolve().parent
HOPF_PARAMS_DIR = HERE.parent / 'Hopf_params_subjects_dk62'
TS_DIR = HERE / 'HCP_dk62_TS_prepro'
OUT_DIR = HERE / 'output'
OUT_DIR.mkdir(exist_ok=True)


def cov_matrix(X: np.ndarray) -> np.ndarray:
    """Sample covariance, ddof=1. X is (T, N). Matches hopf_linfit_Ceff_sigma_v5.cov_matrix."""
    T = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / (T - 1)


def empirical_covtau(ts: np.ndarray, tau: int) -> np.ndarray:
    """Empirical lagged covariance at `tau` TRs, normalised by lag-0 std.

    ts : (NPARCELS, T) raw preprocessed time series for one subject.
    Mirrors hopf_linfit_Ceff_sigma_v5.hopf_linfit_Ceff_sigma exactly: same
    9:-10 edge trim, same (y_lag.T @ x_lead)/T normalisation, same
    lag-0-std denominator (not lag-tau std).
    """
    ts2 = ts[:, 9:-10]  # match MATLAB 10:end-10 (1-based) = 9:-10 (0-based)
    tst = ts2.T         # (T, N)
    T = tst.shape[0]

    cov0 = cov_matrix(tst)

    mu = tst.mean(axis=0)
    x_lead = tst[: T - tau, :] - mu   # x(t)
    y_lag = tst[tau:, :] - mu         # x(t+tau)
    covtau = (y_lag.T @ x_lead) / T

    std0 = np.sqrt(np.maximum(np.diag(cov0), 0.0))
    denom = np.outer(std0, std0)
    with np.errstate(divide='ignore', invalid='ignore'):
        covtau = np.divide(covtau, denom, out=np.zeros_like(covtau), where=denom > 0)
    return covtau


def model_covtau(Ceff: np.ndarray, a_vec: np.ndarray, f_diff: np.ndarray,
                  sigma: np.ndarray, tau: int) -> np.ndarray:
    """Analytic model lagged covariance at `tau` TRs, from already-fitted params.

    No refit -- same propagator/Lyapunov construction as hopf_int.py +
    hopf_linfit_Ceff_sigma_v5's COVtausim_full = expm(Tau*TR*A) @ COVsimtotal,
    just evaluated at a different tau.
    """
    omega = 2 * np.pi * f_diff
    A = construct_matrix_A(a_vec, omega, Ceff, GCONST)
    Gamma = -A
    Q = np.diag(np.tile(sigma ** 2, 2))
    Vinf_full = solve_Vinf_from_Lyapunov(Gamma, Q)  # (2N, 2N)

    covtau_full = expm(tau * TR * A) @ Vinf_full
    covtau = covtau_full[:NPARCELS, :NPARCELS]

    std0 = np.sqrt(np.maximum(np.diag(Vinf_full[:NPARCELS, :NPARCELS]), 0.0))
    denom = np.outer(std0, std0)
    with np.errstate(divide='ignore', invalid='ignore'):
        covtau = np.divide(covtau, denom, out=np.zeros_like(covtau), where=denom > 0)
    return covtau


def load_hopf_params(task: str) -> dict:
    fname = f'Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{TAU_FIT}]_Freqs_[subject]_{FIT_TAG}_dk62.mat'
    return sio.loadmat(str(require_file(
        HOPF_PARAMS_DIR / fname,
        'the Ceff fitting stage, then ./setup_data_links.sh')))


def load_ts(task: str) -> dict:
    fname = f'TS_prepro_{task}_dk62.mat'
    return sio.loadmat(str(require_file(
        TS_DIR / fname, './setup_data_links.sh')))


# 2026-09-03: switched from upper-triangle-only to full off-diagonal, matching
# the literature convention for a (generally asymmetric) lagged covariance --
# see fdt/gof_metrics.py's module docstring. Consistent with
# the same fix in 02_gof_fixed_lag/GoF_LinHopf_analysis.ipynb.
MASK = full_offdiag_mask(NPARCELS)  # (n, n) boolean, N(N-1) entries

summary_rows = []
for task in TASKS:
    print(f'\n[{task}]')
    hp = load_hopf_params(task)
    ts_data = load_ts(task)

    hopf_ids = hp['subject_id'].flatten()
    ts_ids = ts_data['subject_ids'].flatten()
    assert np.array_equal(hopf_ids, ts_ids), f'{task}: subject_id mismatch between Hopf params and TS data'
    n_sub = len(hopf_ids)

    r_indep_sub = np.full(n_sub, np.nan)
    for s in range(n_sub):
        emp = empirical_covtau(ts_data['ts_task_prepro'][s], TAU_INDEP)
        mod = model_covtau(
            hp['Ceff_sub'][s], hp['a_sub'][s], hp['f_diff_sub'][s], hp['sigma_sub'][s],
            TAU_INDEP,
        )
        e = emp[MASK]
        m = mod[MASK]
        if np.all(np.isfinite(e)) and np.all(np.isfinite(m)) and e.std() > 0 and m.std() > 0:
            r_indep_sub[s] = pearson_r_masked(emp, mod, MASK)

    valid = np.isfinite(r_indep_sub)
    q = np.percentile(r_indep_sub[valid], [25, 50, 75])
    print(f'  n_valid={valid.sum()}/{n_sub}  '
          f'r_COVtau(tau={TAU_INDEP}, independent) median={q[1]:.4f} IQR=[{q[0]:.4f},{q[2]:.4f}]')

    np.savez(
        OUT_DIR / f'independent_lag_{task}_Tau_[{TAU_FIT}]_{FIT_TAG}.npz',
        task=task, tau_fit=TAU_FIT, tau_indep=TAU_INDEP,
        subject_id=hopf_ids, r_covtau_indep_sub=r_indep_sub,
    )
    summary_rows.append((task, valid.sum(), n_sub, q[0], q[1], q[2]))

print('\n' + '=' * 70)
print(f'INDEPENDENT-LAG GoF SUMMARY (tau_indep={TAU_INDEP} TR, fit used tau={TAU_FIT} TR)')
print('=' * 70)
print(f'{"Task":<12} {"n_valid":>9} {"median":>10} {"IQR":>22}')
for task, nv, n, q25, q50, q75 in summary_rows:
    print(f'{task:<12} {nv:>5d}/{n:<3d} {q50:>10.4f} [{q25:.4f}, {q75:.4f}]')
