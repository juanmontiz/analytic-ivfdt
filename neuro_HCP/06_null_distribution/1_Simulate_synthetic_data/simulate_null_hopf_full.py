#!/usr/bin/env python3
"""
================================================================================
Null-Model Synthetic Data Simulation (Full Cohort, Any Task) - v1
================================================================================

Simulates synthetic BOLD-like time series for ALL subjects of a chosen HCP
task, from a symmetrized (zero-skew, verified in verify_analytic_null_zero.py)
version of each subject's real fitted Hopf model, then applies the identical
preprocessing chain used on real data. See
docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md for the
full design rationale.

Differences from the reviewed 10-subject pilot (simulate_null_hopf.py):
    - TASK-parameterized (was hardcoded to REST1).
    - Run length T differs by task and is looked up from T_BY_TASK below,
      rather than a single hardcoded constant.
    - PARAMS_FILE sourced from the local Hopf_params_subjects_dk62/
      symlinks rather than reaching outside this project.
    - Output filename tagged {TASK}_NULL_FULL so it can't collide with the
      pilot's {TASK}_NULL output.
All other logic (exact discrete-time linear-SDE sampling, Hurwitz-stability
skip, PSD clamp, preprocessing chain) is unchanged from the reviewed pilot.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python simulate_null_hopf_full.py [TASK]
    (TASK defaults to REST1; one of REST1, EMOTION, GAMBLING, LANGUAGE,
    MOTOR, RELATIONAL, SOCIAL, WM)

Input Files (required under 06_null_distribution/Hopf_params_subjects_dk62/):
    - Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat
      : real fitted a_sub, sigma_sub, f_diff_sub, Ceff_sub

Output Files (written to output/):
    - TS_prepro_{TASK}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat : synthetic ts_task_prepro, subject_ids
      (tau-tagged: the null is simulated from the Tau_[FIT_TAU] real fit)

================================================================================
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io
from scipy.linalg import expm
from scipy.signal import detrend, butter, sosfiltfilt
from fdt.config import FIT_TAU, FIT_TAG

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution lives directly inside FDT_Calculations_HCP/


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    solve_Vinf_from_Lyapunov,
    check_Hurwitz_stability,
)

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]

# Run length per task (TRs). Read directly from the real preprocessed data's
# shape and cross-checked against FILTER_PIPELINE_NOTES.md's duration table
# before this project became self-contained (that source directory lives in
# the main FDT_Calculations_HCP pipeline, not under 06_null_distribution,
# and is no longer needed at runtime now that these values are fixed).
T_BY_TASK = {
    "REST1": 1200,
    "EMOTION": 176,
    "GAMBLING": 253,
    "LANGUAGE": 316,
    "MOTOR": 284,
    "RELATIONAL": 232,
    "SOCIAL": 274,
    "WM": 405,
}

GCONST = 1.0
TR = 0.72
NPARCELS = 62

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# Real preprocessing filter (matches the main HCP pipeline's
# FILTER_PIPELINE_NOTES.md spec: 2nd-order Butterworth bandpass 0.008-0.08 Hz)
FLP, FHI = 0.008, 0.08
FNQ = 1.0 / (2.0 * TR)
SOS = butter(2, [FLP / FNQ, FHI / FNQ], btype="band", output="sos")


def _psd_clamp(M, eps=1e-10):
    """
    Clamp tiny negative eigenvalues from roundoff (mirrors the PSD guard in
    fdt.ivfdt_metrics.I_inf_var_matrix).

    Parameters
    ----------
    M : (n, n) array
        Symmetric matrix expected to be positive semi-definite.
    eps : float
        Floor applied to any negative eigenvalue found.

    Returns
    -------
    M : (n, n) array
        M unchanged if already PSD, otherwise reconstructed with negative
        eigenvalues floored to eps.
    """
    evals, evecs = np.linalg.eigh(M)
    if evals[0] < 0:
        evals = np.clip(evals, eps, None)
        M = (evecs * evals) @ evecs.T
    return M


def simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng, T):
    """
    Exact discrete-time sample of the linear SDE dx/dt = -Gamma x + noise,
    for one subject's symmetrized system.

    Parameters
    ----------
    a_vec, sigma_vec, omega : (N,) arrays
        Bifurcation, noise amplitude, and angular frequency per parcel.
    Ceff_sym : (N, N) array
        Symmetrized effective connectivity, 0.5*(Ceff + Ceff.T).
    rng : numpy.random.Generator
    T : int
        Number of TRs to simulate.

    Returns
    -------
    x : (NPARCELS, T) array
        Simulated BOLD-like signal, x-block only (real part of the Hopf state).
    """
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff_sym, GCONST)

    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
    Vinf = _psd_clamp(0.5 * (Vinf + Vinf.T))

    # Exact one-step propagator and innovation covariance for this linear
    # SDE (not an Euler-Maruyama approximation).
    Phi = expm(-Gamma * TR)
    Sigma_innov = _psd_clamp(Vinf - Phi @ Vinf @ Phi.T)

    L0 = np.linalg.cholesky(Vinf)
    L_innov = np.linalg.cholesky(Sigma_innov)

    d2N = Vinf.shape[0]
    X = np.zeros((T, d2N))
    X[0] = L0 @ rng.standard_normal(d2N)
    for t in range(1, T):
        X[t] = Phi @ X[t - 1] + L_innov @ rng.standard_normal(d2N)

    return X[:, :NPARCELS].T  # (NPARCELS, T), x-block only


def preprocess(raw_ts):
    """
    Detrend -> demean/z-score -> bandpass, per parcel row, matching the real
    pipeline's preprocessing chain.

    Parameters
    ----------
    raw_ts : (NPARCELS, T) array

    Returns
    -------
    out : (NPARCELS, T) array
    """
    out = np.zeros_like(raw_ts)
    for par in range(raw_ts.shape[0]):
        d = detrend(raw_ts[par])
        x = (d - np.mean(d)) / np.std(d)
        out[par] = sosfiltfilt(SOS, x)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    args = parser.parse_args()
    task = args.task

    params_file = (
        NULL_MODEL_ROOT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )
    T = T_BY_TASK[task]
    print(f"Task={task}  T={T} TRs (from T_BY_TASK lookup)")

    d = scipy.io.loadmat(str(params_file))
    a_all = d["a_sub"]
    sigma_all = d["sigma_sub"]
    f_diff_all = d["f_diff_sub"]
    Ceff_all = d["Ceff_sub"]
    n_subjects = a_all.shape[0]

    ts_results = []
    successful_subject_ids = []

    for isub in range(n_subjects):
        rng = np.random.default_rng(1000 + isub)
        a_vec = a_all[isub]
        sigma_vec = sigma_all[isub]
        omega = 2 * np.pi * f_diff_all[isub]
        Ceff_sym = 0.5 * (Ceff_all[isub] + Ceff_all[isub].T)

        # Build Gamma and check Hurwitz stability before simulation
        Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
        Gamma = -construct_matrix_A(a_vec, omega, Ceff_sym, GCONST)

        is_stable, info = check_Hurwitz_stability(Gamma, tolerance=1e-10)
        if not is_stable:
            print(f"[WARN] Subject {isub}: Gamma is not Hurwitz-stable "
                  f"(min real part: {info['min_real_part']:.6e}); skipping")
            continue

        raw = simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng, T)
        ts_prepro = preprocess(raw)
        ts_results.append(ts_prepro)
        successful_subject_ids.append(isub)
        if len(ts_results) % 50 == 0 or len(ts_results) == n_subjects:
            print(f"  [{len(ts_results)}/{n_subjects}] simulated + preprocessed "
                  f"(std after preprocessing: {ts_prepro.std():.4f})")

    ts_task_prepro = np.array(ts_results, dtype=np.float64)
    subject_ids = np.array(successful_subject_ids, dtype=np.int64)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat"
    scipy.io.savemat(
        str(out_path),
        {
            "ts_task_prepro": ts_task_prepro,
            "subject_ids": subject_ids,
        },
    )
    print(f"\nSaved {out_path}  shape={ts_task_prepro.shape}  "
          f"(successfully simulated {len(successful_subject_ids)}/{n_subjects} subjects)")


if __name__ == "__main__":
    main()
