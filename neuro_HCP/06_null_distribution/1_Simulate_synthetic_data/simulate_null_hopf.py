#!/usr/bin/env python3
"""
================================================================================
Null-Model Synthetic Data Simulation (10-Subject Pilot, REST1) - v1
================================================================================

Simulates synthetic REST1 BOLD-like time series for the 10 null-model pilot
subjects, from a symmetrized (zero-skew, verified in verify_analytic_null_zero.py)
version of each subject's real fitted Hopf model, then applies the identical
preprocessing chain used on real data. See
docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md.

This is the reviewed, frozen pilot; see simulate_null_hopf_full.py for the
full-cohort, any-task successor derived from it.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python simulate_null_hopf.py

Input Files:
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_REST1_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real a/sigma/f_diff/Ceff

Output Files (written to output/):
    - TS_prepro_REST1_NULL_dk62.mat : synthetic ts_task_prepro, subject_ids

================================================================================
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import sys
from pathlib import Path

import numpy as np
import scipy.io
from scipy.linalg import expm
from scipy.signal import detrend, butter, sosfiltfilt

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

GCONST = 1.0
N_TEST_SUBJECTS = 10
TR = 0.72
T_REST1 = 1200
NPARCELS = 62

PARAMS_FILE = (
    REAL_HCP_DIR / "Hopf_params_subjects_dk62"
    / "Hopf_Params_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# Real preprocessing filter (matches the main HCP pipeline's
# FILTER_PIPELINE_NOTES.md spec: 2nd-order Butterworth bandpass 0.008-0.08 Hz)
FLP, FHI = 0.008, 0.08
FNQ = 1.0 / (2.0 * TR)
SOS = butter(2, [FLP / FNQ, FHI / FNQ], btype="band", output="sos")


def _psd_clamp(M, eps=1e-10):
    """Clamp tiny negative eigenvalues from roundoff (mirrors I_inf_var_matrix's guard)."""
    evals, evecs = np.linalg.eigh(M)
    if evals[0] < 0:
        evals = np.clip(evals, eps, None)
        M = (evecs * evals) @ evecs.T
    return M


def simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng):
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff_sym, GCONST)

    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
    Vinf = _psd_clamp(0.5 * (Vinf + Vinf.T))

    Phi = expm(-Gamma * TR)
    Sigma_innov = _psd_clamp(Vinf - Phi @ Vinf @ Phi.T)

    L0 = np.linalg.cholesky(Vinf)
    L_innov = np.linalg.cholesky(Sigma_innov)

    d2N = Vinf.shape[0]
    X = np.zeros((T_REST1, d2N))
    X[0] = L0 @ rng.standard_normal(d2N)
    for t in range(1, T_REST1):
        X[t] = Phi @ X[t - 1] + L_innov @ rng.standard_normal(d2N)

    return X[:, :NPARCELS].T  # (NPARCELS, T_REST1), x-block only


def preprocess(raw_ts):
    """detrend -> demean+zscore -> bandpass, per parcel row. raw_ts: (NPARCELS, T)."""
    out = np.zeros_like(raw_ts)
    for par in range(raw_ts.shape[0]):
        d = detrend(raw_ts[par])
        x = (d - np.mean(d)) / np.std(d)
        out[par] = sosfiltfilt(SOS, x)
    return out


def main():
    d = scipy.io.loadmat(str(PARAMS_FILE))
    a_all = d["a_sub"]
    sigma_all = d["sigma_sub"]
    f_diff_all = d["f_diff_sub"]
    Ceff_all = d["Ceff_sub"]

    ts_results = []
    successful_subject_ids = []

    for isub in range(N_TEST_SUBJECTS):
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

        raw = simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng)
        ts_prepro = preprocess(raw)
        ts_results.append(ts_prepro)
        successful_subject_ids.append(isub)
        print(f"  [{len(ts_results)}/{N_TEST_SUBJECTS}] simulated + preprocessed "
              f"(std after preprocessing: {ts_prepro.std():.4f})")

    ts_task_prepro = np.array(ts_results, dtype=np.float64)
    subject_ids = np.array(successful_subject_ids, dtype=np.int64)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "TS_prepro_REST1_NULL_dk62.mat"
    scipy.io.savemat(
        str(out_path),
        {
            "ts_task_prepro": ts_task_prepro,
            "subject_ids": subject_ids,
        },
    )
    print(f"\nSaved {out_path}  shape={ts_task_prepro.shape}  "
          f"(successfully simulated {len(successful_subject_ids)}/{N_TEST_SUBJECTS} subjects)")


if __name__ == "__main__":
    main()
