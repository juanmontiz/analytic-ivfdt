#!/usr/bin/env python3
"""
================================================================================
Null-Model Synthetic Data Generation (Wake/Sleep, dk62, one condition)
================================================================================

For every subject of a condition (W or N3), symmetrizes that subject's real
fitted Ceff, simulates a linear Hopf/OU time series from the symmetrized
system, and preprocesses it exactly like the real data. A symmetric Ceff has
no antisymmetric (irreversible) component, so the null fits of these series
(Step 4) measure how much I_infty^skew the fitting procedure produces from
estimation noise alone.

Adapted from the HCP version (FDT_Neuro_LinHopf_HCP/06_null_distribution/).
Wake/Sleep differences:
  - TR = 2 s, 62 dk62 regions.
  - Run length differs between subjects, so each synthetic subject is
    simulated for the same number of TRs as the real subject it comes from
    (read from the real preprocessed time series), instead of one length per
    task.
  - Output stored as a MATLAB cell array (1, n_sub) of (62, T_s) arrays, the
    format the Wake/Sleep fitting code reads.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python simulate_null_hopf_full.py COND        (COND = W or N3)

Input Files:
    - PROJECT_ROOT/Hopf_params_subjects_WakeSleep/
      Hopf_Params_Subjects_{COND}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat
    - fdt.config 'freqs' subtree: TS_prepro_{COND}_dk62.mat (real run lengths only)

Output Files (written to output/):
    - TS_prepro_{COND}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat : ts_task_prepro (1, n) cell array
      of (62, T_s) arrays, ts_lengths, subject_ids (position of each subject in
      the real fit file). Tau-tagged: the null is simulated from the Tau_[FIT_TAU] fit.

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
from pathlib import Path

import numpy as np
import scipy.io
from scipy.linalg import expm
from scipy.signal import detrend, butter, sosfiltfilt

from fdt.config import FIT_TAU, FIT_TAG, PROJECT_ROOT, data_path, require_file
from fdt.ivfdt_metrics import (
    construct_matrix_A,
    solve_Vinf_from_Lyapunov,
    check_Hurwitz_stability,
)

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["W", "N3"]
PARCELLATION = "dk62"

GCONST = 1.0
TR = 2.0
NPARCELS = 62

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
REAL_PARAMS_DIR = PROJECT_ROOT / "Hopf_params_subjects_WakeSleep"

# Real preprocessing filter (the prepro_readme of TS_prepro_{COND}_dk62.mat:
# 2nd-order Butterworth bandpass 0.008-0.08 Hz, SOS, sosfiltfilt, TR = 2 s)
FLP, FHI = 0.008, 0.08
FNQ = 1.0 / (2.0 * TR)
SOS = butter(2, [FLP / FNQ, FHI / FNQ], btype="band", output="sos")


def _psd_clamp(M, eps=1e-10):
    """Clamp tiny negative eigenvalues from roundoff (mirrors the PSD guard in
    fdt.ivfdt_metrics.I_inf_var_matrix)."""
    evals, evecs = np.linalg.eigh(M)
    if evals[0] < 0:
        evals = np.clip(evals, eps, None)
        M = (evecs * evals) @ evecs.T
    return M


def simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng, T):
    """
    Exact discrete-time sample of the linear SDE dx/dt = -Gamma x + noise,
    for one subject's symmetrized system.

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
    """Detrend -> demean/z-score -> bandpass, per region row, matching the real
    preprocessing chain."""
    out = np.zeros_like(raw_ts)
    for par in range(raw_ts.shape[0]):
        d = detrend(raw_ts[par])
        x = (d - np.mean(d)) / np.std(d)
        out[par] = sosfiltfilt(SOS, x)
    return out


def real_run_lengths(task):
    """Number of TRs of each real subject's preprocessed run, in fit order."""
    path = require_file(data_path("freqs", f"TS_prepro_{task}_{PARCELLATION}.mat"),
                        "the preprocessing stage (1_Freqs_Python_WakeSleep_dk62/)")
    cell = scipy.io.loadmat(str(path))["ts_task_prepro"]
    return [int(np.asarray(cell[0, i]).shape[1]) for i in range(cell.shape[1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=VALID_TASKS)
    args = parser.parse_args()
    task = args.task

    params_file = require_file(
        REAL_PARAMS_DIR
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_{PARCELLATION}.mat",
        "the real Ceff fit, linked into Hopf_params_subjects_WakeSleep/")
    d = scipy.io.loadmat(str(params_file))
    a_all = d["a_sub"]
    sigma_all = d["sigma_sub"]
    f_diff_all = d["f_diff_sub"]
    Ceff_all = d["Ceff_sub"]
    n_subjects = a_all.shape[0]

    # The real fit numbers subjects by their position in the TS file, so
    # position isub here is the same real subject as ts_task_prepro[0, isub].
    T_real = real_run_lengths(task)
    assert len(T_real) == n_subjects, (
        f"{params_file.name} has {n_subjects} subjects but the real TS file has {len(T_real)}"
    )
    print(f"Condition={task}  n={n_subjects}  run lengths (TRs) from the real data: {T_real}")

    ts_results, lengths, successful_subject_ids = [], [], []
    for isub in range(n_subjects):
        rng = np.random.default_rng(1000 + isub)
        a_vec = a_all[isub]
        sigma_vec = sigma_all[isub]
        omega = 2 * np.pi * f_diff_all[isub]
        Ceff_sym = 0.5 * (Ceff_all[isub] + Ceff_all[isub].T)

        Gamma = -construct_matrix_A(a_vec, omega, Ceff_sym, GCONST)
        is_stable, info = check_Hurwitz_stability(Gamma, tolerance=1e-10)
        if not is_stable:
            print(f"[WARN] Subject {isub}: Gamma is not Hurwitz-stable "
                  f"(min real part: {info['min_real_part']:.6e}); skipping")
            continue

        raw = simulate_subject(a_vec, sigma_vec, omega, Ceff_sym, rng, T_real[isub])
        ts_prepro = preprocess(raw)
        ts_results.append(ts_prepro)
        lengths.append(T_real[isub])
        successful_subject_ids.append(isub)
        print(f"  [{isub + 1}/{n_subjects}] T={T_real[isub]}  "
              f"(std after preprocessing: {ts_prepro.std():.4f})")

    # MATLAB-style cell array (1, n), one (NPARCELS, T_s) array per subject.
    ts_cell = np.empty((1, len(ts_results)), dtype=object)
    for i, ts in enumerate(ts_results):
        ts_cell[0, i] = ts

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_{PARCELLATION}.mat"
    scipy.io.savemat(
        str(out_path),
        {
            "ts_task_prepro": ts_cell,
            "ts_lengths": np.array(lengths, dtype=np.int64),
            "subject_ids": np.array(successful_subject_ids, dtype=np.int64),
        },
    )
    print(f"\nSaved {out_path}  "
          f"(successfully simulated {len(successful_subject_ids)}/{n_subjects} subjects)")


if __name__ == "__main__":
    main()
