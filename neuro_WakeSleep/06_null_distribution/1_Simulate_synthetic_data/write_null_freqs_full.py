#!/usr/bin/env python3
"""
================================================================================
Null-Model Frequency File (Wake/Sleep, dk62, one condition)
================================================================================

Writes the Freqs_{COND}_NULL_FULL_... file the null fits need. Symmetrizing
Ceff does not change the intrinsic frequencies, so each synthetic subject gets
its real subject's fitted per-region frequency (f_diff_sub) directly, instead
of re-estimating it from the synthetic series' PSD. Subjects are selected by
the subject_ids that simulate_null_hopf_full.py kept, not by position, so the
correspondence survives any subject it skipped.

Adapted from the HCP version (FDT_Neuro_LinHopf_HCP/06_null_distribution/).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python write_null_freqs_full.py COND        (COND = W or N3)

Prerequisites:
    - Run simulate_null_hopf_full.py COND first.

Input Files:
    - PROJECT_ROOT/Hopf_params_subjects_WakeSleep/Hopf_Params_Subjects_{COND}_..._dk62.mat : real f_diff_sub
    - output/TS_prepro_{COND}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat : the kept subject_ids

Output Files (written to output/):
    - Freqs_{COND}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_dk62.mat : f_diff_sub, f_diff_group, subject_ids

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
from fdt.config import FIT_TAU, FIT_TAG, PROJECT_ROOT, require_file

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["W", "N3"]
PARCELLATION = "dk62"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
REAL_PARAMS_DIR = PROJECT_ROOT / "Hopf_params_subjects_WakeSleep"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=VALID_TASKS)
    args = parser.parse_args()
    task = args.task

    params_file = require_file(
        REAL_PARAMS_DIR
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_{PARCELLATION}.mat",
        "the real Ceff fit, linked into Hopf_params_subjects_WakeSleep/")
    ts_prepro_file = require_file(
        OUTPUT_DIR / f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_{PARCELLATION}.mat",
        f"simulate_null_hopf_full.py {task}")

    d = scipy.io.loadmat(str(params_file))
    n_total_subjects = d["f_diff_sub"].shape[0]

    d_ts = scipy.io.loadmat(str(ts_prepro_file))
    subject_ids = np.asarray(d_ts["subject_ids"]).flatten().astype(int)
    n_ts = d_ts["ts_task_prepro"].shape[1]   # cell array (1, n)

    # Guard the invariant that protects subject alignment downstream: one
    # unique, in-range subject_id per synthetic series.
    assert subject_ids.size == n_ts, (
        f"{ts_prepro_file.name} has {n_ts} series but {subject_ids.size} subject_ids"
    )
    assert len(set(subject_ids.tolist())) == subject_ids.size, (
        f"{ts_prepro_file.name}'s subject_ids contains duplicates: {subject_ids.tolist()}"
    )
    assert subject_ids.max(initial=-1) < n_total_subjects, (
        f"{ts_prepro_file.name} has subject_ids out of range for the "
        f"{n_total_subjects} subjects in {params_file.name}"
    )

    f_diff_sub = np.asarray(d["f_diff_sub"][subject_ids], dtype=float)
    f_diff_group = f_diff_sub.mean(axis=0)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"Freqs_{task}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_{PARCELLATION}.mat"
    scipy.io.savemat(
        str(out_path),
        {
            "f_diff_sub": f_diff_sub,
            "f_diff_group": f_diff_group,
            "subject_ids": subject_ids,
        },
    )
    print(f"Saved {out_path}  f_diff_sub.shape={f_diff_sub.shape}  "
          f"n_subject_ids={subject_ids.size}")


if __name__ == "__main__":
    main()
