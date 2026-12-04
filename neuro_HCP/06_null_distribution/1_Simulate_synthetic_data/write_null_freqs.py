#!/usr/bin/env python3
"""
================================================================================
Null-Model Frequency Bypass (10-Subject Pilot, REST1) - v1
================================================================================

Bypasses PSD-based frequency extraction for the null-model pilot: reuses
the real subjects' real fitted f_diff_sub directly, since symmetrizing Ceff
only changes coupling, not per-region frequency. See
docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md.

f_diff_sub rows must line up positionally with ts_task_prepro's rows in
TS_prepro_REST1_NULL_dk62.mat (simulate_null_hopf.py's output): that file's
rows are the subjects that actually survived the Hurwitz-stability guard,
in survival order, not necessarily the first N_TEST_SUBJECTS rows of
PARAMS_FILE. We therefore select PARAMS_FILE rows using that file's own
"subject_ids" array instead of a positional [:10] slice, so a future run
that skips an unstable subject can't silently pair the wrong real-subject
frequencies with a null fit.

This is the reviewed, frozen pilot; see write_null_freqs_full.py for the
full-cohort, any-task successor derived from it.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python write_null_freqs.py

Prerequisites:
    - Run simulate_null_hopf.py first.

Input Files:
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_REST1_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real f_diff_sub
    - output/TS_prepro_REST1_NULL_dk62.mat : this pilot's surviving subject_ids

Output Files (written to output/):
    - Freqs_REST1_NULL_TS_prepro_dk62.mat : f_diff_sub, f_diff_group, subject_ids

================================================================================
"""
from pathlib import Path

import numpy as np
import scipy.io

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution lives directly inside FDT_Calculations_HCP/

# ==============================================================================
# Configuration Parameters
# ==============================================================================

N_TEST_SUBJECTS = 10

PARAMS_FILE = (
    REAL_HCP_DIR / "Hopf_params_subjects_dk62"
    / "Hopf_Params_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TS_PREPRO_FILE = OUTPUT_DIR / "TS_prepro_REST1_NULL_dk62.mat"


def main():
    d = scipy.io.loadmat(str(PARAMS_FILE))

    d_ts = scipy.io.loadmat(str(TS_PREPRO_FILE))
    subject_ids = np.asarray(d_ts["subject_ids"]).flatten().astype(int)
    n_ts_rows = d_ts["ts_task_prepro"].shape[0]

    # Guard the invariant that actually protects row alignment downstream
    # (not just the subject count): subject_ids must be unique, in range,
    # and match ts_task_prepro's row count exactly -- a silent mismatch
    # here would mispair every subsequent subject.
    assert subject_ids.size == n_ts_rows, (
        f"TS_prepro_REST1_NULL_dk62.mat has {n_ts_rows} ts_task_prepro rows but "
        f"{subject_ids.size} subject_ids -- these must match exactly"
    )
    assert len(set(subject_ids.tolist())) == subject_ids.size, (
        f"TS_prepro_REST1_NULL_dk62.mat's subject_ids contains duplicates: {subject_ids.tolist()}"
    )
    assert subject_ids.size <= N_TEST_SUBJECTS and subject_ids.max(initial=-1) < N_TEST_SUBJECTS, (
        f"TS_prepro_REST1_NULL_dk62.mat has subject_ids out of range for "
        f"N_TEST_SUBJECTS={N_TEST_SUBJECTS}"
    )

    f_diff_sub = np.asarray(d["f_diff_sub"][subject_ids], dtype=float)
    f_diff_group = f_diff_sub.mean(axis=0)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "Freqs_REST1_NULL_TS_prepro_dk62.mat"
    scipy.io.savemat(
        str(out_path),
        {
            "f_diff_sub": f_diff_sub,
            "f_diff_group": f_diff_group,
            "subject_ids": subject_ids,
        },
    )
    print(f"Saved {out_path}  f_diff_sub.shape={f_diff_sub.shape}  "
          f"f_diff_group.shape={f_diff_group.shape}  "
          f"subject_ids={subject_ids.tolist()}")


if __name__ == "__main__":
    main()
