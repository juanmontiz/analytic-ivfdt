#!/usr/bin/env python3
"""
================================================================================
Null-Model Frequency Bypass (Full Cohort, Any Task) - v1
================================================================================

Bypasses PSD-based frequency extraction for all null-model subjects of a
chosen HCP task, reusing the real subjects' real fitted f_diff_sub directly,
since symmetrizing Ceff only changes coupling, not per-region frequency. See
docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md.

f_diff_sub rows must line up positionally with ts_task_prepro's rows in
TS_prepro_{TASK}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat (simulate_null_hopf_full.py's output):
that file's rows are the subjects that actually survived the Hurwitz-
stability guard, in survival order, not necessarily the first N rows of
PARAMS_FILE (though in practice all real fits are stable). We therefore
select PARAMS_FILE rows using that file's own "subject_ids" array instead
of a positional slice, same as the reviewed 10-subject pilot's
write_null_freqs.py.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python write_null_freqs_full.py [TASK]
    (TASK defaults to REST1; must match the task simulate_null_hopf_full.py
    was run with, since this reads that script's TS_prepro_{TASK}_NULL_FULL
    output.)

Prerequisites:
    - Run simulate_null_hopf_full.py for the same TASK first.

Input Files:
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real f_diff_sub
    - output/TS_prepro_{TASK}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat : this task's surviving subject_ids

Output Files (written to output/):
    - Freqs_{TASK}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_dk62.mat : f_diff_sub, f_diff_group, subject_ids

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
from fdt.config import FIT_TAU, FIT_TAG

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    args = parser.parse_args()
    task = args.task

    params_file = (
        NULL_MODEL_ROOT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )
    ts_prepro_file = OUTPUT_DIR / f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat"

    d = scipy.io.loadmat(str(params_file))
    n_total_subjects = d["f_diff_sub"].shape[0]

    d_ts = scipy.io.loadmat(str(ts_prepro_file))
    subject_ids = np.asarray(d_ts["subject_ids"]).flatten().astype(int)
    n_ts_rows = d_ts["ts_task_prepro"].shape[0]

    # Guard the invariant that actually protects row alignment downstream
    # (not just the subject count): subject_ids must be unique, in range,
    # and match ts_task_prepro's row count exactly -- a silent mismatch
    # here would mispair every subsequent subject.
    assert subject_ids.size == n_ts_rows, (
        f"{ts_prepro_file.name} has {n_ts_rows} ts_task_prepro rows but "
        f"{subject_ids.size} subject_ids -- these must match exactly"
    )
    assert len(set(subject_ids.tolist())) == subject_ids.size, (
        f"{ts_prepro_file.name}'s subject_ids contains duplicates: {subject_ids.tolist()}"
    )
    assert subject_ids.size <= n_total_subjects and subject_ids.max(initial=-1) < n_total_subjects, (
        f"{ts_prepro_file.name} has subject_ids out of range for the "
        f"{n_total_subjects} subjects in {params_file.name}"
    )

    f_diff_sub = np.asarray(d["f_diff_sub"][subject_ids], dtype=float)
    f_diff_group = f_diff_sub.mean(axis=0)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"Freqs_{task}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_dk62.mat"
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
          f"n_subject_ids={subject_ids.size}")


if __name__ == "__main__":
    main()
