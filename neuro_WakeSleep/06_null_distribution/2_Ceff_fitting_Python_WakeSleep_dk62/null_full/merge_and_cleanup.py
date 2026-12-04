#!/usr/bin/env python3
"""
================================================================================
Null-Model Per-Subject Merge + Cleanup (Wake/Sleep, dk62, one condition)
================================================================================

Stacks the individual per-subject null fit files of one condition into a
single Hopf_Params_Subjects_{COND}_NULL_FULL_... file (NSUB first dimension),
reloads it to check the subject count, and only then deletes the individual
files.

Adapted from the HCP version (FDT_Neuro_LinHopf_HCP/06_null_distribution/).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage (from this directory):
    python merge_and_cleanup.py COND        (COND = W or N3)

Environment defaults (must match the subject fit that produced the files):
    FDT_FIT_TAU       lag in TRs          (default fdt.config.FIT_TAU)
    FDT_FIT_NSTARTS   subject restarts    (default fdt.config.FIT_NSTARTS)

Output File:
    - Hopf_Params_Subjects_{COND}_NULL_FULL_Ceffnorm_[1]_Tau_[{TAU}]_Freqs_[subject]_nstarts_[{NSTARTS}]_loss_[mse_norm]_dk62.mat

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
import os
import re
from pathlib import Path

import numpy as np
import scipy.io as sio

VALID_TASKS = ["W", "N3"]

# ==============================================================================
# Configuration Parameters
# ==============================================================================

PARCELLATION = "dk62"
CEFFNORM = 1
FREQS = "subject"
LOSS = "mse_norm"

# Lag and restart count: fdt.config when importable (literal fallback for a
# standalone run), overridable with the project's environment variables. The
# restart count defaults to the configured one, not to 1, so a merge after a
# default subject fit finds that fit's files.
try:
    from fdt.config import FIT_TAU as _DEF_TAU, FIT_NSTARTS as _DEF_NSTARTS
except Exception:
    _DEF_TAU, _DEF_NSTARTS = 1, 20
TAU = int(os.environ.get("FDT_FIT_TAU", _DEF_TAU))
NSTARTS = int(os.environ.get("FDT_FIT_NSTARTS", _DEF_NSTARTS))

# Variables to merge
VARIABLES = [
    "FCemp_sub", "FCsim_sub",
    "COVtauemp_sub", "COVtausim_sub",
    "error_iter_sub", "error_iter_FC_sub", "error_iter_COVtau_sub",
    "Ceff_sub", "f_diff_sub", "a_sub", "sigma_sub", "subject_id",
    "loss_type", "n_starts",
]

WORKSPACE_DIR = Path(__file__).resolve().parent


def get_subject_files(null_task):
    """Return this condition's individual per-subject .mat files, sorted by subject number."""
    pattern = f"Hopf_Params_Sub_*_{null_task}_Ceffnorm_[[]{CEFFNORM}[]]_Tau_[[]{TAU}[]]_Freqs_[[]{FREQS}[]]_nstarts_[[]{NSTARTS}[]]_loss_[[]{LOSS}[]]_{PARCELLATION}.mat"
    files = list(WORKSPACE_DIR.glob(pattern))

    def extract_sub_num(f):
        m = re.search(r"Sub_(\d+)", f.name)
        return int(m.group(1)) if m else 0

    files.sort(key=extract_sub_num)
    return files


def merge_subject_files(files, null_task):
    """Stack each file's per-subject VARIABLES into one NSUB-first-dimension file."""
    ns = len(files)
    print(f"  Found {ns} subject files for task={null_task}")

    first_data = sio.loadmat(str(files[0]))
    merged = {}
    for var in VARIABLES:
        if var not in first_data:
            print(f"  Warning: {var} not found in files")
            continue
        arr = np.squeeze(first_data[var])
        merged[var] = np.empty((ns,) + arr.shape, dtype=arr.dtype)
        merged[var][0] = arr

    for i, f in enumerate(files[1:], start=1):
        data = sio.loadmat(str(f))
        for var in VARIABLES:
            if var in merged:
                merged[var][i] = np.squeeze(data[var])

    out_name = (
        f"Hopf_Params_Subjects_{null_task}_Ceffnorm_[{CEFFNORM}]_Tau_[{TAU}]"
        f"_Freqs_[{FREQS}]_nstarts_[{NSTARTS}]_loss_[{LOSS}]_{PARCELLATION}.mat"
    )
    out_path = WORKSPACE_DIR / out_name
    sio.savemat(str(out_path), merged)
    print(f"  Saved: {out_name}")
    for var, arr in merged.items():
        print(f"    {var}: {arr.shape}")

    return out_path, ns


def verify_merge(out_path, expected_ns):
    """Load the merged file back and confirm Ceff_sub/subject_id match the
    expected subject count, before any deletion happens."""
    d = sio.loadmat(str(out_path))
    ceff_ns = d["Ceff_sub"].shape[0]
    sid_ns = np.asarray(d["subject_id"]).flatten().shape[0]
    if ceff_ns != expected_ns or sid_ns != expected_ns:
        raise SystemExit(
            f"Merge verification FAILED: expected {expected_ns} subjects, "
            f"merged file has Ceff_sub.shape[0]={ceff_ns}, "
            f"subject_id count={sid_ns}. NOT deleting individual files."
        )
    print(f"  Verified: merged file re-loads with {ceff_ns} subjects, matches expected count.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=VALID_TASKS)
    args = parser.parse_args()
    null_task = f"{args.task}_NULL_FULL"

    files = get_subject_files(null_task)
    if not files:
        raise SystemExit(
            f"No individual subject files for task={null_task}, Tau_[{TAU}], "
            f"nstarts_[{NSTARTS}] in {WORKSPACE_DIR}"
        )

    out_path, ns = merge_subject_files(files, null_task)
    verify_merge(out_path, ns)

    print(f"\nDeleting {ns} individual subject files...")
    for f in files:
        f.unlink()
    print(f"Done: merged into {out_path.name}, deleted {ns} individual files.")


if __name__ == "__main__":
    main()
