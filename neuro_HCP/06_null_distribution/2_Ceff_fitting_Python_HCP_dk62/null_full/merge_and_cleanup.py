#!/usr/bin/env python3
"""
================================================================================
Null-Model Subject Fit Merge and Cleanup - v1
================================================================================

Merges the individual per-subject null-model Ceff fit files for a chosen
task into one file (reusing the merge logic from
../_merge_subjects_nstarts.py, config-adapted for this workspace's
NSTARTS=1 and NULL_FULL-tagged task names), then deletes the individual
files -- only after verifying the merged file loads back correctly with
the expected subject count, since the individual .mat files are gitignored
(not git-tracked) and therefore not recoverable via git once deleted.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python merge_and_cleanup.py [TASK] [--n-subjects N]   (TASK defaults to REST1)
    (--n-subjects: merge the N-subject run in ../null_N/ instead of this
    directory's full-cohort fits; the merged file is written there too.)

Prerequisites:
    - Run Ceff_fitting_subject_HCP_v6_full.py for TASK first.

Input Files (in this directory):
    - Hopf_Params_Sub_*_{TASK}_NULL_FULL_...dk62.mat : individual per-subject fits

Output Files (in this directory):
    - Hopf_Params_Subjects_{TASK}_NULL_FULL_...dk62.mat : merged file
    (the individual input files above are deleted once the merge is verified)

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
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 06_null_distribution/
from null_subset import subset_dir_name

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]

# ==============================================================================
# Configuration Parameters
# ==============================================================================

PARCELLATION = "dk62"
CEFFNORM = 1
FREQS = "subject"
NSTARTS = int(os.environ.get("FDT_FIT_NSTARTS", 1))  # matches N_STARTS_GROUP/N_STARTS_SUB used by the null_full/ fitting scripts
LOSS = "mse_norm"

# Variables to merge (same set as ../_merge_subjects_nstarts.py)
VARIABLES = [
    "FCemp_sub", "FCsim_sub",
    "COVtauemp_sub", "COVtausim_sub",
    "error_iter_sub", "error_iter_FC_sub", "error_iter_COVtau_sub",
    "Ceff_sub", "f_diff_sub", "a_sub", "sigma_sub", "subject_id",
    "loss_type", "n_starts",
]

# ---------------------------------------------------------------------------
# Fitting lag and restart count. Taken from fdt.config when the package is
# importable so the null arm cannot drift from the real pipeline, with a literal
# fallback for standalone runs in the workspace (e.g. a cluster node with no repo
# checkout). Override either with the same environment variables the rest of the
# project uses:
#     FDT_FIT_TAU=3 FDT_FIT_NSTARTS=10 python <this script> TASK
# This is what makes the *_n10 duplicate of this file unnecessary: it differed
# only in its restart constant.
# ---------------------------------------------------------------------------
try:
    from fdt.config import FIT_TAU as _DEF_TAU, FIT_NSTARTS as _DEF_NSTARTS
except Exception:
    _DEF_TAU, _DEF_NSTARTS = 2, 1
TAU = int(os.environ.get("FDT_FIT_TAU", _DEF_TAU))

WORKSPACE_DIR = Path(__file__).resolve().parent


def get_subject_files(null_task, workspace_dir=WORKSPACE_DIR):
    """Return this task's individual per-subject .mat files, sorted by subject number."""
    pattern = f"Hopf_Params_Sub_*_{null_task}_Ceffnorm_[[]{CEFFNORM}[]]_Tau_[[]{TAU}[]]_Freqs_[[]{FREQS}[]]_nstarts_[[]{NSTARTS}[]]_loss_[[]{LOSS}[]]_{PARCELLATION}.mat"
    files = sorted(workspace_dir.glob(pattern))

    def extract_sub_num(f):
        m = re.search(r"Sub_(\d+)", f.name)
        return int(m.group(1)) if m else 0

    files.sort(key=extract_sub_num)
    return files


def merge_subject_files(files, null_task, workspace_dir=WORKSPACE_DIR):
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
        shape = (ns,) + arr.shape
        merged[var] = np.empty(shape, dtype=arr.dtype)
        merged[var][0] = arr

    for i, f in enumerate(files[1:], start=1):
        if i % 100 == 0:
            print(f"    Loaded {i}/{ns} subjects...")
        data = sio.loadmat(str(f))
        for var in VARIABLES:
            if var in merged:
                merged[var][i] = np.squeeze(data[var])

    out_name = (
        f"Hopf_Params_Subjects_{null_task}_Ceffnorm_[{CEFFNORM}]_Tau_[{TAU}]"
        f"_Freqs_[{FREQS}]_nstarts_[{NSTARTS}]_loss_[{LOSS}]_{PARCELLATION}.mat"
    )
    out_path = workspace_dir / out_name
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
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    parser.add_argument("--n-subjects", type=int, default=None,
                        help="merge the N-subject run in ../null_N/")
    args = parser.parse_args()
    null_task = f"{args.task}_NULL_FULL"

    workspace_dir = WORKSPACE_DIR
    if args.n_subjects is not None:
        workspace_dir = WORKSPACE_DIR.parent / subset_dir_name(args.n_subjects)

    files = get_subject_files(null_task, workspace_dir)
    if not files:
        raise SystemExit(f"No individual subject files found for task={null_task} in {workspace_dir}")
    if args.n_subjects is not None and len(files) != args.n_subjects:
        raise SystemExit(
            f"{len(files)} fitted files in {workspace_dir}, expected {args.n_subjects} -- "
            "finish the subject fit first. Nothing merged or deleted."
        )

    out_path, ns = merge_subject_files(files, null_task, workspace_dir)
    verify_merge(out_path, ns)

    print(f"\nDeleting {ns} individual subject files...")
    for f in files:
        f.unlink()
    print(f"Done: merged into {out_path.name}, deleted {ns} individual files.")


if __name__ == "__main__":
    main()
