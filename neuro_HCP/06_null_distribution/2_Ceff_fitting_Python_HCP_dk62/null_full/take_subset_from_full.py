#!/usr/bin/env python3
"""
================================================================================
Reduced Null Run From an Existing Full-Cohort Fit
================================================================================

For a task whose null arm is already fitted and merged for the full cohort,
writes the N-subject run without refitting: takes the N subjects chosen by
../../null_subset.py out of the full merged file and saves them to ../null_N/
under the same filename merge_and_cleanup.py --n-subjects N would produce.
The per-subject fits are deterministic, so this is the same result the
N-subject fit would give (checked for REST1 at tau=3: 546 refitted subjects
bit-identical to the full merge).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    FDT_FIT_TAU=3 FDT_FIT_NSTARTS=10 python take_subset_from_full.py TASK --n-subjects N

Input:  Hopf_Params_Subjects_{TASK}_NULL_FULL_...dk62.mat (this directory)
Output: ../null_N/Hopf_Params_Subjects_{TASK}_NULL_FULL_...dk62.mat
================================================================================
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from merge_and_cleanup import (
    VALID_TASKS, CEFFNORM, TAU, FREQS, NSTARTS, LOSS, PARCELLATION, WORKSPACE_DIR,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 06_null_distribution/
from null_subset import subset_ids, subset_dir_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=VALID_TASKS)
    parser.add_argument("--n-subjects", type=int, required=True)
    args = parser.parse_args()

    name = (
        f"Hopf_Params_Subjects_{args.task}_NULL_FULL_Ceffnorm_[{CEFFNORM}]_Tau_[{TAU}]"
        f"_Freqs_[{FREQS}]_nstarts_[{NSTARTS}]_loss_[{LOSS}]_{PARCELLATION}.mat"
    )
    full_path = WORKSPACE_DIR / name
    if not full_path.exists():
        raise SystemExit(f"Missing {full_path.name} -- no full-cohort fit to take the subset from.")

    full = sio.loadmat(str(full_path))
    sid_all = np.asarray(full["subject_id"]).ravel().astype(int)
    chosen = subset_ids(len(sid_all), args.n_subjects)
    rows = np.flatnonzero(np.isin(sid_all, chosen))
    if rows.size != chosen.size:
        raise SystemExit(f"{chosen.size - rows.size} chosen subjects are missing from {full_path.name}")

    # Per-subject variables have the subject on axis 0; subject_id and n_starts
    # are stored as (1, nsub) rows by savemat.
    subset = {}
    for k, v in full.items():
        if k.startswith("__"):
            continue
        if k in ("subject_id", "n_starts"):
            subset[k] = np.asarray(v).ravel()[rows]
        else:
            subset[k] = v[rows]

    out_dir = WORKSPACE_DIR.parent / subset_dir_name(args.n_subjects)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / name
    sio.savemat(str(out_path), subset)
    print(f"{rows.size}/{sid_all.size} subjects of {full_path.name}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
