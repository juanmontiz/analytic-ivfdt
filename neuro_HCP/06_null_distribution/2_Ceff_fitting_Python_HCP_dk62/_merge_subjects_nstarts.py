#!/usr/bin/env python3
"""
Merge Hopf parameter files across subjects for each task.

Configuration options at the top of this script:
    - Ceffnorm: True (1) or False (0)
    - Freqs: 'group' or 'subject'
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break


import os
import glob
import re
import numpy as np
import scipy.io as sio

# =============================================================================
# CONFIGURATION
# =============================================================================
PARCELLATION = 'dk62'
CEFFNORM = True   # True -> Ceffnorm_[1], False -> Ceffnorm_[0]
FREQS = 'subject'  # 'group' or 'subject'
NSTARTS = 10  # Number of random starts
LOSS = 'mse_norm'
# Fitting lag. Taken from fdt.config when the package is importable, so the
# merge cannot drift from the rest of the pipeline; falls back to a literal when
# this script is run standalone in the data directory (e.g. on a cluster node
# with no repo checkout). Override on the command line with --tau.
try:
    from fdt.config import FIT_TAU as _DEFAULT_TAU
except Exception:
    _DEFAULT_TAU = 2
TAU = _DEFAULT_TAU
# =============================================================================

# Map config to filename patterns
ceffnorm_val = 1 if CEFFNORM else 0
freqs_val = FREQS.lower()
assert freqs_val in ['group', 'subject'], "FREQS must be 'group' or 'subject'"
nstarts_val = NSTARTS
loss_val = LOSS

# Variables to merge
VARIABLES = [
    'FCemp_sub', 'FCsim_sub',
    'COVtauemp_sub', 'COVtausim_sub',
    'error_iter_sub', 'error_iter_FC_sub', 'error_iter_COVtau_sub',
    'Ceff_sub', 'f_diff_sub', 'a_sub', 'sigma_sub', 'subject_id',
    'loss_type', 'n_starts'
]

# Task folders in current directory
TASKS = ['EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'REST1', 'SOCIAL', 'WM']

# Current directory
BASE_DIR = './'

def get_subject_files(task, ceffnorm, freqs, nstarts, loss, tau):
    """Get all subject files for a given task and options."""
    pattern = os.path.join(BASE_DIR, f"Hopf*_Sub_*{task}*_{PARCELLATION}.mat")
    all_files = glob.glob(pattern)

    ceff_str = f"Ceffnorm_[{ceffnorm}]"
    freqs_str = f"Freqs_[{freqs}]"
    nstarts_str = f"nstarts_[{nstarts}]"
    loss_str = f"loss_[{loss}]"
    # Tau must be filtered too. Without it, per-subject fits at different lags
    # sitting in the same directory are silently merged into one file.
    tau_str = f"Tau_[{tau}]"
    files = [f for f in all_files
             if ceff_str in f and freqs_str in f and nstarts_str in f
             and loss_str in f and tau_str in f]
    
    def extract_sub_num(f):
        match = re.search(r'Sub_(\d+)', f)
        return int(match.group(1)) if match else 0
    
    files.sort(key=extract_sub_num)
    return files


def merge_subject_files(files, task, ceffnorm, freqs, nstarts, loss, tau):
    """Merge all subject files into a single file with NSUB as first dimension."""
    if not files:
        print(f"  No files found for task={task}, Ceffnorm={ceffnorm}, Freqs={freqs}, NSTARTS={nstarts}, LOSS={loss}.")
        return
    
    ns = len(files)
    print(f"  Found {ns} subject files for task={task}")
    
    # Load first file to get shapes and initialize arrays
    first_data = sio.loadmat(files[0])

    merged = {}
    for var in VARIABLES:
        if var not in first_data:
            print(f"  Warning: {var} not found in files")
            continue
        arr = np.squeeze(first_data[var])
        shape = (ns,) + arr.shape
        merged[var] = np.empty(shape, dtype=arr.dtype)
        merged[var][0] = arr

    # Load remaining files
    for i, f in enumerate(files[1:], start=1):
        if i % 100 == 0:
            print(f"    Loaded {i}/{ns} subjects...")
        data = sio.loadmat(f)
        for var in VARIABLES:
            if var in merged:
                merged[var][i] = np.squeeze(data[var])
    
    # Build output filename
    ceff_str = 1 if ceffnorm else 0
    out_name = f"Hopf_Params_Subjects_{task}_Ceffnorm_[{ceff_str}]_Tau_[{tau}]_Freqs_[{freqs}]_nstarts_[{nstarts}]_loss_[{loss}]_{PARCELLATION}.mat"
    out_path = os.path.join(BASE_DIR, out_name)
    
    sio.savemat(out_path, merged)
    print(f"  Saved: {out_name} with NSUB={ns}")
    
    for var, arr in merged.items():
        print(f"    {var}: {arr.shape}")


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Merge per-subject Hopf parameter files into one file per task.")
    p.add_argument('--tau', type=int, default=TAU,
                   help=f'fitting lag to merge (default: {TAU})')
    p.add_argument('--nstarts', type=int, default=nstarts_val,
                   help=f'restart count to merge (default: {nstarts_val})')
    p.add_argument('--loss', default=loss_val, help=f'loss tag (default: {loss_val})')
    p.add_argument('--freqs', default=freqs_val, choices=['group', 'subject'])
    p.add_argument('--ceffnorm', type=int, default=ceffnorm_val, choices=[0, 1])
    p.add_argument('tasks', nargs='*', default=TASKS,
                   help='tasks to merge (default: all 8)')
    return p.parse_args()


def main():
    args = _parse_args()
    print("=" * 70)
    print(f"Merging Hopf parameter files")
    print(f"  Ceffnorm: {args.ceffnorm}")
    print(f"  Freqs: {args.freqs}")
    print(f"  Tau: {args.tau}")
    print(f"  NSTARTS: {args.nstarts}")
    print(f"  LOSS: {args.loss}")
    print("=" * 70)

    for task in args.tasks:
        print(f"\nProcessing task: {task}")
        files = get_subject_files(task, args.ceffnorm, args.freqs, args.nstarts,
                                  args.loss, args.tau)
        merge_subject_files(files, task, args.ceffnorm, args.freqs, args.nstarts,
                            args.loss, args.tau)
    
    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == '__main__':
    main()
