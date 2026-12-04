#!/usr/bin/env python3
"""
================================================================================
Null-Model Workspace Symlink Setup (Wake/Sleep, dk62, one condition)
================================================================================

Links one condition's synthetic TS_prepro/Freqs files (from
simulate_null_hopf_full.py / write_null_freqs_full.py) into this null_full/
fitting workspace, under the untagged names the fitting scripts read, pointing
at the simulation outputs for the current FIT_TAU (fdt.config / FDT_FIT_TAU):
    - TS_prepro_{COND}_NULL_FULL_dk62.mat -> .../TS_prepro_{COND}_NULL_FULL_Tau_[FIT_TAU]_dk62.mat
    - Freqs_{COND}_NULL_FULL_TS_prepro_dk62.mat -> .../Freqs_{COND}_NULL_FULL_Tau_[FIT_TAU]_TS_prepro_dk62.mat
The fitting scripts refuse a link whose target is not tagged with their own Tau.

Filenames are condition-tagged, so W and N3 coexist in this workspace. The
SC_dk62.mat / hopf_int.py / hopf_linfit_Ceff_sigma_v5.py links are
condition-independent and already present; this script only checks them.

Adapted from the HCP version (FDT_Neuro_LinHopf_HCP/06_null_distribution/).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python setup_task_symlinks.py COND        (COND = W or N3)

Prerequisites:
    - Run simulate_null_hopf_full.py and write_null_freqs_full.py for COND first.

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

from fdt.config import FIT_TAU

VALID_TASKS = ["W", "N3"]
PARCELLATION = "dk62"

WORKSPACE_DIR = Path(__file__).resolve().parent
SIM_OUTPUT_DIR = WORKSPACE_DIR.parent.parent / "1_Simulate_synthetic_data" / "output"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=VALID_TASKS)
    task = parser.parse_args().task

    for fname, src_name in (
        (f"TS_prepro_{task}_NULL_FULL_{PARCELLATION}.mat",
         f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_{PARCELLATION}.mat"),
        (f"Freqs_{task}_NULL_FULL_TS_prepro_{PARCELLATION}.mat",
         f"Freqs_{task}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_{PARCELLATION}.mat"),
    ):
        src = SIM_OUTPUT_DIR / src_name
        if not src.exists():
            raise SystemExit(
                f"Missing {src} -- run simulate_null_hopf_full.py and "
                f"write_null_freqs_full.py for {task} at FDT_FIT_TAU={FIT_TAU} first."
            )
        dst = WORKSPACE_DIR / fname
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        rel_target = Path("..") / ".." / "1_Simulate_synthetic_data" / "output" / src_name
        dst.symlink_to(rel_target)
        print(f"Linked {dst.name} -> {rel_target}")

    for fname in ("hopf_linfit_Ceff_sigma_v5.py", "hopf_int.py", "SC_dk62HARDIFULL.mat"):
        if not (WORKSPACE_DIR / fname).exists():
            raise SystemExit(
                f"Missing condition-independent link {fname} in {WORKSPACE_DIR} -- "
                "workspace was not set up correctly."
            )

    print(f"\nWorkspace ready for {task} (Tau_[{FIT_TAU}]).")


if __name__ == "__main__":
    main()
