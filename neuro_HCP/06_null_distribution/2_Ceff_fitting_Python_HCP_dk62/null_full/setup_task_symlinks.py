#!/usr/bin/env python3
"""
================================================================================
Null-Model Task Workspace Symlink Setup - v1
================================================================================

Symlinks a given task's synthetic TS_prepro/Freqs files (produced by
simulate_null_hopf_full.py / write_null_freqs_full.py) into this shared
null_full/ fitting workspace. The SC/hopf_int/hopf_linfit_Ceff_sigma_v5
symlinks are task-independent and only need to be created once (already
present from the REST1 pilot setup).

Multiple tasks' TS/Freqs files can coexist here simultaneously, since
filenames are already task-tagged (TS_prepro_{TASK}_NULL_FULL_dk62.mat) and
so are the fitting scripts' output filenames -- no collision between tasks
sharing this one workspace directory.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python setup_task_symlinks.py [TASK]   (TASK defaults to REST1)

Prerequisites:
    - Run simulate_null_hopf_full.py and write_null_freqs_full.py for TASK first.

Output: two symlinks created (or refreshed) in this directory, under the
untagged names the fitting scripts read, pointing at the simulation outputs
for the current FIT_TAU (fdt.config / FDT_FIT_TAU):
    - TS_prepro_{TASK}_NULL_FULL_dk62.mat -> .../TS_prepro_{TASK}_NULL_FULL_Tau_[FIT_TAU]_dk62.mat
    - Freqs_{TASK}_NULL_FULL_TS_prepro_dk62.mat -> .../Freqs_{TASK}_NULL_FULL_Tau_[FIT_TAU]_TS_prepro_dk62.mat
The fitting scripts refuse a link whose target is not tagged with their own Tau.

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

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]

WORKSPACE_DIR = Path(__file__).resolve().parent
SIM_OUTPUT_DIR = WORKSPACE_DIR.parent.parent / "1_Simulate_synthetic_data" / "output"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    args = parser.parse_args()
    task = args.task

    for fname, src_name in (
        (f"TS_prepro_{task}_NULL_FULL_dk62.mat",
         f"TS_prepro_{task}_NULL_FULL_Tau_[{FIT_TAU}]_dk62.mat"),
        (f"Freqs_{task}_NULL_FULL_TS_prepro_dk62.mat",
         f"Freqs_{task}_NULL_FULL_Tau_[{FIT_TAU}]_TS_prepro_dk62.mat"),
    ):
        src = SIM_OUTPUT_DIR / src_name
        if not src.exists():
            raise SystemExit(
                f"Missing {src} -- run simulate_null_hopf_full.py and "
                f"write_null_freqs_full.py for task={task} at FDT_FIT_TAU={FIT_TAU} first."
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
                f"Missing task-independent symlink {fname} in {WORKSPACE_DIR} -- "
                "workspace was not set up correctly."
            )

    print(f"\nWorkspace ready for task={task}.")


if __name__ == "__main__":
    main()
