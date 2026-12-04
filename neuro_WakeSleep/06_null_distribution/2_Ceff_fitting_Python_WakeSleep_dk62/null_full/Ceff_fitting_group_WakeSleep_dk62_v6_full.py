#!/usr/bin/env python3
"""
================================================================================
Null-Model Group-Level Ceff Fit (Wake/Sleep, dk62, one condition) - v6
================================================================================

Group-level seed fit of the null synthetic data for one condition. Same fitting
code and settings as the real group fit
(00_TS_and_Hopf_parameters_WakeSleep_dk62/2_Ceff_fitting_Python_WakeSleep_dk62/
Ceff_fitting_group_WakeSleep_dk62_v6.py, via the symlinked
hopf_linfit_Ceff_sigma_v5.py), restricted to:
  - task {COND}_NULL_FULL (the synthetic series set up by setup_task_symlinks.py),
  - Ceffnorm = 1 only,
  - lag Tau and restart count taken from fdt.config / the environment, so the
    null matches the real fit it is compared against.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage (from this directory):
    python Ceff_fitting_group_WakeSleep_dk62_v6_full.py COND     (COND = W or N3)

Environment overrides:
    FDT_FIT_TAU             fitting lag in TRs (default fdt.config.FIT_TAU)
    FDT_FIT_NSTARTS_GROUP   group-seed restarts (default 10, as in the real group fit)

Input Files (in this directory; see setup_task_symlinks.py):
    - SC_dk62.mat
    - TS_prepro_{COND}_NULL_FULL_dk62.mat        -> ../../1_Simulate_synthetic_data/output/..._Tau_[Tau]_...
    - Freqs_{COND}_NULL_FULL_TS_prepro_dk62.mat  -> ../../1_Simulate_synthetic_data/output/..._Tau_[Tau]_...

Output File:
    - Hopf_Params_Group_{COND}_NULL_FULL_Ceffnorm_[1]_Tau_[{Tau}]_nstarts_[{N_STARTS}]_loss_[mse_norm]_dk62.mat

================================================================================
"""
from __future__ import annotations

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import os
import sys
from pathlib import Path
import numpy as np
from scipy import io as spio

from hopf_linfit_Ceff_sigma_v5 import hopf_linfit_multistart

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["W", "N3"]
_TASK = sys.argv[1] if len(sys.argv) > 1 else None
if _TASK not in VALID_TASKS:
    raise SystemExit(f"usage: {Path(__file__).name} COND   (COND one of {VALID_TASKS})")
HCP_TASKS = [f"{_TASK}_NULL_FULL"]

parcellation = "dk62"

SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"

TR = 2.0

CNORM_SET = [True]

a_fixed = -0.02
sigma_fixed = 0.05
maxC = 0.2

epsFC_Ceff = 4e-4
epsCOVtau_Ceff = 1e-4

epsFC_sigma = 8e-5
epsCOVtau_sigma = 3e-5

ERROR_TOL = 1e-4
MAX_ITER = 10000
iter_check = 50

# Fitting lag: fdt.config when importable, literal fallback for a standalone run.
try:
    from fdt.config import FIT_TAU as _DEF_TAU
except Exception:
    _DEF_TAU = 1
Tau = int(os.environ.get("FDT_FIT_TAU", _DEF_TAU))

# Multi-start parameters (group seed: 10 restarts, as in the real group fit)
N_STARTS = int(os.environ.get("FDT_FIT_NSTARTS_GROUP", 10))
RNG_SEED = 42
PERTURB_SCALE = 30
PERTURBATION = "multiplicative"

LOSS_TYPE = "mse_norm"


def main():
    C = load_connectivity(SC_file_name, SC_var_name, maxC)

    for task in HCP_TASKS:
        print(f"\n===== TASK {task}  (Tau={Tau}, group nstarts={N_STARTS}) =====")
        ts_task, f_diff_group, _, _ = load_task_data(task, parcellation)

        npar_ts = ts_task[0].shape[0]
        npar_c = C.shape[0]
        if npar_c != npar_ts:
            raise ValueError(f"Parcels mismatch: TS {npar_ts}, SC {npar_c}")
        npar = npar_c

        for cnorm in CNORM_SET:
            fileCeff = f"Hopf_Params_Group_{task}_Ceffnorm_[{int(cnorm)}]_Tau_[{Tau}]_nstarts_[{N_STARTS}]_loss_[{LOSS_TYPE}]_{parcellation}.mat"

            if Path(fileCeff).exists():
                print(f"Found existing {fileCeff}, skipping fit.")
                continue

            print(f"+ Group Ceff fit (multi-start={N_STARTS}, loss={LOSS_TYPE})...")
            Ceff_group, _, FCemp_group, FCsim_group, COVtauemp_group, COVtausim_group, error_iter_group, error_iter_FC_group, error_iter_COVtau_group = hopf_linfit_multistart(
                ts_task,
                C,
                npar,
                TR,
                f_diff_group,
                sigma_fixed,
                a_fixed,
                n_starts=N_STARTS,
                perturb_scale=PERTURB_SCALE,
                perturbation=PERTURBATION,
                rng_seed=RNG_SEED,
                loss_type=LOSS_TYPE,
                Tau=Tau,
                fit_Ceff=True,
                competitive_coupling=False,
                epsFC_Ceff=epsFC_Ceff,
                epsCOVtau_Ceff=epsCOVtau_Ceff,
                fit_sigma=False,
                sigma_reset=True,
                epsFC_sigma=epsFC_sigma,
                epsCOVtau_sigma=epsCOVtau_sigma,
                MAXiter=MAX_ITER,
                error_tol=ERROR_TOL,
                Ceff_norm=cnorm,
                maxC=maxC,
                iter_check=iter_check,
            )

            spio.savemat(
                fileCeff,
                {
                    "Ceff_group": Ceff_group,
                    "FCemp_group": FCemp_group.astype(np.float32),
                    "FCsim_group": FCsim_group.astype(np.float32),
                    "COVtauemp_group": COVtauemp_group.astype(np.float32),
                    "COVtausim_group": COVtausim_group.astype(np.float32),
                    "error_iter_group": np.array(error_iter_group),
                    "error_iter_FC_group": np.array(error_iter_FC_group),
                    "error_iter_COVtau_group": np.array(error_iter_COVtau_group),
                    "f_diff_group": f_diff_group,
                    "a_group": a_fixed * np.ones(npar, dtype=float),
                    "sigma_group": sigma_fixed * np.ones(npar, dtype=float),
                    "n_starts": N_STARTS,
                    "loss_type": LOSS_TYPE,
                },
            )
            print(f"Saved {fileCeff}")


def load_connectivity(SC_file_name: str, SC_var_name: str, maxC: float, zero_diag: bool = True) -> np.ndarray:
    sc_struct = spio.loadmat(SC_file_name)
    SC = np.asarray(sc_struct[SC_var_name], dtype=float)
    if zero_diag:
        np.fill_diagonal(SC, 0.0)
    C = SC / SC.max() * maxC
    return C


def _require_tau_tagged_input(fname: str) -> None:
    """Refuse an input not simulated at this Tau.

    The TS/Freqs inputs here are symlinks that setup_task_symlinks.py points at
    tau-tagged simulation outputs. A link left over from a run at another lag
    would otherwise be fitted silently at this one.
    """
    link = Path(fname)
    target = os.readlink(link) if link.is_symlink() else ""
    if f"_Tau_[{Tau}]_" not in target:
        raise SystemExit(
            f"{fname} -> {target or '(not a symlink)'} is not a Tau_[{Tau}] simulation. "
            f"Re-run setup_task_symlinks.py with FDT_FIT_TAU={Tau}."
        )


def load_task_data(task: str, parcellation: str) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    ts_data_file = f"TS_prepro_{task}_{parcellation}.mat"
    _require_tau_tagged_input(ts_data_file)
    ts_data = spio.loadmat(ts_data_file)
    # TS stored as MATLAB cell array: shape (1, nsub) with each element being (npar, T_sub)
    ts_cell = ts_data["ts_task_prepro"]
    ts_task = [np.asarray(ts_cell[0, i], dtype=float) for i in range(ts_cell.shape[1])]
    subject_ids = ts_data.get("subject_ids", None)

    freq_data_file = f"Freqs_{task}_TS_prepro_{parcellation}.mat"
    _require_tau_tagged_input(freq_data_file)
    freq_data = spio.loadmat(freq_data_file)
    f_diff_group = np.asarray(freq_data["f_diff_group"], dtype=float).squeeze()
    f_diff_sub = freq_data.get("f_diff_sub", None)
    if subject_ids is not None:
        subject_ids = np.array(subject_ids).squeeze()
        if subject_ids.ndim > 1:
            subject_ids = subject_ids.flatten()
    return ts_task, f_diff_group, f_diff_sub, subject_ids


if __name__ == "__main__":
    main()
