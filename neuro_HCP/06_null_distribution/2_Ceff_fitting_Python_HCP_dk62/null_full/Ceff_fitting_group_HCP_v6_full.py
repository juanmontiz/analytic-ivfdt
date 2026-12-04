#!/usr/bin/env python3
"""
================================================================================
HCP Group-Level Effective Connectivity Fitting (Hopf Model) - v6
================================================================================

Same as v4, but adds a selectable loss function via LOSS_TYPE:
  "mse"      - plain MSE (identical to v4 behaviour)
  "mse_norm" - MSE divided by mean(FCemp²) / mean(COVtauemp²); dimensionless
  "pearson"  - 1 − Pearson r of upper-triangle elements

The loss type controls both the convergence criterion and the Ceff update
residuals.  Plain MSE values are always printed alongside for reference.

Output filenames include a _loss_[TYPE] tag so runs with different loss types
do not overwrite each other.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python Ceff_fitting_group_HCP_v6.py

Input Files (required in working directory):
    - SC_dk62HARDIFULL.mat : Structural connectivity matrix
    - TS_prepro_{TASK}_{parcellation}.mat : Preprocessed time series for each task
    - Freqs_{TASK}_TS_prepro_{parcellation}.mat : Frequency parameters for each task

Output Files (one per task and normalization setting):
    - Hopf_Params_Group_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_nstarts_[{N_STARTS}]_loss_[{LOSS_TYPE}]_{parcellation}.mat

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

_VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]
_TASK = sys.argv[1] if len(sys.argv) > 1 else "REST1"
if _TASK not in _VALID_TASKS:
    raise SystemExit(f"Unknown task {_TASK!r}; must be one of {_VALID_TASKS}")

# ==============================================================================
# Configuration Parameters
# ==============================================================================

parcellation = "dk62"

SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"

TR = 0.72

HCP_TASKS = [f"{_TASK}_NULL_FULL"]

# HCP_TASKS = [
#     "EMOTION",
# ]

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

# ---------------------------------------------------------------------------
# Fitting lag and restart count. Taken from fdt.config when the package is
# importable so the null arm cannot drift from the real pipeline, with a literal
# fallback for standalone runs in the workspace (e.g. a cluster node with no repo
# checkout). Override either with the same environment variables the rest of the
# project uses:
#     FDT_FIT_TAU=3 FDT_FIT_NSTARTS_GROUP=10 python <this script> TASK
# Group restarts are a separate axis from FDT_FIT_NSTARTS (subject-level):
# the real pipeline always fits the group seed at 10 restarts regardless of
# which subject-level nstarts sweep (1/10/20) is running, so this script does
# NOT read FDT_FIT_NSTARTS -- doing so would refit a fresh group seed per
# sweep point and break the paired comparison in compare_null_nstarts_1_vs_10.py,
# whose whole premise is "only the null Ceff differs between the two arms".
# This is what makes the *_n10 duplicate of this file unnecessary: it differed
# only in its restart constant.
# ---------------------------------------------------------------------------
try:
    from fdt.config import FIT_TAU as _DEF_TAU, FIT_NSTARTS as _DEF_NSTARTS
except Exception:
    _DEF_TAU, _DEF_NSTARTS = 2, 1
Tau = int(os.environ.get("FDT_FIT_TAU", _DEF_TAU))

# Multi-start parameters
N_STARTS = int(os.environ.get("FDT_FIT_NSTARTS_GROUP", 10))               # number of random initialisations (first start is always the unperturbed SC)
RNG_SEED = 42              # seed for reproducibility
PERTURB_SCALE = 30         # multiplicative: percentage std dev per element; additive: scale * ||C||_F / sqrt(N)
PERTURBATION = "multiplicative"  # "additive" or "multiplicative"

# Loss function: "mse", "mse_norm", or "pearson"
LOSS_TYPE = "mse_norm"


def main():
    C = load_connectivity(SC_file_name, SC_var_name, maxC)

    for task in HCP_TASKS:
        print(f"\n===== TASK {task} =====")
        ts_task, f_diff_group, _, _ = load_task_data(task, parcellation)

        nsub, npar_ts, Tmax = ts_task.shape
        npar_c = C.shape[0]
        if npar_c != npar_ts:
            raise ValueError(f"Parcels mismatch: TS {npar_ts}, SC {npar_c}")
        npar = npar_c

        for cnorm in CNORM_SET:
            print(f"ceff_norm={cnorm}")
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


def load_task_data(task: str, parcellation: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    ts_data_file = f"TS_prepro_{task}_{parcellation}.mat"
    _require_tau_tagged_input(ts_data_file)
    ts_data = spio.loadmat(ts_data_file)
    ts_task = np.asarray(ts_data["ts_task_prepro"], dtype=float)
    subject_ids = ts_data.get("subject_ids", None)
    #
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
