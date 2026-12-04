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
    python Ceff_fitting_group_HCP_v6.py [TASK ...] [--tau N] [--nstarts N]
                                        [--ceffnorm 0|1|both] [--loss TYPE]
    Options not given fall back to the Configuration Parameters in this file.

Input Files (required in working directory):
    - SC_dk62HARDIFULL.mat : Structural connectivity matrix
    - TS_prepro_{TASK}_{parcellation}.mat : Preprocessed time series for each task
    - Freqs_{TASK}_TS_prepro_{parcellation}.mat : Frequency parameters for each task

Output Files (one per task and normalization setting):
    - Hopf_Params_Group_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_nstarts_[{N_STARTS}]_loss_[{LOSS_TYPE}]_{parcellation}.mat

================================================================================
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import io as spio

from hopf_linfit_Ceff_sigma_v5 import hopf_linfit_multistart

# ==============================================================================
# Configuration Parameters
# ==============================================================================

# ------------------------------------------------------------------------------
# Command-line overridable
# Values here are the defaults; any option passed on the command line wins.
# ------------------------------------------------------------------------------

HCP_TASKS = ['W', 'N3']        # positional:      python script.py W N3 N1 N2
CNORM_SET = [True, False]      # --ceffnorm       0 | 1 | both
Tau = 1                        # --tau            lag in TRs

# Multi-start: number of random initialisations (first start is always the unperturbed SC)
N_STARTS = 10                  # --nstarts

# Loss function: "mse", "mse_norm", or "pearson"
LOSS_TYPE = "mse_norm"         # --loss

# ------------------------------------------------------------------------------
# Fixed (edit here only)
# ------------------------------------------------------------------------------

parcellation = "dk62"

SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"

TR = 2.08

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

# Multi-start parameters
RNG_SEED = 42              # seed for reproducibility
PERTURB_SCALE = 30         # multiplicative: percentage std dev per element; additive: scale * ||C||_F / sqrt(N)
PERTURBATION = "multiplicative"  # "additive" or "multiplicative"


def _parse_args(argv=None):
    """Command-line overrides.

    Every option is optional: anything not given on the command line falls
    back to the value set in the Configuration Parameters section above.
    """
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[3] if __doc__ else None)
    p.add_argument("task", nargs="*", default=None,
                   help=f"task(s) to fit (default {HCP_TASKS})")
    p.add_argument("--tau", type=int, default=Tau, help=f"lag in TRs (default {Tau})")
    p.add_argument("--nstarts", type=int, default=N_STARTS,
                   help=f"group-level restarts (default {N_STARTS})")
    p.add_argument("--ceffnorm", choices=("0", "1", "both"), default=None,
                   help=f"Ceff normalisation (default CNORM_SET={CNORM_SET})")
    p.add_argument("--loss", choices=("mse", "mse_norm", "pearson"), default=LOSS_TYPE,
                   help=f"loss function (default {LOSS_TYPE})")
    return p.parse_args(argv)


def main():
    args = _parse_args()
    global HCP_TASKS, CNORM_SET, Tau, N_STARTS, LOSS_TYPE
    if args.task:
        HCP_TASKS = list(args.task)
    Tau = args.tau
    N_STARTS = args.nstarts
    LOSS_TYPE = args.loss
    if args.ceffnorm is not None:
        CNORM_SET = {"0": [False], "1": [True], "both": [True, False]}[args.ceffnorm]
    print(f"config: tasks={HCP_TASKS} tau={Tau} nstarts={N_STARTS} loss={LOSS_TYPE} "
          f"ceffnorm={[int(c) for c in CNORM_SET]}")
    C = load_connectivity(SC_file_name, SC_var_name, maxC)

    for task in HCP_TASKS:
        print(f"\n===== TASK {task} =====")
        ts_task, f_diff_group, _, _ = load_task_data(task, parcellation)

        nsub = len(ts_task)
        npar_ts = ts_task[0].shape[0]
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


def load_task_data(task: str, parcellation: str) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    ts_data_file = f"TS_prepro_{task}_{parcellation}.mat"
    ts_data = spio.loadmat(ts_data_file)
    # TS stored as MATLAB cell array: shape (1, nsub) with each element being (npar, T_sub)
    ts_cell = ts_data["ts_task_prepro"]
    # Convert to list of 2D arrays
    ts_task = [np.asarray(ts_cell[0, i], dtype=float) for i in range(ts_cell.shape[1])]
    subject_ids = ts_data.get("subject_ids", None)
    #
    freq_data_file = f"Freqs_{task}_TS_prepro_{parcellation}.mat"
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
