#!/usr/bin/env python3
"""
================================================================================
HCP Subject-Level Effective Connectivity Fitting (Hopf Model) - v6
================================================================================

Same as v5.1, but parallelises the subject loop using ProcessPoolExecutor.

OPENBLAS_NUM_THREADS / OMP_NUM_THREADS / MKL_NUM_THREADS are forced to 1
before numpy is imported so that each worker uses a single BLAS thread.
The matrices are 124×124 (2*dk62); at that size BLAS threading adds overhead
rather than speedup, and single-threaded workers avoid the fork/OpenBLAS
deadlock hazard.

New configuration parameter:
    N_WORKERS — number of parallel worker processes (None = os.cpu_count())

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python Ceff_fitting_subject_HCP_v6.py

Prerequisites:
    - Run Ceff_fitting_group_HCP_v6.py first to generate the v6 group-level seed Ceff

Input Files (required in working directory):
    - SC_dk62HARDIFULL.mat : Structural connectivity matrix
    - Hopf_Params_Group_{TASK}_Ceffnorm_[*]_Tau_[*]_nstarts_[N_STARTS_GROUP]_loss_[LOSS_TYPE_GROUP]_{parcellation}.mat
    - TS_prepro_{TASK}_{parcellation}.mat : Preprocessed time series for each task
    - Freqs_{TASK}_TS_prepro_{parcellation}.mat : Frequency parameters for each task

Output Files (one per subject, task, and normalization setting):
    - Hopf_Params_Sub_{NNN}_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_Freqs_[{group|subject}]_nstarts_[{N_STARTS_SUB}]_loss_[{LOSS_TYPE}]_{parcellation}.mat

================================================================================
"""
from __future__ import annotations
import os
import sys
import time

# Must be set before numpy/scipy are imported so child processes inherit them.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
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

HCP_TASKS = ['W', 'N3']        # positional:      python script.py W N3
CNORM_SET = [True, False]            # --ceffnorm       0 | 1 | both   (--ceffnorm-both = both)
PARAMETERS_SET = ["subject"]   # --parameters     group | subject | both
Tau = 1                        # --tau            lag in TRs

# Must match N_STARTS used when running Ceff_fitting_group_HCP_v6.py
N_STARTS_GROUP = 10            # --nstarts-group

# Number of random initialisations for subject-level fitting (can differ from group)
N_STARTS_SUB = 10              # --nstarts-sub

# Parallelism (--workers). Resolution order: --workers > N_WORKERS >
# SLURM_CPUS_PER_TASK > os.cpu_count(). Set None to use SLURM/cpu_count.
# os.cpu_count() reports the NODE's cores on SLURM, not the cgroup allocation.
N_WORKERS = 15                  # --workers

_SUBJECT_LIMIT = [None]        # --subjects N     fit only first N subjects (None = all)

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
RNG_SEED = 42
PERTURB_SCALE = 30
PERTURBATION = "multiplicative"

# Must match LOSS_TYPE used when running Ceff_fitting_group_HCP_v6.py
LOSS_TYPE_GROUP = "mse_norm"


# ==============================================================================
# Worker (module-level so it is picklable by ProcessPoolExecutor)
# ==============================================================================

def _fit_subject(job: dict) -> tuple[str, str]:
    """Fit Ceff for one subject. Returns (fileCeff, status) where status is
    'skipped' or 'saved'. All verbose output is written to logs/<stem>.log."""
    fileCeff = job["fileCeff"]
    if Path(fileCeff).exists():
        return fileCeff, "skipped"

    Path("logs").mkdir(exist_ok=True)
    log_file = open(Path("logs") / (Path(fileCeff).stem + ".log"), "w", buffering=1)
    _orig_stdout = sys.stdout
    sys.stdout = log_file
    try:
        sub        = job["sub"]
        sid        = job["sid"]
        ts_sub     = job["ts_sub"]
        Ceff_group = job["Ceff_group"]
        f_diff_aux = job["f_diff_aux"]
        cnorm      = job["cnorm"]
        parameters = job["parameters"]
        p          = job["params"]

        print(f"-- Subject {sub + 1} (id={sid}) | params={parameters} | ceff_norm={cnorm}")

        result = hopf_linfit_multistart(
            ts_sub,
            Ceff_group,
            p["npar"],
            p["TR"],
            f_diff_aux,
            p["sigma_fixed"],
            p["a_fixed"],
            n_starts=p["N_STARTS_SUB"],
            perturb_scale=p["PERTURB_SCALE"],
            perturbation=p["PERTURBATION"],
            rng_seed=p["RNG_SEED"] + sub,
            loss_type=p["LOSS_TYPE_GROUP"],
            Tau=p["Tau"],
            fit_Ceff=True,
            competitive_coupling=False,
            epsFC_Ceff=p["epsFC_Ceff"],
            epsCOVtau_Ceff=p["epsCOVtau_Ceff"],
            fit_sigma=False,
            sigma_reset=True,
            epsFC_sigma=p["epsFC_sigma"],
            epsCOVtau_sigma=p["epsCOVtau_sigma"],
            MAXiter=p["MAX_ITER"],
            error_tol=p["ERROR_TOL"],
            Ceff_norm=cnorm,
            maxC=p["maxC"],
            iter_check=p["iter_check"],
        )

        (Ceff_sub, _, FCemp_sub, FCsim_sub,
         COVtauemp_sub, COVtausim_sub,
         error_iter_sub, error_iter_FC_sub, error_iter_COVtau_sub) = result

        error_iter_sub_mat        = np.full(300, np.nan, dtype=float)
        error_iter_FC_sub_mat     = np.full(300, np.nan, dtype=float)
        error_iter_COVtau_sub_mat = np.full(300, np.nan, dtype=float)
        nerr = min(300, len(error_iter_sub))
        if nerr:
            error_iter_sub_mat[:nerr]        = np.asarray(error_iter_sub[:nerr],        dtype=float)
            error_iter_FC_sub_mat[:nerr]     = np.asarray(error_iter_FC_sub[:nerr],     dtype=float)
            error_iter_COVtau_sub_mat[:nerr] = np.asarray(error_iter_COVtau_sub[:nerr], dtype=float)

        spio.savemat(
            fileCeff,
            {
                "Ceff_sub":              Ceff_sub,
                "FCemp_sub":             FCemp_sub.astype(np.float32),
                "FCsim_sub":             FCsim_sub.astype(np.float32),
                "COVtauemp_sub":         COVtauemp_sub.astype(np.float32),
                "COVtausim_sub":         COVtausim_sub.astype(np.float32),
                "error_iter_sub":        error_iter_sub_mat,
                "error_iter_FC_sub":     error_iter_FC_sub_mat,
                "error_iter_COVtau_sub": error_iter_COVtau_sub_mat,
                "f_diff_sub":            f_diff_aux,
                "a_sub":                 p["a_fixed"]     * np.ones(p["npar"], dtype=float),
                "sigma_sub":             p["sigma_fixed"] * np.ones(p["npar"], dtype=float),
                "subject_id":            sid,
                "n_starts":              p["N_STARTS_SUB"],
                "loss_type":             p["LOSS_TYPE_GROUP"],
            },
        )
        return fileCeff, "saved"
    finally:
        sys.stdout = _orig_stdout
        log_file.flush()
        log_file.close()


# ==============================================================================
# Main
# ==============================================================================

def _parse_args(argv=None):
    """Command-line overrides.

    Every option is optional: anything not given on the command line falls
    back to the value set in the Configuration Parameters section above.
    """
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1] if __doc__ else None)
    p.add_argument("task", nargs="*", default=None,
                   help=f"task(s) to fit (default {HCP_TASKS}). One task per job for cluster arrays.")
    p.add_argument("--tau", type=int, default=Tau, help=f"lag in TRs (default {Tau})")
    p.add_argument("--nstarts-sub", type=int, default=N_STARTS_SUB,
                   help=f"subject-level restarts (default {N_STARTS_SUB})")
    p.add_argument("--nstarts-group", type=int, default=N_STARTS_GROUP,
                   help=f"restarts used for the group seed (default {N_STARTS_GROUP})")
    p.add_argument("--workers", type=int, default=None,
                   help=f"parallel workers (default N_WORKERS={N_WORKERS}; if None, "
                        "SLURM_CPUS_PER_TASK if set, else os.cpu_count())")
    p.add_argument("--subjects", type=int, default=None,
                   help="fit only the first N subjects (default: all)")
    p.add_argument("--ceffnorm", choices=("0", "1", "both"), default=None,
                   help=f"Ceff normalisation (default CNORM_SET={CNORM_SET})")
    p.add_argument("--ceffnorm-both", action="store_true",
                   help="alias for --ceffnorm both")
    p.add_argument("--parameters", choices=("group", "subject", "both"), default=None,
                   help=f"frequency set to fit against (default PARAMETERS_SET={PARAMETERS_SET})")
    return p.parse_args(argv)


def _resolve_workers(requested):
    if requested is not None:
        return requested
    if N_WORKERS is not None:
        return N_WORKERS
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return int(slurm)
    return os.cpu_count()


def main():
    args = _parse_args()
    global HCP_TASKS, CNORM_SET, PARAMETERS_SET, Tau, N_STARTS_SUB, N_STARTS_GROUP, N_WORKERS
    if args.task:
        HCP_TASKS = list(args.task)
    Tau = args.tau
    N_STARTS_SUB = args.nstarts_sub
    N_STARTS_GROUP = args.nstarts_group
    N_WORKERS = _resolve_workers(args.workers)
    ceffnorm = "both" if args.ceffnorm_both else args.ceffnorm
    if ceffnorm is not None:
        CNORM_SET = {"0": [False], "1": [True], "both": [True, False]}[ceffnorm]
    if args.parameters is not None:
        PARAMETERS_SET = ["group", "subject"] if args.parameters == "both" else [args.parameters]
    print(f"config: tasks={HCP_TASKS} tau={Tau} nstarts_sub={N_STARTS_SUB} "
          f"nstarts_group={N_STARTS_GROUP} workers={N_WORKERS} "
          f"ceffnorm={[int(c) for c in CNORM_SET]} parameters={PARAMETERS_SET}"
          + (f" subjects<={args.subjects}" if args.subjects else ""))
    _SUBJECT_LIMIT[0] = args.subjects
    C = load_connectivity(SC_file_name, SC_var_name, maxC)

    # Parameters that are identical for every subject.
    fixed_params = dict(
        TR=TR, a_fixed=a_fixed, sigma_fixed=sigma_fixed, maxC=maxC,
        epsFC_Ceff=epsFC_Ceff, epsCOVtau_Ceff=epsCOVtau_Ceff,
        epsFC_sigma=epsFC_sigma, epsCOVtau_sigma=epsCOVtau_sigma,
        ERROR_TOL=ERROR_TOL, MAX_ITER=MAX_ITER, iter_check=iter_check,
        Tau=Tau, RNG_SEED=RNG_SEED, PERTURB_SCALE=PERTURB_SCALE,
        PERTURBATION=PERTURBATION, N_STARTS_GROUP=N_STARTS_GROUP,
        N_STARTS_SUB=N_STARTS_SUB,
        LOSS_TYPE_GROUP=LOSS_TYPE_GROUP,
        npar=C.shape[0],  # updated after TS load below
    )

    n_workers = N_WORKERS or os.cpu_count()

    for task in HCP_TASKS:
        print(f"\n===== TASK {task} =====")
        ts_task, f_diff_group, f_diff_sub, subject_ids = load_task_data(task, parcellation)

        nsub = len(ts_task)
        if _SUBJECT_LIMIT[0] is not None:
            nsub = min(nsub, _SUBJECT_LIMIT[0])
        npar_ts = ts_task[0].shape[0]
        npar_c = C.shape[0]
        if npar_c != npar_ts:
            raise ValueError(f"Parcels mismatch: TS {npar_ts}, SC {npar_c}")
        npar = npar_c
        fixed_params["npar"] = npar

        for cnorm in CNORM_SET:
            fileCeff_group = (
                f"Hopf_Params_Group_{task}_Ceffnorm_[{int(cnorm)}]_Tau_[{Tau}]"
                f"_nstarts_[{N_STARTS_GROUP}]_loss_[{LOSS_TYPE_GROUP}]_{parcellation}.mat"
            )
            if not Path(fileCeff_group).exists():
                raise FileNotFoundError(
                    f"Missing group seed file: {fileCeff_group}. "
                    "Run group fitting first (Ceff_fitting_group_HCP_v6.py)."
                )
            Ceff_group = np.asarray(spio.loadmat(fileCeff_group)["Ceff_group"], dtype=float)

            for parameters in PARAMETERS_SET:
                print(f"\n  -- cnorm={cnorm}, parameters={parameters}")

                # Build one job dict per subject.
                jobs = []
                for sub in range(nsub):
                    sid = subject_ids[sub] if subject_ids is not None else sub
                    if isinstance(sid, np.ndarray):
                        sid = sid.item() if sid.size == 1 else sid.flatten()[0]

                    fileCeff = (
                        f"Hopf_Params_Sub_{sub + 1:03d}_{task}"
                        f"_Ceffnorm_[{int(cnorm)}]_Tau_[{Tau}]_Freqs_[{parameters}]"
                        f"_nstarts_[{N_STARTS_SUB}]_loss_[{LOSS_TYPE_GROUP}]_{parcellation}.mat"
                    )

                    if parameters == "group":
                        f_diff_aux = f_diff_group
                    else:
                        if f_diff_sub is None:
                            raise ValueError(
                                'Task MAT file does not contain "f_diff_sub" '
                                'but parameters="subject" was requested.'
                            )
                        f_diff_aux = np.asarray(f_diff_sub[sub, :], dtype=float).squeeze()

                    jobs.append({
                        "sub":        sub,
                        "sid":        sid,
                        "ts_sub":     ts_task[sub],
                        "Ceff_group": Ceff_group,
                        "f_diff_aux": f_diff_aux,
                        "fileCeff":   fileCeff,
                        "cnorm":      cnorm,
                        "parameters": parameters,
                        "params":     fixed_params,
                    })

                n_skip = sum(1 for j in jobs if Path(j["fileCeff"]).exists())
                n_run  = len(jobs) - n_skip
                print(
                    f"  Dispatching {nsub} subjects to {n_workers} workers "
                    f"({n_skip} already done, {n_run} to compute)..."
                )

                wall_start = time.time()
                with ProcessPoolExecutor(max_workers=n_workers) as executor:
                    futures = {executor.submit(_fit_subject, job): job["sub"] for job in jobs}
                    n_done = 0
                    n_computed = 0
                    w = len(str(nsub))
                    for future in as_completed(futures):
                        fileCeff, status = future.result()
                        n_done += 1
                        elapsed = time.time() - wall_start
                        if status == "saved":
                            n_computed += 1
                        if n_computed > 0 and n_run > 0:
                            eta = (n_run - n_computed) / (n_computed / elapsed)
                            eta_str = f"~{eta:.0f}s remaining"
                        else:
                            eta_str = "..."
                        print(
                            f"  [{n_done:{w}d}/{nsub}] {status:<7}  "
                            f"{Path(fileCeff).name}  |  "
                            f"{elapsed:.0f}s elapsed  {eta_str}"
                        )
                elapsed_total = time.time() - wall_start
                n_skipped = n_done - n_computed
                print(f"  Done: {n_computed} computed, {n_skipped} skipped. Wall time: {elapsed_total:.0f}s\n")


# ==============================================================================
# Helpers (unchanged from v5)
# ==============================================================================

def load_connectivity(
    SC_file_name: str, SC_var_name: str, maxC: float, zero_diag: bool = True
) -> np.ndarray:
    sc_struct = spio.loadmat(SC_file_name)
    SC = np.asarray(sc_struct[SC_var_name], dtype=float)
    if zero_diag:
        np.fill_diagonal(SC, 0.0)
    C = SC / SC.max() * maxC
    return C


def load_task_data(
    task: str, parcellation: str
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    ts_data_file = f"TS_prepro_{task}_{parcellation}.mat"
    ts_data = spio.loadmat(ts_data_file)
    # TS stored as MATLAB cell array: shape (1, nsub) with each element being (npar, T_sub)
    ts_cell = ts_data["ts_task_prepro"]
    # Convert to list of 2D arrays
    ts_task = [np.asarray(ts_cell[0, i], dtype=float) for i in range(ts_cell.shape[1])]
    subject_ids = ts_data.get("subject_ids", None)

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
