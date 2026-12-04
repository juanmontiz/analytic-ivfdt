#!/usr/bin/env python3
"""
================================================================================
Null-Model Subject-Level Ceff Fit (Wake/Sleep, ) - v6
================================================================================

Subject-level fit of the null synthetic data, seeded from the null group fit
(Ceff_fitting_group_WakeSleep_dk62_v6_full.py). A copy of the real subject fit
(00_TS_and_Hopf_parameters_WakeSleep_dk62/2_Ceff_fitting_Python_WakeSleep_dk62/
Ceff_fitting_subject_WakeSleep_dk62_v6.py) with three changes:
  - conditions are given as W / N3 and fitted as {COND}_NULL_FULL;
  - lag and restart counts default to fdt.config / the environment, so the
    null is fitted exactly like the real fit it is compared against;
  - the TS/Freqs inputs must be symlinks to Tau_[Tau]-tagged simulations
    (see setup_task_symlinks.py), or the script refuses to run.

Subjects are fitted in parallel (ProcessPoolExecutor, one BLAS thread each).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage (from this directory):
    python Ceff_fitting_subject_WakeSleep_dk62_v6_full.py COND [COND ...]   (W and/or N3)
    [--tau N] [--nstarts-sub N] [--nstarts-group N] [--workers N] [--subjects N]

Environment defaults:
    FDT_FIT_TAU             lag in TRs            (default fdt.config.FIT_TAU)
    FDT_FIT_NSTARTS         subject restarts      (default fdt.config.FIT_NSTARTS)
    FDT_FIT_NSTARTS_GROUP   group-seed restarts   (default 10)

Input Files (in this directory):
    - SC_dk62.mat
    - Hopf_Params_Group_{COND}_NULL_FULL_Ceffnorm_[1]_Tau_[Tau]_nstarts_[N_STARTS_GROUP]_loss_[mse_norm]_dk62.matat
    - TS_prepro_{COND}_NULL_FULL_dk62.matat, Freqs_{COND}_NULL_FULL_TS_prepro_dk62.matat (symlinks)

Output Files (one per subject; merge_and_cleanup.py stacks and removes them):
    - Hopf_Params_Sub_{NNN}_{COND}_NULL_FULL_Ceffnorm_[1]_Tau_[{Tau}]_Freqs_[subject]_nstarts_[{N_STARTS_SUB}]_loss_[mse_norm]_dk62.matat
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

parcellation = "dk62"

SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"

TR = 2

VALID_TASKS = ['W', 'N3']
HCP_TASKS = [f"{t}_NULL_FULL" for t in VALID_TASKS]

CNORM_SET = [True]        # --ceffnorm-both to also fit the unnormalised variant

PARAMETERS_SET = ["subject"]   # --parameters group|subject|both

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

# Lag and restart counts: fdt.config when importable (literal fallback for a
# standalone run), overridable by the same environment variables as the rest
# of the project, and by the command-line flags below.
try:
    from fdt.config import FIT_TAU as _DEF_TAU, FIT_NSTARTS as _DEF_NSTARTS
except Exception:
    _DEF_TAU, _DEF_NSTARTS = 1, 10
Tau = int(os.environ.get("FDT_FIT_TAU", _DEF_TAU))

# Multi-start parameters
RNG_SEED = 42
PERTURB_SCALE = 30
PERTURBATION = "multiplicative"

# Must match N_STARTS and LOSS_TYPE used by Ceff_fitting_group_WakeSleep__v6_full.py
N_STARTS_GROUP = int(os.environ.get("FDT_FIT_NSTARTS_GROUP", 10))
LOSS_TYPE_GROUP = "mse_norm"

# Number of random initialisations for subject-level fitting (can differ from group)
N_STARTS_SUB = int(os.environ.get("FDT_FIT_NSTARTS", _DEF_NSTARTS))

# Parallelism: None uses os.cpu_count()
# None -> SLURM_CPUS_PER_TASK if set (cluster allocation), else os.cpu_count().
# os.cpu_count() reports the NODE's cores on SLURM, not the cgroup allocation.
N_WORKERS = 5

_SUBJECT_LIMIT = [None]   # set by --subjects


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

    Defaults reproduce the configuration that produced the published fits
    (Ceffnorm=1, subject-specific frequencies, 10 restarts). Every value that
    previously required editing this file is exposed here, so the copy in the
    project tree and any working copy stay byte-identical.
    """
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1] if __doc__ else None)
    p.add_argument("task", nargs="*", default=None, choices=VALID_TASKS,
                   help="condition(s) to fit (W, N3); default both. Fitted as {COND}_NULL_FULL.")
    p.add_argument("--tau", type=int, default=Tau, help=f"lag in TRs (default {Tau})")
    p.add_argument("--nstarts-sub", type=int, default=N_STARTS_SUB,
                   help=f"subject-level restarts (default {N_STARTS_SUB})")
    p.add_argument("--nstarts-group", type=int, default=N_STARTS_GROUP,
                   help=f"restarts used for the group seed (default {N_STARTS_GROUP})")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel workers; default SLURM_CPUS_PER_TASK if set, else os.cpu_count()")
    p.add_argument("--subjects", type=int, default=None,
                   help="fit only the first N subjects (default: all)")
    p.add_argument("--ceffnorm-both", action="store_true",
                   help="also fit the unnormalised Ceff variant")
    p.add_argument("--parameters", choices=("group", "subject", "both"), default="subject",
                   help="frequency set to fit against (default subject)")
    return p.parse_args(argv)


def _resolve_workers(requested):
    if requested is not None:
        return requested
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return int(slurm)
    return os.cpu_count()


def main():
    args = _parse_args()
    global HCP_TASKS, CNORM_SET, PARAMETERS_SET, Tau, N_STARTS_SUB, N_STARTS_GROUP, N_WORKERS
    if args.task:
        HCP_TASKS = [f"{t}_NULL_FULL" for t in args.task]
    Tau = args.tau
    N_STARTS_SUB = args.nstarts_sub
    N_STARTS_GROUP = args.nstarts_group
    N_WORKERS = _resolve_workers(args.workers)
    CNORM_SET = [True, False] if args.ceffnorm_both else [True]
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
                    "Run the null group fit first (Ceff_fitting_group_WakeSleep_dk62_v6_full.py)."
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


def load_task_data(
    task: str, parcellation: str
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    ts_data_file = f"TS_prepro_{task}_{parcellation}.mat"
    _require_tau_tagged_input(ts_data_file)
    ts_data = spio.loadmat(ts_data_file)
    # TS stored as MATLAB cell array: shape (1, nsub) with each element being (npar, T_sub)
    ts_cell = ts_data["ts_task_prepro"]
    # Convert to list of 2D arrays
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
