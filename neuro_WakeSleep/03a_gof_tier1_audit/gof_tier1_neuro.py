"""Harmonized Tier-1 GoF recompute for neuro (2026-08-26-harmonized-gof-tier1).
Internal audit / regression-check only. Read-only against existing neuro
artifacts; writes only under 03a_gof_tier1_audit/output/.

2026-09-03: the full-off-diagonal convention this audit introduced was
promoted into the primary pipeline (02_gof_fixed_lag/, 03_gof_independent_lag/)
via the shared fdt/gof_metrics.py module (imported below,
replacing this directory's own local gof_metrics.py copy, now superseded --
see that file's docstring). This script's role changed from "shows the
corrected number differs from the legacy one" to "confirms the primary
pipeline's saved output matches an independent from-raw-.mat recompute" --
r_COVtau and r_COVtau_legacy below are now expected to agree, not differ."""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

from pathlib import Path

import numpy as np
import scipy.io as sio

PROJECT_DIR = Path(__file__).resolve().parents[1]
GOF_REPORTS_DIR = PROJECT_DIR / "02_gof_fixed_lag" / "output"
MAT_DIR = PROJECT_DIR / "Hopf_params_subjects_WakeSleep"
INDEP_LAG_DIR = PROJECT_DIR / "03_gof_independent_lag" / "output"

from fdt import gof_metrics
from fdt.config import FIT_TAU, FIT_TAG, require_file

TASKS = ['W', 'N3']
PARCELLATION = 'dk62'



def legacy_gof_path(task, ceffnorm=1, tau=FIT_TAU, freqs_type="subject"):
    return GOF_REPORTS_DIR / f"GoF_{task}_Ceffnorm[{ceffnorm}]_Tau[{tau}]_Freqs[{freqs_type}]_{FIT_TAG}.npz"


def mat_path(task, ceffnorm=1, tau=FIT_TAU, freqs_type="subject"):
    return MAT_DIR / f"Hopf_Params_Subjects_{task}_Ceffnorm_[{ceffnorm}]_Tau_[{tau}]_Freqs_[{freqs_type}]_{FIT_TAG}_{PARCELLATION}.mat"


def load_legacy_replica(task, ceffnorm=1, tau=FIT_TAU, freqs_type="subject"):
    """Re-tabulate already-published r_FC_group/r_COVtau_group unchanged —
    continuity/sanity-check baseline, not a new computation."""
    path = require_file(legacy_gof_path(task, ceffnorm, tau, freqs_type),
                    "02_gof_fixed_lag/")
    with np.load(path) as npz:
        return {
            "r_FC_legacy": float(npz["r_FC_group"]),
            "r_COVtau_legacy": float(npz["r_COVtau_group"]),
            "n_subjects": int(npz["n_subjects"]),
        }


def compute_full_offdiag_from_raw(task, ceffnorm=1, tau=FIT_TAU, freqs_type="subject"):
    """Recompute r_FC/r_COVtau with the full off-diagonal mask from raw
    per-subject matrices, group-averaging matrices first (same aggregation
    the main notebook already uses for its published group r)."""
    mat = sio.loadmat(require_file(mat_path(task, ceffnorm, tau, freqs_type),
                               "the Ceff fitting stage, then link the merged file into Hopf_params_subjects_WakeSleep/"))
    fc_emp = np.nanmean(mat["FCemp_sub"].astype(np.float64), axis=0)
    fc_sim = np.nanmean(mat["FCsim_sub"].astype(np.float64), axis=0)
    covtau_emp = np.nanmean(mat["COVtauemp_sub"].astype(np.float64), axis=0)
    covtau_sim = np.nanmean(mat["COVtausim_sub"].astype(np.float64), axis=0)

    n = fc_emp.shape[0]
    mask = gof_metrics.full_offdiag_mask(n)

    return {
        "r_FC": gof_metrics.pearson_r_masked(fc_emp, fc_sim, mask),
        "r_COVtau": gof_metrics.pearson_r_masked(covtau_emp, covtau_sim, mask),
        "mse_FC": gof_metrics.mse_masked(fc_emp, fc_sim, mask),
        "mse_COVtau": gof_metrics.mse_masked(covtau_emp, covtau_sim, mask),
        "rmse_FC": gof_metrics.rmse_masked(fc_emp, fc_sim, mask),
        "rmse_COVtau": gof_metrics.rmse_masked(covtau_emp, covtau_sim, mask),
        "n_subjects": int(mat["FCemp_sub"].shape[0]),
    }


def load_independent_lag(task):
    """Re-tabulate the already-computed independent-lag test (INDEP_TAU, never
    seen by the fit at FIT_TAU) -- no new computation, subject-level median
    of an existing per-subject artifact."""
    path = require_file(INDEP_LAG_DIR / f"independent_lag_{task}_Tau_[{FIT_TAU}]_{FIT_TAG}.npz",
                    "03_gof_independent_lag/compute_independent_lag_gof.py")
    with np.load(path, allow_pickle=True) as npz:
        return {
            "tau_indep": int(npz["tau_indep"]),
            "r_COVtau_indep": float(np.median(npz["r_covtau_indep_sub"])),
        }


def compute_tier1_neuro(task, ceffnorm=1, tau=FIT_TAU, freqs_type="subject"):
    legacy = load_legacy_replica(task, ceffnorm, tau, freqs_type)
    full = compute_full_offdiag_from_raw(task, ceffnorm, tau, freqs_type)
    indep = load_independent_lag(task)
    return {
        "domain": "neuro",
        "task": task,
        "ceffnorm": ceffnorm,
        "tau": tau,
        "freqs_type": freqs_type,
        "n_subjects": legacy["n_subjects"],
        "r_FC": full["r_FC"],
        "r_COVtau": full["r_COVtau"],
        "mse_FC": full["mse_FC"],
        "mse_COVtau": full["mse_COVtau"],
        "rmse_FC": full["rmse_FC"],
        "rmse_COVtau": full["rmse_COVtau"],
        "r_FC_legacy": legacy["r_FC_legacy"],
        "r_COVtau_legacy": legacy["r_COVtau_legacy"],
        "tau_indep": indep["tau_indep"],
        "r_COVtau_indep": indep["r_COVtau_indep"],
    }


def _write_report(results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"gof_tier1_neuro_{FIT_TAG}.npz"
    np.savez(
        npz_path,
        task=np.array([r["task"] for r in results]),
        tau=np.array([r["tau"] for r in results]),
        n_subjects=np.array([r["n_subjects"] for r in results]),
        r_FC=np.array([r["r_FC"] for r in results]),
        r_COVtau=np.array([r["r_COVtau"] for r in results]),
        mse_FC=np.array([r["mse_FC"] for r in results]),
        mse_COVtau=np.array([r["mse_COVtau"] for r in results]),
        rmse_FC=np.array([r["rmse_FC"] for r in results]),
        rmse_COVtau=np.array([r["rmse_COVtau"] for r in results]),
        r_FC_legacy=np.array([r["r_FC_legacy"] for r in results]),
        r_COVtau_legacy=np.array([r["r_COVtau_legacy"] for r in results]),
        tau_indep=np.array([r["tau_indep"] for r in results]),
        r_COVtau_indep=np.array([r["r_COVtau_indep"] for r in results]),
    )

    lines = [
        "# Neuro Tier-1 Harmonized GoF",
        "",
        "Internal audit only (`docs/superpowers/specs/2026-08-26-harmonized-gof-tier1-design.md`).",
        "Source: raw per-subject `.mat` matrices "
        "(`FCemp_sub`/`FCsim_sub`/`COVtauemp_sub`/`COVtausim_sub`) plus legacy "
        "published `r_FC_group`/`r_COVtau_group` (continuity check) plus the "
        "existing independent-lag test artifact "
        "(`03_gof_independent_lag/output/`, "
        "subject-level median, no new computation).",
        "",
        "| Task | N | tau (fit) | r_FC | r_COVtau (fit lag, full off-diag) | "
        "r_COVtau (02 saved, must match) | tau (independent) | r_COVtau (independent, subject median) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['task']} | {r['n_subjects']} | {r['tau']} | {r['r_FC']:.6f} | "
            f"{r['r_COVtau']:.6f} | {r['r_COVtau_legacy']:.6f} | "
            f"{r['tau_indep']} | {r['r_COVtau_indep']:.6f} |"
        )
    (out_dir / f"gof_tier1_neuro_{FIT_TAG}.md").write_text("\n".join(lines) + "\n")
    return npz_path


def main():
    results = [compute_tier1_neuro(task) for task in TASKS]
    out_dir = Path(__file__).resolve().parent / "output"
    npz_path = _write_report(results, out_dir)
    print(f"Wrote {npz_path}")


if __name__ == "__main__":
    main()
