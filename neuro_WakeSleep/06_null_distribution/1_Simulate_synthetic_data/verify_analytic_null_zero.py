"""
Analytic sanity check for the null-model pipeline (Wake/Sleep, dk62):
symmetrizing a real subject's Ceff_sub and recomputing I_infty^skew in closed
form (no simulation, no fitting) must give exactly zero, for every subject of
each condition.

Method: reuse the real pipeline's own construct_matrix_A / compute_all_nodes
/ global_iv_fdt_metrics (never reimplemented here) to evaluate I_infty^skew
directly from a subject's fitted Ceff and its symmetrized counterpart, with
no intervening simulation or fitting step.

Usage:
    python verify_analytic_null_zero.py [COND ...]     (default: W N3)
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import sys

import numpy as np
import scipy.io

from fdt.config import FIT_TAU, FIT_TAG, PROJECT_ROOT, require_file
from fdt.ivfdt_metrics import (
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

GCONST = 1.0
PARCELLATION = "dk62"
REAL_PARAMS_DIR = PROJECT_ROOT / "Hopf_params_subjects_WakeSleep"


def analytic_skew_sym(a_vec, sigma_vec, omega, Ceff):
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    res_node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    res_global = global_iv_fdt_metrics(
        res_node["I_inf_var"], block="x", I_inf_raw=res_node["I_inf"]
    )
    return res_global["I_skew_RMS"], res_global["I_sym_RMS"]


def check_condition(task):
    params_file = require_file(
        REAL_PARAMS_DIR
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_{PARCELLATION}.mat",
        "the real Ceff fit, linked into Hopf_params_subjects_WakeSleep/")
    d = scipy.io.loadmat(str(params_file))
    a_all, sigma_all, f_diff_all, Ceff_all = d["a_sub"], d["sigma_sub"], d["f_diff_sub"], d["Ceff_sub"]

    print(f"\n[{task}]  {'subj':>4}  {'skew_RMS(real Ceff)':>20}  {'skew_RMS(symmetrized)':>22}")
    max_sym_skew = 0.0
    for isub in range(a_all.shape[0]):
        omega = 2 * np.pi * f_diff_all[isub]
        Ceff = Ceff_all[isub]
        skew_real, _ = analytic_skew_sym(a_all[isub], sigma_all[isub], omega, Ceff)
        skew_sym, _ = analytic_skew_sym(a_all[isub], sigma_all[isub], omega, 0.5 * (Ceff + Ceff.T))
        max_sym_skew = max(max_sym_skew, abs(skew_sym))
        print(f"       {isub:>4}  {skew_real:>20.6f}  {skew_sym:>22.3e}")
    return max_sym_skew, a_all.shape[0]


def main():
    tasks = sys.argv[1:] or ["W", "N3"]
    worst = 0.0
    for task in tasks:
        m, n = check_condition(task)
        worst = max(worst, m)
        print(f"  {task}: max analytic skew_RMS from symmetrized Ceff = {m:.3e} over {n} subjects")
    assert worst < 1e-10, f"Symmetrized Ceff should give ~0 analytic skew, got max={worst:.3e}"
    print(f"\nPASS: symmetrized Ceff gives analytic skew_RMS <= {worst:.3e} (effectively zero).")


if __name__ == "__main__":
    main()
