"""
Control: does the null model's I_skew/I_sym ratio depend on the number of
multistart restarts used to refit its Ceff?

Motivation
----------
The real-data fits use 10 restarts while the null-model fits use 1. Since
increasing restarts systematically raises the recovered antisymmetric
component (see the real-data nstarts sweep), an under-converged null would
be biased low -- the direction that widens the reported real-vs-null
separation. This script measures that bias directly.

Method
------
Identical recipe to compute_null_ratios_full.py: each subject's REAL fitted
a/sigma/f_diff are combined with the NULL's refit Ceff, then
construct_matrix_A -> compute_all_nodes -> global_iv_fdt_metrics (block='x').
Only the null Ceff differs between the two arms, so the comparison is paired
on identical synthetic subjects and identical real parameters.

Inputs
------
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_..._nstarts_[10]_...mat
      (real a/sigma/f_diff)
    - null_full/Hopf_Params_Subjects_{TASK}_NULL_FULL_..._nstarts_[1]_...mat
      (merged null Ceff, 1 restart)
    - null_full/Hopf_Params_Sub_{NNN}_{TASK}_NULL_FULL_..._nstarts_[10]_...mat
      (per-subject null Ceff, 10 restarts; may be a partial subset)

Usage
-----
    python compare_null_nstarts_1_vs_10.py [TASK]

Author: Juan Manuel Monti
Date: 2026
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import re
import sys
import glob
from pathlib import Path

import numpy as np
import scipy.io
from scipy import stats
from fdt.config import FIT_TAU, FIT_TAG

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
REAL_HCP_DIR = NULL_MODEL_ROOT.parent


from fdt.ivfdt_metrics import (  # noqa: E402
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

GCONST = 1.0
TASK = sys.argv[1] if len(sys.argv) > 1 else "REST1"
# FIT_TAG comes from fdt.config (single definition)
NULL_FULL_DIR = NULL_MODEL_ROOT / "2_Ceff_fitting_Python_HCP_dk62" / "null_full"


def skew_sym_ratio(a_vec, sigma_vec, omega, Ceff):
    """Same recipe as compute_null_ratios_full.skew_sym_ratio."""
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    res_node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    res_global = global_iv_fdt_metrics(
        res_node["I_inf_var"], block="x", I_inf_raw=res_node["I_inf"]
    )
    return res_global["I_skew_RMS"], res_global["I_sym_RMS"]


def main():
    real_file = (
        NULL_MODEL_ROOT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )
    d_real = scipy.io.loadmat(str(real_file))
    a_all, sigma_all, f_diff_all = d_real["a_sub"], d_real["sigma_sub"], d_real["f_diff_sub"]

    n1_file = (
        NULL_FULL_DIR
        / f"Hopf_Params_Subjects_{TASK}_NULL_FULL_Ceffnorm_[1]_Tau_[{FIT_TAU}]"
          f"_Freqs_[subject]_nstarts_[1]_loss_[mse_norm]_dk62.mat"
    )
    Ceff_n1_all = scipy.io.loadmat(str(n1_file))["Ceff_sub"]

    pat = str(
        NULL_FULL_DIR
        / f"Hopf_Params_Sub_*_{TASK}_NULL_FULL_Ceffnorm_[[]1[]]_Tau_[[]{FIT_TAU}[]]"
          f"_Freqs_[[]subject[]]_nstarts_[[]10[]]_loss_[[]mse_norm[]]_dk62.mat"
    )
    n10_files = sorted(glob.glob(pat))
    if not n10_files:
        raise SystemExit(f"No n=10 per-subject null fits found matching:\n  {pat}")

    rows = []
    for f in n10_files:
        m = re.search(r"Sub_(\d+)", Path(f).name)
        sid = int(m.group(1)) - 1  # files are 1-indexed
        Ceff_n10 = scipy.io.loadmat(f)["Ceff_sub"]
        if Ceff_n10.ndim == 3:
            Ceff_n10 = Ceff_n10[0]
        a_vec = np.asarray(a_all[sid, :], dtype=float).squeeze()
        sigma_vec = np.asarray(sigma_all[sid, :], dtype=float).squeeze()
        omega = 2 * np.pi * f_diff_all[sid]
        try:
            sk1, sy1 = skew_sym_ratio(a_vec, sigma_vec, omega, Ceff_n1_all[sid])
            sk10, sy10 = skew_sym_ratio(a_vec, sigma_vec, omega, Ceff_n10)
        except Exception as exc:  # unstable Gamma etc.
            print(f"  skipped Sub_{sid + 1:03d}: {type(exc).__name__}: {exc}")
            continue
        rows.append((sid, sk1 / sy1, sk10 / sy10, sk1, sk10, sy1, sy10))

    if not rows:
        raise SystemExit("No subjects could be evaluated.")

    sid = np.array([r[0] for r in rows])
    r1 = np.array([r[1] for r in rows])
    r10 = np.array([r[2] for r in rows])
    sk1 = np.array([r[3] for r in rows])
    sk10 = np.array([r[4] for r in rows])
    sy1 = np.array([r[5] for r in rows])
    sy10 = np.array([r[6] for r in rows])

    d = r10 - r1
    pct = 100.0 * d / r1

    print("=" * 78)
    print(f"NULL-MODEL RESTART CONTROL -- {TASK}   (paired, n={len(rows)} synthetic subjects)")
    print("=" * 78)
    print(f"  null ratio, 1 restart   : mean={r1.mean():.6f}  median={np.median(r1):.6f}")
    print(f"  null ratio, 10 restarts : mean={r10.mean():.6f}  median={np.median(r10):.6f}")
    print(f"  paired shift            : mean={d.mean():+.3e}  ({pct.mean():+.2f}%)")
    print(f"  median shift            : {np.median(d):+.3e}  ({np.median(pct):+.2f}%)")
    print(f"  fraction increasing     : {np.mean(r10 > r1):.3f}")
    if len(rows) > 1:
        tt = stats.ttest_rel(r10, r1)
        w = stats.wilcoxon(r10, r1)
        dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
        print(f"  paired t                : t={tt.statistic:+.3f}  p={tt.pvalue:.3e}   Cohen dz={dz:+.3f}")
        print(f"  Wilcoxon                : W={w.statistic:.1f}  p={w.pvalue:.3e}")
        print(f"  corr(r1, r10)           : {np.corrcoef(r1, r10)[0, 1]:.4f}")
    print()
    print(f"  skew_RMS : {sk1.mean():.6g} -> {sk10.mean():.6g}  ({100 * (sk10.mean() - sk1.mean()) / sk1.mean():+.2f}%)")
    print(f"  sym_RMS  : {sy1.mean():.6g} -> {sy10.mean():.6g}  ({100 * (sy10.mean() - sy1.mean()) / sy1.mean():+.2f}%)")
    print()
    print("  Reference: the REAL data's 1->10 restart step raised rho_brk by +7.6% to +68%")
    print("  and never lowered it. A null shift far below that (and far below the")
    print("  real-vs-null separation) means the restart asymmetry does not drive the result.")


if __name__ == "__main__":
    main()
