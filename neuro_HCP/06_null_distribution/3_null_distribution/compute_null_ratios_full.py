#!/usr/bin/env python3
"""
================================================================================
Null-Model Skew/Sym Ratio Comparison (Full Cohort, Any Task) - v1
================================================================================

Recomputes I_infty^skew / I_infty^sym from the null-model's refit Ceff_sub
for ALL subjects of a chosen HCP task (not just the 10-subject pilot), and
compares the resulting ratio distribution to the real full-cohort
distribution for that same task -- an apples-to-apples n vs n comparison
instead of the pilot's n=10 vs n=968.

Same denominator-matched cross-check and caveats as the reviewed pilot
script (see docs/superpowers/sdd/.../final-review-fix-report.md Findings
1-3), applied at full cohort size, now for any task.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python compute_null_ratios_full.py [TASK]
    (TASK defaults to REST1; must match the task the null fits in
    2_Ceff_fitting_Python_HCP_dk62/null_full/ were run for.)

Prerequisites:
    - Run merge_and_cleanup.py TASK first (2_Ceff_fitting_Python_HCP_dk62/null_full/).

Input Files:
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real a/sigma/f_diff
    - FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_{TASK}_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real skew/sym RMS
    - null_full/Hopf_Params_Subjects_{TASK}_NULL_FULL_...dk62.mat : merged null Ceff_sub

Output Files (written to output/):
    - null_vs_real_{TASK}_FULL_Tau_[{FIT_TAU}]_ratio_summary.txt : full text report
    - null_vs_real_{TASK}_FULL_Tau_[{FIT_TAU}]_arrays.npz : raw arrays, for plot_null_vs_real_full.py
      (both carry _nullnstarts_[N] after the Tau tag when --null-nstarts != 1)
    With --n-subjects N: reads the merged fit from null_N/ (next to null_full/),
    compares against the same N real subjects, and writes to output/null_N/.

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
import sys
from pathlib import Path

import numpy as np
import scipy.io
from fdt.config import FIT_TAU, FIT_TAG

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 06_null_distribution/
from null_subset import subset_dir_name

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution lives directly inside FDT_Calculations_HCP/


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

# ==============================================================================
# Configuration Parameters
# ==============================================================================

GCONST = 1.0

NULL_FULL_DIR = NULL_MODEL_ROOT / "2_Ceff_fitting_Python_HCP_dk62" / "null_full"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def skew_sym_ratio(a_vec, sigma_vec, omega, Ceff):
    """
    Closed-form I_infty^skew_RMS and I_infty^sym_RMS for one subject, via
    the same recipe as the real pipeline (construct_matrix_A ->
    compute_all_nodes -> global_iv_fdt_metrics, block='x'). Never the
    incomplete compute_all_global() convenience wrapper, which omits sym.

    Parameters
    ----------
    a_vec, sigma_vec, omega : (N,) arrays
    Ceff : (N, N) array
        Effective connectivity (real fitted, or null refit).

    Returns
    -------
    skew_RMS, sym_RMS : float
    """
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    res_node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    res_global = global_iv_fdt_metrics(
        res_node["I_inf_var"], block="x", I_inf_raw=res_node["I_inf"]
    )
    return res_global["I_skew_RMS"], res_global["I_sym_RMS"]


def _separation_verdict(sample_max, sample_min, real_p25, real_p75, label, n):
    """
    Coarse SEPARATED/OVERLAP/UNEXPECTED classification (sample range vs.
    real IQR). Kept for continuity with the 10-subject pilot's reporting;
    at full cohort size the Mann-Whitney p-value computed by the caller is
    the number to trust (see README_null-test.md Section 5.1).
    """
    if sample_max < real_p25:
        return (
            f"\n{label}: SEPARATED — sample's max is below the real distribution's "
            f"25th percentile — the observed ratio is not explained by fitting noise "
            f"alone at this run's resolution (n={n} null draws)."
        )
    elif sample_min > real_p75:
        return (
            f"\n{label}: UNEXPECTED — sample exceeds the real distribution — "
            "investigate before drawing any conclusion."
        )
    else:
        return (
            f"\n{label}: OVERLAP — null and real distributions overlap "
            f"(n={n} null draws)."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    parser.add_argument("--null-nstarts", type=int, default=1,
                        help="restarts used for the NULL refit (default 1; use 10 for the "
                             "restart-matched comparison against the real n=10 fits)")
    parser.add_argument("--n-subjects", type=int, default=None,
                        help="use the N-subject run in null_N/ (real arm restricted to the same subjects)")
    args = parser.parse_args()
    task = args.task
    null_nstarts = args.null_nstarts

    real_params_file = (
        NULL_MODEL_ROOT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )
    real_metrics_file = (
        REAL_HCP_DIR / "FDT_Metrics_HCP" / "Subjects"
        / f"Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )

    d_real = scipy.io.loadmat(str(real_params_file))
    a_all, sigma_all, f_diff_all = d_real["a_sub"], d_real["sigma_sub"], d_real["f_diff_sub"]
    n_total_subjects = a_all.shape[0]

    d_metrics = scipy.io.loadmat(str(real_metrics_file))
    real_skew = d_metrics["I_inf_var_global_skew_RMS_sub"].flatten()
    real_sym = d_metrics["I_inf_var_global_sym_RMS_sub"].flatten()
    real_ratios = real_skew / real_sym

    # The per-subject null fits are merged into one file by merge_and_cleanup.py
    # (which also deletes the individual Hopf_Params_Sub_*.mat files it merged),
    # so this reads that single file rather than globbing individual files.
    null_dir = NULL_FULL_DIR if args.n_subjects is None else NULL_FULL_DIR.parent / subset_dir_name(args.n_subjects)
    null_merged_file = (
        null_dir
        / f"Hopf_Params_Subjects_{task}_NULL_FULL_Ceffnorm_[1]_Tau_[{FIT_TAU}]"
          f"_Freqs_[subject]_nstarts_[{null_nstarts}]_loss_[mse_norm]_dk62.mat"
    )
    if not null_merged_file.exists():
        raise SystemExit(
            f"Missing {null_merged_file} -- run merge_and_cleanup.py {task} "
            "(in 2_Ceff_fitting_Python_HCP_dk62/null_full/) after the subject "
            "fits finish, before this script."
        )
    d_null_merged = scipy.io.loadmat(str(null_merged_file))
    null_Ceff_all = d_null_merged["Ceff_sub"]
    null_sid_all = np.asarray(d_null_merged["subject_id"]).flatten().astype(int)
    n_null_subjects = null_Ceff_all.shape[0]
    print(f"Loaded {n_null_subjects}/{n_total_subjects} null subjects from merged file for task={task}")

    null_skew, null_sym, null_ratios, null_ratios_dmatched, sids = [], [], [], [], []
    for i in range(n_null_subjects):
        Ceff_null = null_Ceff_all[i]
        sid = int(null_sid_all[i])
        sids.append(sid)

        a_vec, sigma_vec = a_all[sid], sigma_all[sid]
        omega = 2 * np.pi * f_diff_all[sid]
        skew_RMS, sym_RMS = skew_sym_ratio(a_vec, sigma_vec, omega, Ceff_null)
        ratio = skew_RMS / sym_RMS
        ratio_dmatched = skew_RMS / real_sym[sid]

        null_skew.append(skew_RMS)
        null_sym.append(sym_RMS)
        null_ratios.append(ratio)
        null_ratios_dmatched.append(ratio_dmatched)

    null_skew = np.array(null_skew)
    null_sym = np.array(null_sym)
    null_ratios = np.array(null_ratios)
    null_ratios_dmatched = np.array(null_ratios_dmatched)
    sids = np.array(sids)

    # N-subject run: restrict the real arm to the same subjects. sids becomes
    # the position in the restricted arrays so every real_*[sids] below stays
    # paired; subject_ids keeps the true IDs.
    subject_ids = sids.copy()
    if args.n_subjects is not None:
        real_skew, real_sym, real_ratios = real_skew[sids], real_sym[sids], real_ratios[sids]
        sids = np.arange(len(sids))

    print(f"Processed {n_null_subjects} null subjects "
          f"(sid range {subject_ids.min()}-{subject_ids.max()}, all unique: {len(set(subject_ids.tolist()))==len(subject_ids)})")

    real_p25, real_p75 = np.percentile(real_ratios, 25), np.percentile(real_ratios, 75)

    lines = []
    lines.append(f"Task: {task}")

    lines.append(f"Null sample (n={len(null_ratios)}):  "
                  f"mean={null_ratios.mean():.5f}  std={null_ratios.std():.5f}  "
                  f"median={np.median(null_ratios):.5f}  "
                  f"IQR=[{np.percentile(null_ratios,25):.5f},{np.percentile(null_ratios,75):.5f}]  "
                  f"min={null_ratios.min():.5f}  max={null_ratios.max():.5f}")
    lines.append(f"Real {task} (n={len(real_ratios)}):  "
                  f"median={np.median(real_ratios):.5f}  "
                  f"IQR=[{real_p25:.5f},{real_p75:.5f}]  "
                  f"min={real_ratios.min():.5f}  max={real_ratios.max():.5f}")

    # Full-cohort statistical test: Mann-Whitney U, real p-value achievable
    # at this sample size, unlike the n=10 pilot.
    from scipy.stats import mannwhitneyu
    U, p_mw = mannwhitneyu(null_ratios, real_ratios, alternative="less")
    lines.append(f"\nMann-Whitney U test (null < real, one-sided): U={U:.1f}  p={p_mw:.3e}")
    lines.append(f"AUC (P[real > null]): {1 - U / (len(null_ratios) * len(real_ratios)):.3f}")

    frac_real_below_null_median = float((real_ratios < np.median(null_ratios)).mean())
    lines.append(f"Fraction of real subjects below the null median: {frac_real_below_null_median:.4f}")

    lines.append(_separation_verdict(
        null_ratios.max(), null_ratios.min(), real_p25, real_p75,
        "ORIGINAL RATIO (null sym_RMS denominator)", len(null_ratios),
    ))

    lines.append("\n--- skew_RMS / sym_RMS distributions (separately, not as a ratio) ---")
    lines.append(f"Null skew_RMS  (n={len(null_skew)}):  "
                  f"mean={null_skew.mean():.5f}  std={null_skew.std():.5f}  "
                  f"min={null_skew.min():.5f}  max={null_skew.max():.5f}")
    lines.append(f"Null sym_RMS   (n={len(null_sym)}):  "
                  f"mean={null_sym.mean():.5f}  std={null_sym.std():.5f}  "
                  f"min={null_sym.min():.5f}  max={null_sym.max():.5f}")
    lines.append(f"Real skew_RMS  (n={len(real_skew)}):  "
                  f"median={np.median(real_skew):.5f}  "
                  f"IQR=[{np.percentile(real_skew,25):.5f},{np.percentile(real_skew,75):.5f}]  "
                  f"min={real_skew.min():.5f}  max={real_skew.max():.5f}")
    lines.append(f"Real sym_RMS   (n={len(real_sym)}):  "
                  f"median={np.median(real_sym):.5f}  "
                  f"IQR=[{np.percentile(real_sym,25):.5f},{np.percentile(real_sym,75):.5f}]  "
                  f"min={real_sym.min():.5f}  max={real_sym.max():.5f}")
    sym_ratio_null_to_real = float(np.median(null_sym / real_sym[sids]))
    lines.append(f"Null sym_RMS / real sym_RMS (same subject), paired median: {sym_ratio_null_to_real:.2f}")

    lines.append("\n--- Denominator-matched cross-check: null_skew_RMS / real_sym_RMS[same subject] ---")
    lines.append(f"Null sample, denom-matched (n={len(null_ratios_dmatched)}):  "
                  f"mean={null_ratios_dmatched.mean():.5f}  "
                  f"std={null_ratios_dmatched.std():.5f}  "
                  f"median={np.median(null_ratios_dmatched):.5f}  "
                  f"IQR=[{np.percentile(null_ratios_dmatched,25):.5f},{np.percentile(null_ratios_dmatched,75):.5f}]  "
                  f"min={null_ratios_dmatched.min():.5f}  "
                  f"max={null_ratios_dmatched.max():.5f}")
    U2, p_mw2 = mannwhitneyu(null_ratios_dmatched, real_ratios, alternative="less")
    lines.append(f"Mann-Whitney U test, denom-matched (null < real, one-sided): U={U2:.1f}  p={p_mw2:.3e}")
    lines.append(f"AUC, denom-matched (P[real > null]): {1 - U2 / (len(null_ratios_dmatched) * len(real_ratios)):.3f}")
    paired_frac = float((null_ratios_dmatched < real_ratios[sids]).mean())
    lines.append(f"Paired check: fraction of null subjects below THEIR OWN real subject's ratio: {paired_frac:.4f}")
    lines.append(_separation_verdict(
        null_ratios_dmatched.max(), null_ratios_dmatched.min(), real_p25, real_p75,
        "DENOMINATOR-MATCHED RATIO (real sym_RMS[same subject] denominator)", len(null_ratios_dmatched),
    ))

    lines.append("\n--- Run ---")
    lines.append(
        f"{'Full cohort' if args.n_subjects is None else f'Seeded subset, N={args.n_subjects}'}: "
        f"n={len(null_ratios)} null, n={len(real_ratios)} real; tau={FIT_TAU}, null nstarts={null_nstarts}"
    )

    summary = "\n".join(lines)
    print("\n" + summary)

    out_dir = OUTPUT_DIR if args.n_subjects is None else OUTPUT_DIR / subset_dir_name(args.n_subjects)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if null_nstarts == 1 else f"_nullnstarts_[{null_nstarts}]"
    out_path = out_dir / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_ratio_summary.txt"
    out_path.write_text(summary + "\n")
    print(f"\nSaved {out_path}")

    # Save raw arrays for plotting
    arrays_path = out_dir / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_arrays.npz"
    np.savez(
        arrays_path,
        task=task,
        null_skew=null_skew, null_sym=null_sym, null_ratios=null_ratios,
        null_ratios_dmatched=null_ratios_dmatched, sids=sids, subject_ids=subject_ids,
        real_skew=real_skew, real_sym=real_sym, real_ratios=real_ratios,
    )
    print(f"Saved {arrays_path}")


if __name__ == "__main__":
    main()
