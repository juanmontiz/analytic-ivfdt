#!/usr/bin/env python3
"""
================================================================================
Null-Model Skew/Sym Ratio Comparison (Wake/Sleep, dk62, one condition)
================================================================================

Recomputes I_infty^skew / I_infty^sym from the null model's refit Ceff_sub for
every subject of one condition (W or N3) and compares the resulting ratio
distribution with the real distribution for that condition. Each null subject
is simulated from, and fitted with the frequencies/parameters of, one real
subject (subject_id = that subject's position in the real fit), so a
per-subject denominator-matched cross-check is also reported.

Adapted from the HCP version (FDT_Neuro_LinHopf_HCP/06_null_distribution/).

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python compute_null_ratios_full.py COND [--null-nstarts N]
    (COND = W or N3; --null-nstarts defaults to fdt.config.FIT_NSTARTS and must
    match the restart count of the null subject fit.)

Prerequisites:
    - merge_and_cleanup.py COND (2_Ceff_fitting_Python_WakeSleep_dk62/null_full/)
    - 04_compute_metrics (real I_inf_var global metrics)

Input Files:
    - PROJECT_ROOT/Hopf_params_subjects_WakeSleep/Hopf_Params_Subjects_{COND}_..._dk62.mat : real a/sigma/f_diff
    - PROJECT_ROOT/FDT_Metrics_WakeSleep/Subjects/Ivar_metrics_Subjects_{COND}_..._dk62.mat : real skew/sym RMS
    - null_full/Hopf_Params_Subjects_{COND}_NULL_FULL_..._dk62.mat : merged null Ceff_sub

Output Files (written to output/):
    - null_vs_real_{COND}_FULL_Tau_[{FIT_TAU}]{_nullnstarts_[N]}_ratio_summary.txt : text report
    - null_vs_real_{COND}_FULL_Tau_[{FIT_TAU}]{_nullnstarts_[N]}_arrays.npz : arrays for plot_null_vs_real_full.py
      (_nullnstarts_[N] is present whenever N != 1)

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
from fdt.config import FIT_TAU, FIT_TAG, FIT_NSTARTS, PROJECT_ROOT, require_file

VALID_TASKS = ["W", "N3"]
PARCELLATION = "dk62"

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

# ==============================================================================
# Configuration Parameters
# ==============================================================================

GCONST = 1.0

NULL_FULL_DIR = NULL_MODEL_ROOT / "2_Ceff_fitting_Python_WakeSleep_dk62" / "null_full"
REAL_PARAMS_DIR = PROJECT_ROOT / "Hopf_params_subjects_WakeSleep"
REAL_METRICS_DIR = PROJECT_ROOT / "FDT_Metrics_WakeSleep" / "Subjects"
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
    real IQR). With 15 subjects per condition this range comparison is a
    useful companion to the Mann-Whitney p-value computed by the caller.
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
    parser.add_argument("task", choices=VALID_TASKS)
    parser.add_argument("--null-nstarts", type=int, default=FIT_NSTARTS,
                        help=f"restarts used for the NULL subject refit (default {FIT_NSTARTS}, "
                             "fdt.config.FIT_NSTARTS, i.e. restart-matched to the real fit)")
    args = parser.parse_args()
    task = args.task
    null_nstarts = args.null_nstarts

    real_params_file = require_file(
        REAL_PARAMS_DIR
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_{PARCELLATION}.mat",
        "the real Ceff fit, linked into Hopf_params_subjects_WakeSleep/")
    real_metrics_file = require_file(
        REAL_METRICS_DIR
        / f"Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_{PARCELLATION}.mat",
        "04_compute_metrics")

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
    null_merged_file = (
        NULL_FULL_DIR
        / f"Hopf_Params_Subjects_{task}_NULL_FULL_Ceffnorm_[1]_Tau_[{FIT_TAU}]"
          f"_Freqs_[subject]_nstarts_[{null_nstarts}]_loss_[mse_norm]_{PARCELLATION}.mat"
    )
    if not null_merged_file.exists():
        raise SystemExit(
            f"Missing {null_merged_file} -- run merge_and_cleanup.py {task} "
            "(in 2_Ceff_fitting_Python_WakeSleep_dk62/null_full/) after the subject "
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

    print(f"Processed {n_null_subjects} null subjects "
          f"(sid range {sids.min()}-{sids.max()}, all unique: {len(set(sids.tolist()))==len(sids)})")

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

    # Mann-Whitney U: null vs. real ratio distributions (unpaired).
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
    lines.append(f"n={len(null_ratios)} null, n={len(real_ratios)} real; tau={FIT_TAU}, null nstarts={null_nstarts}")

    summary = "\n".join(lines)
    print("\n" + summary)

    OUTPUT_DIR.mkdir(exist_ok=True)
    suffix = "" if null_nstarts == 1 else f"_nullnstarts_[{null_nstarts}]"
    out_path = OUTPUT_DIR / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_ratio_summary.txt"
    out_path.write_text(summary + "\n")
    print(f"\nSaved {out_path}")

    # Save raw arrays for plotting
    arrays_path = OUTPUT_DIR / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_arrays.npz"
    np.savez(
        arrays_path,
        task=task,
        null_skew=null_skew, null_sym=null_sym, null_ratios=null_ratios,
        null_ratios_dmatched=null_ratios_dmatched, sids=sids,
        real_skew=real_skew, real_sym=real_sym, real_ratios=real_ratios,
    )
    print(f"Saved {arrays_path}")


if __name__ == "__main__":
    main()
