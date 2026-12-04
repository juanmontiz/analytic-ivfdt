#!/usr/bin/env python3
"""
================================================================================
Null-Model Comparison Figure (Full Cohort, Any Task) - v1
================================================================================

Publication-quality four-panel figure comparing the full-cohort null-model
distribution against the real distribution, for a chosen HCP task. Styled
with the manuscript's shared fdt/plot_config.py ('paper' preset). Consumes the
arrays saved by compute_null_ratios_full.py.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python plot_null_vs_real_full.py [TASK]
    (TASK defaults to REST1; must match a task compute_null_ratios_full.py
    was already run for.)

Prerequisites:
    - Run compute_null_ratios_full.py TASK first.

Input Files:
    - output/null_vs_real_{TASK}_FULL_Tau_[{FIT_TAU}]{suffix}_arrays.npz

Output Files (written to output/):
    - null_vs_real_{TASK}_FULL_Tau_[{FIT_TAU}]{suffix}_figure.png
    - null_vs_real_{TASK}_FULL_Tau_[{FIT_TAU}]{suffix}_figure.pdf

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu


from fdt.config import FIT_TAU
from fdt.plot_config import apply_plot_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 06_null_distribution/
from null_subset import subset_dir_name

# ==============================================================================
# Configuration Parameters
# ==============================================================================

VALID_TASKS = ["REST1", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# Colorblind-safe categorical pair (validated via the dataviz skill's
# palette validator: adjacent CVD deltaE 9.1, normal-vision deltaE 19.6).
BLUE = "#2a78d6"    # null
ORANGE = "#eb6834"  # real
MUTED = "#6b6a63"


def _fmt_sci(p):
    """Format a p-value as a LaTeX 'mantissa x 10^exponent' string, robust to
    any exponent width (e.g. p=3.9e-308, not just single/double-digit)."""
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="REST1", choices=VALID_TASKS)
    parser.add_argument("--null-nstarts", type=int, default=1,
                        help="restarts used for the NULL refit (must match "
                             "compute_null_ratios_full.py; default 1)")
    parser.add_argument("--n-subjects", type=int, default=None,
                        help="plot the N-subject run (output/null_N/)")
    args = parser.parse_args()
    out_dir = OUTPUT_DIR if args.n_subjects is None else OUTPUT_DIR / subset_dir_name(args.n_subjects)
    task = args.task
    suffix = "" if args.null_nstarts == 1 else f"_nullnstarts_[{args.null_nstarts}]"

    arrays_path = out_dir / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_arrays.npz"
    if not arrays_path.exists():
        raise SystemExit(
            f"Missing {arrays_path} -- run compute_null_ratios_full.py {task} first."
        )
    d = np.load(arrays_path)

    null_ratios = d["null_ratios"]
    null_ratios_dmatched = d["null_ratios_dmatched"]
    null_skew, null_sym = d["null_skew"], d["null_sym"]
    real_ratios = d["real_ratios"]
    real_skew, real_sym = d["real_skew"], d["real_sym"]
    sids = d["sids"]

    _, p_mw = mannwhitneyu(null_ratios, real_ratios, alternative="less")
    _, p_mw_dmatched = mannwhitneyu(null_ratios_dmatched, real_ratios, alternative="less")

    PLOT_DPI, FONT_SCALE = apply_plot_config("nature")

    fig, axes = plt.subplots(2, 2, figsize=(11 * FONT_SCALE, 9 * FONT_SCALE))

    # --- Panel A: main headline result, log-x histograms ---
    ax = axes[0, 0]
    bins = np.logspace(np.log10(min(null_ratios.min(), real_ratios.min())),
                        np.log10(max(null_ratios.max(), real_ratios.max())), 40)
    ax.hist(null_ratios, bins=bins, color=BLUE, alpha=0.75, density=True,
            label=f"Null (n={len(null_ratios)})")
    ax.hist(real_ratios, bins=bins, color=ORANGE, alpha=0.75, density=True,
            label=f"Real {task} (n={len(real_ratios)})")
    ax.axvline(np.median(null_ratios), color=BLUE, lw=1.5, ls="--")
    ax.axvline(np.median(real_ratios), color=ORANGE, lw=1.5, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$I_\infty^{\mathrm{skew}}/I_\infty^{\mathrm{sym}}$ (RMS ratio)")
    ax.set_ylabel("Density")
    ax.set_title(f"A.  Null-model noise floor vs. real {task} signal", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.95, rf"Mann-Whitney $p \approx {_fmt_sci(p_mw)}$",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="top")

    # --- Panel B: denominator-matched comparison ---
    ax = axes[0, 1]
    bins2 = np.logspace(np.log10(min(null_ratios_dmatched.min(), real_ratios.min())),
                         np.log10(max(null_ratios_dmatched.max(), real_ratios.max())), 40)
    ax.hist(null_ratios_dmatched, bins=bins2, color=BLUE, alpha=0.75, density=True,
            label=f"Null, denom-matched (n={len(null_ratios_dmatched)})")
    ax.hist(real_ratios, bins=bins2, color=ORANGE, alpha=0.75, density=True,
            label=f"Real {task} (n={len(real_ratios)})")
    ax.axvline(np.median(null_ratios_dmatched), color=BLUE, lw=1.5, ls="--")
    ax.axvline(np.median(real_ratios), color=ORANGE, lw=1.5, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"skew$_{\mathrm{null}}$ / sym$_{\mathrm{real,\,same\;subject}}$")
    ax.set_ylabel("Density")
    ax.set_title("B.  Conservative comparison (real sym$_{RMS}$ denominator)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.95, rf"Mann-Whitney $p \approx {_fmt_sci(p_mw_dmatched)}$",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="top")

    # --- Panel C: skew vs sym scatter, showing the denominator shift ---
    ax = axes[1, 0]
    ax.scatter(real_sym, real_skew, s=10, color=ORANGE, alpha=0.5, label=f"Real {task}", rasterized=True)
    ax.scatter(null_sym, null_skew, s=10, color=BLUE, alpha=0.5, label="Null", rasterized=True)
    ax.set_xlabel(r"$I_\infty^{\mathrm{sym}}$ (RMS)")
    ax.set_ylabel(r"$I_\infty^{\mathrm{skew}}$ (RMS)")
    ax.set_title("C.  Skew vs. sym magnitude", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")

    # --- Panel D: paired comparison, denom-matched null vs each subject's own real ratio ---
    ax = axes[1, 1]
    real_ratios_paired = real_ratios[sids]
    lo = min(null_ratios_dmatched.min(), real_ratios_paired.min())
    hi = max(null_ratios_dmatched.max(), real_ratios_paired.max())
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=":", zorder=1)
    ax.scatter(real_ratios_paired, null_ratios_dmatched, s=8, color=BLUE, alpha=0.4,
               rasterized=True, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Real subject's own ratio")
    ax.set_ylabel("Null (denom-matched), same subject")
    frac_below = float((null_ratios_dmatched < real_ratios_paired).mean())
    ax.set_title(f"D.  Paired comparison ({frac_below*100:.1f}% below diagonal)", loc="left", fontweight="bold")
    ax.text(0.03, 0.95, "dotted line: y = x", transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")

    fig.suptitle(
        f"{task} antisymmetric-component noise floor: null model (n={len(null_ratios)} synthetic subjects,\n"
        f"symmetrized ground truth) vs. real HCP subjects (n={len(real_ratios)})",
        fontsize=12, fontweight="bold", y=1.00
    )
    plt.tight_layout(h_pad=3.5)
    for ext in ("png", "pdf"):
        out_path = out_dir / f"null_vs_real_{task}_FULL_Tau_[{FIT_TAU}]{suffix}_figure.{ext}"
        plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
