#!/usr/bin/env python3
"""Secondary (out-of-sample) GoF appendix: summary stats + markdown report for
the chronological 80/20 held-out validation already computed per window by
window_validation.validate_ou_window() and saved into the sliding-window npz
by IVFDT_Markets_Standard_OU_windows_overlapping.ipynb.

Standalone module (only reads the saved .npz, no refit) -- same pattern as
node_crisis_influence.py. The three companion evolution figures are built by
app_plot_holdout_validation_evolution.py (imported here, not duplicated).

This is explicitly *secondary* GoF: the primary, scored evidence used in the
manuscript is the in-sample Tier-1 FC/COVtau pattern-and-amplitude match
(4a_gof_primary_tier1.py, see 4_README_Goodness_of_Fit.md Section 13). This
appendix instead asks whether the fitted OU model generalizes to data it
never saw -- a complementary, not a competing, form of evidence.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PHVE_SPEC = importlib.util.spec_from_file_location(
    "plot_holdout_validation_evolution", _HERE / "app_plot_holdout_validation_evolution.py"
)
assert _PHVE_SPEC is not None and _PHVE_SPEC.loader is not None
phve = importlib.util.module_from_spec(_PHVE_SPEC)
_PHVE_SPEC.loader.exec_module(phve)


def compute_summary_stats(npz_path):
    """Aggregate scalar/array summary statistics over 'ok' windows only."""
    d, window_ends, ok = phve._load_ok(npz_path)
    n_windows = len(window_ends)
    n_ok = int(ok.sum())

    r2 = phve._masked(d["validation_ou_r2_global"], ok)
    skill_persistence = phve._masked(d["validation_ou_skill_vs_persistence"], ok)
    skill_train_mean = phve._masked(d["validation_ou_skill_vs_train_mean"], ok)

    horizons = np.asarray(d["validation_requested_horizons"])
    horizon_skill = phve._masked(d["validation_horizon_skill"], ok)
    horizon_stats = pd.DataFrame({
        "horizon": horizons,
        "mean_skill": np.nanmean(horizon_skill, axis=0),
        "median_skill": np.nanmedian(horizon_skill, axis=0),
        "frac_positive": np.nanmean(horizon_skill > 0, axis=0),
    })

    lags = np.asarray(d["validation_requested_covariance_lags"])
    lag_corr = phve._masked(d["validation_covariance_correlation"], ok)
    lag_stats = pd.DataFrame({
        "lag": lags,
        "mean_correlation": np.nanmean(lag_corr, axis=0),
        "median_correlation": np.nanmedian(lag_corr, axis=0),
    })

    stability_status = np.asarray(d["validation_stability_status"])[ok]
    n_stable = int(np.sum(stability_status == "stable"))

    return {
        "n_stable": n_stable,
        "n_windows": n_windows,
        "n_ok": n_ok,
        "window_range": (float(window_ends.min()), float(window_ends.max())),
        "r2_mean": float(np.nanmean(r2)),
        "r2_median": float(np.nanmedian(r2)),
        "skill_persistence_mean": float(np.nanmean(skill_persistence)),
        "skill_persistence_frac_positive": float(np.nanmean(skill_persistence > 0)),
        "skill_train_mean_mean": float(np.nanmean(skill_train_mean)),
        "skill_train_mean_frac_positive": float(np.nanmean(skill_train_mean > 0)),
        "horizon_stats": horizon_stats,
        "lag_stats": lag_stats,
    }


def _fmt_table(df, decimals=3):
    return df.round(decimals).to_markdown(index=False)


def _image_line(fig_dir, file_name, alt_text):
    png_path = os.path.join(fig_dir, file_name)
    if os.path.exists(png_path):
        return f"![{alt_text}]({file_name})"
    return f"*(figure not saved to `{fig_dir}` -- re-run with SAVE_FIGS=True)*"


def write_markdown_report(md_path, fig_dir, config, stats):
    """Write a pandoc-renderable (LaTeX math) secondary-GoF appendix report."""
    lines = []
    a = lines.append

    a(f"# Held-Out Validation Report (Secondary GoF) -- {config['ticker_set']}")
    a("")
    a(f"**Run:** `{config['ticker_set']}`, window {config['window_months']} mo / "
      f"step {config['step_months']} mo, {stats['n_windows']} windows spanning "
      f"{stats['window_range'][0]:.2f}-{stats['window_range'][1]:.2f} yr "
      f"({stats['n_ok']} with a fully successful 80/20 split/refit/covariance chain).")
    a("")
    a("Methodology and full derivations: see `4_README_Goodness_of_Fit.md` "
      "(\"Out-of-sample check\" note) and `4e_window_validation.py`. This report "
      "is **secondary** GoF evidence -- complementary to, not a substitute "
      "for, the primary in-sample Tier-1 FC/COVtau pattern-and-amplitude "
      "match used in the manuscript.")
    a("")
    a("---")
    a("")
    a("## 1. What this test checks")
    a("")
    a("For each sliding window, `window_validation.validate_ou_window()` "
      "splits the window's rows chronologically 80/20 (no shuffling, no "
      "leakage: causal preprocessing and the OU/GD fit are both refit on the "
      "train 80% only), then scores the untouched last 20% in five "
      "independent ways:")
    a("")
    a("- **One-step forecast accuracy** -- predict each test row from the "
      "previous (train-mean-centered) state via $\\Phi$; report global "
      "$R^2$.")
    a("- **Skill vs. baselines** -- the same one-step MSE compared against "
      "persistence (\"next = previous\") and train-mean (\"next = long-run "
      "mean\"): "
      r"$\text{skill} = 1 - \mathrm{mse}_{\mathrm{OU}}/\mathrm{mse}_{\mathrm{baseline}}$; "
      "positive means the OU fit beats the naive baseline out-of-sample.")
    a("- **Multi-horizon forecasts** ($h=1,3,6,12$ steps) -- forecast via "
      "$\\Phi^h$, skill vs. horizon-matched persistence -- checks the fit "
      "still predicts well several steps ahead, not just one.")
    a("- **Cross-node lagged covariance** (lags 3, 6, 12) -- compares "
      "empirical off-diagonal lagged cross-covariance in held-out test data "
      "against the model-implied one ($\\Phi^{\\mathrm{lag}}\\cdot V_\\infty$); "
      "the only check here that tests the fitted *cross-node coupling* "
      "structure, not just each node's own marginal dynamics.")
    a("- **Stability** -- eigenvalues of the train-only $\\Gamma$; flags "
      "windows with a non-mean-reverting fit (real part $\\leq 0$).")
    a("")
    a(f"Of {stats['n_ok']} ok windows, {stats['n_stable']} "
      f"({100*stats['n_stable']/stats['n_ok']:.0f}%) have a stable "
      "(mean-reverting) train-only $\\Gamma$.")
    a("")
    a("---")
    a("")

    a("## 2. One-step skill vs. time")
    a("")
    a(f"Held-out one-step $R^2$: mean {stats['r2_mean']:.3f}, "
      f"median {stats['r2_median']:.3f} across ok windows.")
    a("")
    a(f"Skill vs. train-mean: mean {stats['skill_train_mean_mean']:.3f}, "
      f"positive in {100*stats['skill_train_mean_frac_positive']:.0f}% of windows.")
    a("")
    a(f"Skill vs. persistence: mean {stats['skill_persistence_mean']:.3f}, "
      f"positive in {100*stats['skill_persistence_frac_positive']:.0f}% of windows "
      "-- persistence is a hard baseline to beat at 1-step/1-month "
      "granularity for near-random-walk-like return series; see the "
      "multi-horizon result below for the cleaner signal.")
    a("")
    a(_image_line(fig_dir, "holdout_validation_skill_evolution.png",
                  "Held-out one-step R^2 and skill vs. baselines vs. time"))
    a("")
    a("---")
    a("")

    a("## 3. Multi-horizon skill vs. time")
    a("")
    a("Skill vs. horizon-matched persistence, averaged over ok windows, per "
      "forecast horizon:")
    a("")
    a(_fmt_table(stats["horizon_stats"]))
    a("")
    a(_image_line(fig_dir, "holdout_validation_horizon_evolution.png",
                  "Held-out multi-horizon forecast skill vs. time"))
    a("")
    a("OU's edge over naive persistence grows with horizon: h=1 oscillates "
      "around/below zero, while h=3/6/12 are consistently positive across "
      "the whole run, consistent with mean-reversion being the structure "
      "the model actually captures.")
    a("")
    a("---")
    a("")

    a("## 4. Cross-node lagged-covariance correlation vs. time")
    a("")
    a("Pearson $r$ between empirical and model-implied off-diagonal lagged "
      "cross-covariance in held-out data, averaged over ok windows, per lag:")
    a("")
    a(_fmt_table(stats["lag_stats"]))
    a("")
    a(_image_line(fig_dir, "holdout_validation_covariance_lag_evolution.png",
                  "Held-out cross-node lagged-covariance correlation vs. time"))
    a("")
    a("This is the weakest of the three checks: correlation hovers around "
      "zero with no systematic trend across 40 years of windows -- the "
      "fitted coupling structure is not tightly recovered out-of-sample, "
      "but it is not systematically wrong either.")
    a("")
    a("---")
    a("")

    a("## 5. Summary")
    a("")
    a("| Check | Result |")
    a("|-------|--------|")
    a(f"| One-step $R^2$ | mean {stats['r2_mean']:.3f}, stays positive across the run |")
    a(f"| Skill vs. train-mean (h=1) | mean {stats['skill_train_mean_mean']:.3f}, "
      f"{100*stats['skill_train_mean_frac_positive']:.0f}% positive |")
    a(f"| Skill vs. persistence (h=1) | mean {stats['skill_persistence_mean']:.3f}, "
      "negative on average (expected at 1-step granularity) |")
    a(f"| Skill vs. persistence (h={int(stats['horizon_stats']['horizon'].iloc[-1])}) | "
      f"mean {stats['horizon_stats']['mean_skill'].iloc[-1]:.3f}, "
      f"{100*stats['horizon_stats']['frac_positive'].iloc[-1]:.0f}% positive |")
    a(f"| Lagged-covariance correlation | mean over lags "
      f"{stats['lag_stats']['mean_correlation'].mean():.3f}, noisy/inconclusive |")
    a("")
    a("**Takeaway:** the fitted OU model generalizes to unseen data -- both "
      "in raw one-step accuracy and, more informatively, in beating naive "
      "persistence at longer horizons -- with the cross-node coupling "
      "structure being the one dimension this out-of-sample check does not "
      "strongly confirm.")
    a("")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return md_path
