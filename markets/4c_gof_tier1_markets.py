#!/usr/bin/env python3
"""Harmonized Tier-1 GoF recompute for markets (2026-08-26-harmonized-gof-tier1).
Internal audit only. Read-only against existing markets artifacts; no refit.
Writes only under reports/.

Uses the 129-window GD-refined sliding-window run (12mo window, 1mo step,
2016-2026) so Tier-1 can be reported as a function of time (one row per
window, WINDOW_TIME='end'), analogous to neuro's one-row-per-task table.

12mo chosen as primary window length over 6mo/24mo after comparing all
three (see docs/superpowers/reports/window_length_comparison note in
TODO.md): independent-lag (tau=3) GoF is higher for shorter windows because
a shorter window is more locally stationary (fewer regime changes for a
single constant-Gamma,Q OU fit to average over), not because of overfitting
-- longer windows have more data (less estimation noise) yet score worse,
which rules out overfitting as the explanation. 12mo balances that
stationarity benefit against 6mo's noisier, sharper transient crashes."""
import importlib.util
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = (
    PROJECT_DIR
    / "Results_notebook_overlapping_windows_causal"
    / "TICKERS_2015_2_GICS"
    / "Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]"
)
SLIDING_WINDOW_NPZ = RUN_DIR / "sliding_window_12mo_step1mo.npz"
FINANCIAL_NPZ = RUN_DIR / "financial_processed.npz"

# This run's causal preprocessing uses dt=1.0 (one trading day); see
# 1c. Preprocess -- CAUSAL cell in IVFDT_Markets_Standard_OU_windows_overlapping.ipynb.
DT = 1.0

_HERE = Path(__file__).resolve().parent

_PRIMARY_SPEC = importlib.util.spec_from_file_location(
    "gof_primary_tier1", PROJECT_DIR / "4a_gof_primary_tier1.py"
)
assert _PRIMARY_SPEC is not None and _PRIMARY_SPEC.loader is not None
gof_primary_tier1 = importlib.util.module_from_spec(_PRIMARY_SPEC)
_PRIMARY_SPEC.loader.exec_module(gof_primary_tier1)

# This run's gradient-descent refinement (refine_ou_gamma_gradient_descent)
# jointly targets tau_lag1=1, tau_lag2=2 (both seen by the fit). tau=3 is
# never targeted -- the independent-lag test, analogous to neuro's.
FIT_LAGS = (1, 2)
INDEPENDENT_LAGS = (3,)
TAU_LAGS = FIT_LAGS + INDEPENDENT_LAGS

NON_INDEPENDENCE_CAVEAT = (
    "Windows are heavily overlapping/non-independent (see "
    "docs/superpowers/reports/2026-08-24-gof-methodology-audit.md); the "
    "averaged value is not an N-independent-sample precision statement."
)


def _decimal_year_to_date(value):
    year = int(np.floor(value))
    frac = value - year
    return np.datetime64(f"{year}-01-01") + np.timedelta64(int(round(frac * 365.25)), "D")


def empirical_window_slice(dates, window_start_decimal_year, window_end_decimal_year):
    """Row range [start_idx, end_idx] (inclusive) in `dates`/`X` matching a
    run's decimal-year `window_starts`/`window_ends` entry pair."""
    dates64 = np.asarray(dates).astype("datetime64[D]")
    start_target = _decimal_year_to_date(window_start_decimal_year)
    end_target = _decimal_year_to_date(window_end_decimal_year)
    start_idx = int(np.searchsorted(dates64, start_target, side="left"))
    end_idx = int(np.searchsorted(dates64, end_target, side="right") - 1)
    return start_idx, end_idx


def compute_tier1_markets_window(X_window, Gamma, Q, dt, tau_lags=TAU_LAGS):
    """Full off-diagonal Tier-1 r_FC/r_COVtau (+ mse/rmse) for one window.
    Thin wrapper: delegates to the shared production module
    (4a_gof_primary_tier1.py) so the audit and the notebook's primary GoF
    section share one implementation."""
    return gof_primary_tier1.compute_gof_window(X_window, Gamma, Q, dt, tau_lags)


def compute_tier1_markets(tau_lags=TAU_LAGS):
    with np.load(SLIDING_WINDOW_NPZ, allow_pickle=True) as run:
        Gamma_arr = run["Gamma_arr"]
        Q_cov_arr = run["Q_cov_arr"]
        window_starts = run["window_starts"]
        window_ends = run["window_ends"]

    with np.load(FINANCIAL_NPZ, allow_pickle=True) as fin:
        X = fin["X"]
        dates = fin["dates"]

    n_windows = Gamma_arr.shape[0]
    per_window = []
    for i in range(n_windows):
        start_idx, end_idx = empirical_window_slice(
            dates, float(window_starts[i]), float(window_ends[i])
        )
        X_window = X[start_idx : end_idx + 1]
        per_window.append(
            compute_tier1_markets_window(X_window, Gamma_arr[i], Q_cov_arr[i], DT, tau_lags)
        )

    averaged = {key: float(np.nanmean([w[key] for w in per_window])) for key in per_window[0]}
    return {
        "domain": "markets",
        "n_windows": n_windows,
        "tau_lags": tau_lags,
        "window_ends": np.asarray(window_ends, dtype=float),
        "per_window": per_window,
        "averaged": averaged,
        "non_independence_caveat": NON_INDEPENDENCE_CAVEAT,
    }


def _write_report(result, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "gof_tier1_markets.npz"
    avg = result["averaged"]
    lags = result["tau_lags"]
    per_window = result["per_window"]
    np.savez(
        npz_path,
        n_windows=result["n_windows"],
        covtau_lags=np.array(lags),
        window_ends=result["window_ends"],
        r_FC=avg["r_FC"],
        mse_FC=avg["mse_FC"],
        rmse_FC=avg["rmse_FC"],
        r_COVtau=np.array([avg[f"r_COVtau_tau{tau}"] for tau in lags]),
        mse_COVtau=np.array([avg[f"mse_COVtau_tau{tau}"] for tau in lags]),
        rmse_COVtau=np.array([avg[f"rmse_COVtau_tau{tau}"] for tau in lags]),
        r_FC_by_window=np.array([w["r_FC"] for w in per_window]),
        r_COVtau_by_window=np.array(
            [[w[f"r_COVtau_tau{tau}"] for tau in lags] for w in per_window]
        ),
        fit_lags=np.array(FIT_LAGS),
        independent_lags=np.array(INDEPENDENT_LAGS),
        non_independence_caveat=result["non_independence_caveat"],
    )

    lines = [
        "# Markets Tier-1 Harmonized GoF",
        "",
        "Internal audit only (`docs/superpowers/specs/2026-08-26-harmonized-gof-tier1-design.md`).",
        f"Source: `Gamma_arr`/`Q_cov_arr` from {SLIDING_WINDOW_NPZ.relative_to(PROJECT_DIR)} "
        f"(gradient-descent-refined fit, no refit here); empirical data from "
        f"{FINANCIAL_NPZ.relative_to(PROJECT_DIR)}.",
        "",
        f"Windows averaged: {result['n_windows']} "
        f"(end dates {result['window_ends'].min():.3f}-{result['window_ends'].max():.3f}). "
        f"{result['non_independence_caveat']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| r_FC | {avg['r_FC']:.6f} |",
    ]
    for tau in lags:
        kind = "fit lag" if tau in FIT_LAGS else "independent lag (never fit)"
        lines.append(f"| r_COVtau (tau={tau}, {kind}) | {avg[f'r_COVtau_tau{tau}']:.6f} |")
    lines += [
        "",
        "Per-window GoF-vs-time: see `gof_tier1_markets_evolution.png` "
        "(4d_plot_gof_tier1_markets_evolution.py), sourced from this NPZ's "
        "`window_ends`/`r_FC_by_window`/`r_COVtau_by_window`.",
    ]
    (out_dir / "gof_tier1_markets.md").write_text("\n".join(lines) + "\n")
    return npz_path


def main():
    result = compute_tier1_markets()
    out_dir = _HERE / "reports"
    npz_path = _write_report(result, out_dir)
    print(f"Wrote {npz_path}")


if __name__ == "__main__":
    main()
