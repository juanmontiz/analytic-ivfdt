#!/usr/bin/env python3
"""Plot chronological 80/20 held-out validation metrics (4e_window_validation.py)
as a function of time (window end-date, WINDOW_TIME='end'). Internal audit
only -- reads validation_* arrays directly from the sliding-window npz (no
recompute); writes three PNGs under reports/.

Default run: DEFAULT_TICKERS = TICKERS_1985_2_GICS, 12mo window / 1mo step,
GD-refined + multistart (see README.md "Ticker sets"). Pass a different
npz_path to any make_*_figure()/main() to plot another run.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
PROJECT_DIR = _HERE.parent
NPZ_PATH = (
    PROJECT_DIR
    / "Results_notebook_overlapping_windows_causal"
    / "TICKERS_1985_2_GICS"
    / "Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]"
    / "sliding_window_12mo_step1mo.npz"
)
REPORTS_DIR = _HERE / "reports"


def _load_ok(npz_path):
    """Load window_ends plus an 'ok' mask from validation_status (windows
    where the 80/20 split/refit/covariance chain fully succeeded)."""
    d = np.load(npz_path, allow_pickle=True)
    window_ends = np.asarray(d["window_ends"])
    ok = np.asarray(d["validation_status"]) == "ok"
    return d, window_ends, ok


def _masked(arr, ok):
    arr = np.asarray(arr, dtype=float)
    out = arr.copy()
    out[~ok] = np.nan
    return out


def make_skill_figure(npz_path=NPZ_PATH):
    """One-step-ahead R^2 and skill-vs-baseline (persistence, train-mean)."""
    d, window_ends, ok = _load_ok(npz_path)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax = axes[0]
    ax.plot(window_ends, _masked(d["validation_ou_r2_global"], ok),
            color="tab:blue", lw=1.5, label="OU one-step $R^2$ (held-out)")
    ax.axhline(0.0, color="gray", lw=0.5, linestyle="--")
    ax.set_ylabel("$R^2$ (global)")
    ax.set_title("Held-out one-step forecast $R^2$ vs. time (80/20 chronological split)")
    ax.legend(loc="lower left")

    ax = axes[1]
    ax.plot(window_ends, _masked(d["validation_ou_skill_vs_persistence"], ok),
            color="tab:orange", lw=1.5, label="skill vs. persistence")
    ax.plot(window_ends, _masked(d["validation_ou_skill_vs_train_mean"], ok),
            color="tab:green", lw=1.5, label="skill vs. train-mean")
    ax.axhline(0.0, color="gray", lw=0.5, linestyle="--")
    ax.set_xlabel("Window end date (decimal year, WINDOW_TIME='end')")
    ax.set_ylabel(r"skill $= 1 - \mathrm{mse}_{\mathrm{OU}}/\mathrm{mse}_{\mathrm{baseline}}$")
    ax.set_title("Held-out one-step skill vs. naive baselines (>0 = OU beats baseline)")
    ax.legend(loc="lower left")

    fig.tight_layout()
    return fig


def make_horizon_figure(npz_path=NPZ_PATH):
    """Multi-horizon forecast skill (vs. horizon-matched persistence) vs. time."""
    d, window_ends, ok = _load_ok(npz_path)
    horizons = d["validation_requested_horizons"]
    skill = d["validation_horizon_skill"]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for i, h in enumerate(horizons):
        ax.plot(window_ends, _masked(skill[:, i], ok), color=colors[i % len(colors)],
                 lw=1.5, label=f"h={h}")
    ax.axhline(0.0, color="gray", lw=0.5, linestyle="--")
    ax.set_xlabel("Window end date (decimal year, WINDOW_TIME='end')")
    ax.set_ylabel("skill vs. horizon-matched persistence")
    ax.set_title("Held-out multi-horizon forecast skill vs. time")
    ax.legend(loc="lower left", title="forecast horizon (steps)")
    fig.tight_layout()
    return fig


def make_covariance_lag_figure(npz_path=NPZ_PATH):
    """Held-out lagged cross-node covariance: empirical vs. model-implied
    (Phi^lag @ V_inf), correlation vs. time -- tests the fitted coupling
    structure, not just each node's own marginal dynamics."""
    d, window_ends, ok = _load_ok(npz_path)
    lags = d["validation_requested_covariance_lags"]
    corr = d["validation_covariance_correlation"]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = ["tab:purple", "tab:brown", "tab:cyan"]
    for i, lag in enumerate(lags):
        ax.plot(window_ends, _masked(corr[:, i], ok), color=colors[i % len(colors)],
                 lw=1.5, label=f"lag={lag}")
    ax.axhline(1.0, color="gray", lw=0.5, linestyle="--")
    ax.set_xlabel("Window end date (decimal year, WINDOW_TIME='end')")
    ax.set_ylabel("Pearson r (empirical vs. model-implied lagged covariance)")
    ax.set_title("Held-out cross-node lagged-covariance correlation vs. time")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def main(npz_path=NPZ_PATH):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "holdout_validation_skill_evolution.png": make_skill_figure(npz_path),
        "holdout_validation_horizon_evolution.png": make_horizon_figure(npz_path),
        "holdout_validation_covariance_lag_evolution.png": make_covariance_lag_figure(npz_path),
    }
    for name, fig in figures.items():
        out_path = REPORTS_DIR / name
        fig.savefig(out_path, dpi=150)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
