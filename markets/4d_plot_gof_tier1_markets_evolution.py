#!/usr/bin/env python3
"""Plot markets Tier-1 GoF as a function of time (window end-date,
WINDOW_TIME='end'). Internal audit only -- reads gof_tier1_markets.npz;
writes only gof_tier1_markets_evolution.png under reports/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
NPZ_PATH = _HERE / "reports" / "gof_tier1_markets.npz"
OUTPUT_PATH = _HERE / "reports" / "gof_tier1_markets_evolution.png"


def make_figure(npz_path=NPZ_PATH):
    with np.load(npz_path, allow_pickle=True) as d:
        window_ends = d["window_ends"]
        r_FC_by_window = d["r_FC_by_window"]
        r_COVtau_by_window = d["r_COVtau_by_window"]
        covtau_lags = d["covtau_lags"]
        fit_lags = set(d["fit_lags"])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(window_ends, r_FC_by_window, color="tab:blue", lw=1.5, label="r_FC")
    colors = ["tab:orange", "tab:green", "tab:red", "tab:purple"]
    for i, tau in enumerate(covtau_lags):
        kind = "fit" if tau in fit_lags else "independent"
        ax.plot(
            window_ends,
            r_COVtau_by_window[:, i],
            color=colors[i % len(colors)],
            lw=1.5,
            label=f"r_COVtau (tau={tau}, {kind})",
        )

    ax.set_xlabel("Window end date (decimal year, WINDOW_TIME='end')")
    ax.set_ylabel("Pearson r")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_title("Markets Tier-1 GoF vs. time (12-month windows, 1-month step)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def main():
    fig = make_figure()
    fig.savefig(OUTPUT_PATH, dpi=150)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
