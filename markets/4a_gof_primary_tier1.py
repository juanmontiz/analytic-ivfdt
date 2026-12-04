#!/usr/bin/env python3
"""Primary Tier-1 GoF for markets sliding-window OU fits: full off-diagonal
FC (equal-time covariance) and COVtau (lagged covariance) pattern match
between model and data, per window, plotted vs time.

Same methodology as the neuro application's GoF_HCP_LinHopf_* folders and
this project's harmonized audit: fit-lag vs independent-lag
distinction (a lag only counts as evidence if the fit never targeted it),
no refit -- this module scores already-fitted (Gamma, Q) pairs.

Production module: imported by the main notebook
(IVFDT_Markets_Standard_OU_windows_overlapping.ipynb) to build its primary
GoF section, and by 4c_gof_tier1_markets.py's read-only audit.
"""
import importlib.util
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent

_METRICS_SPEC = importlib.util.spec_from_file_location(
    "gof_metrics", _HERE / "4b_gof_metrics.py"
)
assert _METRICS_SPEC is not None and _METRICS_SPEC.loader is not None
gof_metrics = importlib.util.module_from_spec(_METRICS_SPEC)
_METRICS_SPEC.loader.exec_module(gof_metrics)

_FIT_SPEC = importlib.util.spec_from_file_location(
    "ou_parameters_fitting", _HERE / "3_ou_parameters_fitting.py"
)
assert _FIT_SPEC is not None and _FIT_SPEC.loader is not None
ou_parameters_fitting = importlib.util.module_from_spec(_FIT_SPEC)
_FIT_SPEC.loader.exec_module(ou_parameters_fitting)


def compute_gof_window(X_window, Gamma, Q, dt, tau_lags):
    """Full off-diagonal r_FC/r_COVtau for one already-fitted window. Both
    empirical and model sides are normalized by the same empirical-variance
    reference (sigma_outer), per _ou_gd_predict's own documented convention."""
    x_dm = X_window - X_window.mean(axis=0)
    T, n = x_dm.shape

    C0_emp = (x_dm.T @ x_dm) / T
    std_emp = np.sqrt(np.maximum(np.diag(C0_emp), 1e-12))
    sigma_outer = np.outer(std_emp, std_emp)
    C0_emp_norm = C0_emp / sigma_outer

    V_inf, preds = ou_parameters_fitting._ou_gd_predict(
        Gamma, Q, dt, tau_lags, sigma_outer=sigma_outer
    )
    V_inf_norm = V_inf / sigma_outer

    mask = gof_metrics.full_offdiag_mask(n)
    result = {
        "r_FC": gof_metrics.pearson_r_masked(C0_emp_norm, V_inf_norm, mask),
        "mse_FC": gof_metrics.mse_masked(C0_emp_norm, V_inf_norm, mask),
        "rmse_FC": gof_metrics.rmse_masked(C0_emp_norm, V_inf_norm, mask),
        "nrmse_FC": gof_metrics.nrmse_masked(C0_emp_norm, V_inf_norm, mask),
    }

    for tau, (_, C_tau_model_norm) in zip(tau_lags, preds):
        C_tau_emp = (x_dm[tau:].T @ x_dm[: T - tau]) / (T - tau)
        C_tau_emp_norm = C_tau_emp / sigma_outer
        result[f"r_COVtau_tau{tau}"] = gof_metrics.pearson_r_masked(
            C_tau_emp_norm, C_tau_model_norm, mask
        )
        result[f"mse_COVtau_tau{tau}"] = gof_metrics.mse_masked(
            C_tau_emp_norm, C_tau_model_norm, mask
        )
        result[f"rmse_COVtau_tau{tau}"] = gof_metrics.rmse_masked(
            C_tau_emp_norm, C_tau_model_norm, mask
        )
        result[f"nrmse_COVtau_tau{tau}"] = gof_metrics.nrmse_masked(
            C_tau_emp_norm, C_tau_model_norm, mask
        )

    return result


def compute_gof_evolution(X_windows, Gamma_arr, Q_cov_arr, window_ends, dt,
                           fit_lags, independent_lags):
    """Loop already-sliced per-window data (e.g. notebook's `window_proc`
    values) and already-fitted (Gamma, Q) arrays; no date-slicing needed --
    that is only required when reconstructing windows from a persisted full
    series (see 4c_gof_tier1_markets.py)."""
    tau_lags = tuple(fit_lags) + tuple(independent_lags)
    n_windows = len(X_windows)
    r_FC = np.full(n_windows, np.nan)
    r_COVtau = np.full((n_windows, len(tau_lags)), np.nan)
    nrmse_FC = np.full(n_windows, np.nan)
    nrmse_COVtau = np.full((n_windows, len(tau_lags)), np.nan)

    for i in range(n_windows):
        w = compute_gof_window(X_windows[i], Gamma_arr[i], Q_cov_arr[i], dt, tau_lags)
        r_FC[i] = w["r_FC"]
        nrmse_FC[i] = w["nrmse_FC"]
        for j, tau in enumerate(tau_lags):
            r_COVtau[i, j] = w[f"r_COVtau_tau{tau}"]
            nrmse_COVtau[i, j] = w[f"nrmse_COVtau_tau{tau}"]

    return {
        "window_ends": np.asarray(window_ends, dtype=float),
        "r_FC": r_FC,
        "r_COVtau": r_COVtau,
        "nrmse_FC": nrmse_FC,
        "nrmse_COVtau": nrmse_COVtau,
        "tau_lags": tau_lags,
        "fit_lags": tuple(fit_lags),
        "independent_lags": tuple(independent_lags),
    }


def plot_gof_evolution(result, title=None, ax=None):
    """FC + one line per COVtau lag vs window end date (decimal year),
    colored/labeled by fit vs independent lag."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.5))
    else:
        fig = ax.figure

    window_ends = result["window_ends"]
    fit_lags = set(result["fit_lags"])
    colors = ["tab:orange", "tab:green", "tab:red", "tab:purple"]

    ax.plot(window_ends, result["r_FC"], color="tab:blue", lw=1.5, label="r_FC")
    for i, tau in enumerate(result["tau_lags"]):
        kind = "fit" if tau in fit_lags else "independent"
        ax.plot(
            window_ends,
            result["r_COVtau"][:, i],
            color=colors[i % len(colors)],
            lw=1.5,
            label=f"r_COVtau (tau={tau}, {kind})",
        )

    ax.set_xlabel("Window end date (decimal year)")
    ax.set_ylabel("Pearson r")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_title(title or "Primary Tier-1 GoF vs. time")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def plot_gof_amplitude_evolution(result, title=None, ax=None):
    """FC + one line per COVtau lag's amplitude score (1-NRMSE) vs window
    end date. Companion figure to plot_gof_evolution: same lines/labels/
    colors, but tracking amplitude match instead of pattern correlation."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.5))
    else:
        fig = ax.figure

    window_ends = result["window_ends"]
    fit_lags = set(result["fit_lags"])
    colors = ["tab:orange", "tab:green", "tab:red", "tab:purple"]

    ax.plot(window_ends, 1.0 - result["nrmse_FC"], color="tab:blue", lw=1.5, label="1-NRMSE_FC")
    for i, tau in enumerate(result["tau_lags"]):
        kind = "fit" if tau in fit_lags else "independent"
        ax.plot(
            window_ends,
            1.0 - result["nrmse_COVtau"][:, i],
            color=colors[i % len(colors)],
            lw=1.5,
            label=f"1-NRMSE_COVtau (tau={tau}, {kind})",
        )

    ax.set_xlabel("Window end date (decimal year)")
    ax.set_ylabel("1 - NRMSE (amplitude score)")
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--")
    ax.axhline(0.0, color="black", linewidth=0.5, linestyle="-")
    ax.set_title(title or "Primary Tier-1 GoF amplitude score vs. time")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig
