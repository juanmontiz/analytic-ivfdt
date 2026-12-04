import importlib.util
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_DIR / "4a_gof_primary_tier1.py"
SPEC = importlib.util.spec_from_file_location("gof_primary_tier1", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gof_primary_tier1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gof_primary_tier1)

RUN_DIR = (
    PROJECT_DIR
    / "Results_notebook_overlapping_windows_causal"
    / "TICKERS_2015_2_GICS"
    / "Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]"
)


def test_compute_gof_window_reproduces_known_values():
    with np.load(RUN_DIR / "sliding_window_12mo_step1mo.npz", allow_pickle=True) as run:
        Gamma = run["Gamma_arr"][0]
        Q = run["Q_cov_arr"][0]

    with np.load(RUN_DIR / "financial_processed.npz", allow_pickle=True) as fin:
        X = fin["X"][:251]

    result = gof_primary_tier1.compute_gof_window(X, Gamma, Q, 1.0, (1, 2, 3))

    assert np.isclose(result["r_FC"], 0.9795613656487897, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau1"], 0.9458730933565067, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau2"], 0.9321612997004668, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau3"], 0.6821723643493856, rtol=1e-4)
    assert np.isclose(result["nrmse_FC"], 0.0686365208077108, rtol=1e-4)
    assert np.isclose(result["nrmse_COVtau_tau1"], 0.13961026584254568, rtol=1e-4)
    assert np.isclose(result["nrmse_COVtau_tau2"], 0.5785495321695651, rtol=1e-4)
    assert np.isclose(result["nrmse_COVtau_tau3"], 0.4565909545882647, rtol=1e-4)


def test_compute_gof_evolution_returns_one_row_per_window_with_fit_independent_labels():
    with np.load(RUN_DIR / "sliding_window_12mo_step1mo.npz", allow_pickle=True) as run:
        Gamma_arr = run["Gamma_arr"][:3]
        Q_cov_arr = run["Q_cov_arr"][:3]
        window_ends = run["window_ends"][:3]

    with np.load(RUN_DIR / "financial_processed.npz", allow_pickle=True) as fin:
        X = fin["X"]

    X_windows = [X[:251], X[21:272], X[42:293]]

    result = gof_primary_tier1.compute_gof_evolution(
        X_windows, Gamma_arr, Q_cov_arr, window_ends, dt=1.0,
        fit_lags=(1, 2), independent_lags=(3,),
    )

    assert result["r_FC"].shape == (3,)
    assert result["r_COVtau"].shape == (3, 3)
    assert result["nrmse_FC"].shape == (3,)
    assert result["nrmse_COVtau"].shape == (3, 3)
    assert result["tau_lags"] == (1, 2, 3)
    assert result["fit_lags"] == (1, 2)
    assert result["independent_lags"] == (3,)
    assert np.isclose(result["r_FC"][0], 0.9795613656487897, rtol=1e-4)
    assert np.isclose(result["nrmse_FC"][0], 0.0686365208077108, rtol=1e-4)


def test_plot_gof_evolution_produces_figure_with_expected_legend_labels():
    result = {
        "window_ends": np.array([2016.0, 2016.1]),
        "r_FC": np.array([0.98, 0.97]),
        "r_COVtau": np.array([[0.95, 0.93, 0.68], [0.94, 0.92, 0.65]]),
        "tau_lags": (1, 2, 3),
        "fit_lags": (1, 2),
        "independent_lags": (3,),
    }
    fig = gof_primary_tier1.plot_gof_evolution(result, title="test")
    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    assert "r_COVtau (tau=3, independent)" in labels
    assert "r_COVtau (tau=1, fit)" in labels


def test_plot_gof_amplitude_evolution_produces_figure_with_expected_legend_labels():
    result = {
        "window_ends": np.array([2016.0, 2016.1]),
        "nrmse_FC": np.array([0.07, 0.08]),
        "nrmse_COVtau": np.array([[0.14, 0.58, 0.46], [0.15, 0.60, 0.48]]),
        "tau_lags": (1, 2, 3),
        "fit_lags": (1, 2),
        "independent_lags": (3,),
    }
    fig = gof_primary_tier1.plot_gof_amplitude_evolution(result, title="test")
    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    assert "1-NRMSE_COVtau (tau=3, independent)" in labels
    assert "1-NRMSE_COVtau (tau=1, fit)" in labels
    assert "1-NRMSE_FC" in labels
