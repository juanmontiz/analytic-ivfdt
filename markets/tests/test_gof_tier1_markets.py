import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).parents[1] / "4c_gof_tier1_markets.py"
SPEC = importlib.util.spec_from_file_location("gof_tier1_markets", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gof_tier1_markets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gof_tier1_markets)


def test_empirical_window_slice_recovers_documented_window():
    with np.load(gof_tier1_markets.FINANCIAL_NPZ, allow_pickle=True) as fin:
        real_dates = fin["dates"]

    start_idx, end_idx = gof_tier1_markets.empirical_window_slice(real_dates, 2015.0, 2016.0)
    assert start_idx == 0
    assert end_idx == 250
    assert real_dates[start_idx] == "2015-01-05"
    assert real_dates[end_idx] == "2015-12-31"


def test_compute_tier1_markets_window_reproduces_known_values():
    with np.load(gof_tier1_markets.SLIDING_WINDOW_NPZ, allow_pickle=True) as run:
        Gamma = run["Gamma_arr"][0]
        Q = run["Q_cov_arr"][0]
        window_start = float(run["window_starts"][0])
        window_end = float(run["window_ends"][0])

    with np.load(gof_tier1_markets.FINANCIAL_NPZ, allow_pickle=True) as fin:
        X = fin["X"]
        dates = fin["dates"]

    start_idx, end_idx = gof_tier1_markets.empirical_window_slice(dates, window_start, window_end)
    X_window = X[start_idx : end_idx + 1]

    result = gof_tier1_markets.compute_tier1_markets_window(
        X_window, Gamma, Q, gof_tier1_markets.DT, (1, 2, 3)
    )

    assert np.isclose(result["r_FC"], 0.9795613656487897, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau1"], 0.9458730933565067, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau2"], 0.9321612997004668, rtol=1e-4)
    assert np.isclose(result["r_COVtau_tau3"], 0.6821723643493856, rtol=1e-4)


def test_fit_lag_vs_independent_lag_labels():
    assert gof_tier1_markets.FIT_LAGS == (1, 2)
    assert gof_tier1_markets.INDEPENDENT_LAGS == (3,)


def test_compute_tier1_markets_returns_one_row_per_window():
    result = gof_tier1_markets.compute_tier1_markets()
    assert result["domain"] == "markets"
    assert result["n_windows"] == 129
    assert result["n_windows"] == len(result["per_window"])
    assert len(result["window_ends"]) == result["n_windows"]
    assert np.isfinite(result["averaged"]["r_FC"])
    assert "overlapping" in result["non_independence_caveat"]


def test_compute_tier1_markets_window_ends_are_sorted_and_span_run():
    result = gof_tier1_markets.compute_tier1_markets()
    window_ends = result["window_ends"]
    assert np.all(np.diff(window_ends) > 0)
    assert np.isclose(window_ends[0], 2016.0)
    assert np.isclose(window_ends[-1], 2026.66666667, rtol=1e-6)
