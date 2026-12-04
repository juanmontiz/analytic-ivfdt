import importlib.util
from pathlib import Path

import numpy as np
from scipy import signal as scipy_signal


MODULE_PATH = Path(__file__).parents[1] / "4e_window_validation.py"
SPEC = importlib.util.spec_from_file_location("window_validation", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
window_validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(window_validation)

PROCESSING_PATH = Path(__file__).parents[1] / "1_ts_processing.py"
PROCESSING_SPEC = importlib.util.spec_from_file_location("ts_processing", PROCESSING_PATH)
assert PROCESSING_SPEC is not None and PROCESSING_SPEC.loader is not None
ts_processing = importlib.util.module_from_spec(PROCESSING_SPEC)
PROCESSING_SPEC.loader.exec_module(ts_processing)


def _stable_data(n=50):
    rng = np.random.default_rng(12)
    phi = np.array([[0.72, 0.08], [-0.04, 0.61]])
    x = np.empty((n, 2))
    x[0] = [4.0, -2.0]
    for index in range(1, n):
        x[index] = phi @ x[index - 1] + rng.normal(scale=0.08, size=2)
    return x, phi


def test_validation_uses_train_only_centering_boundary_and_metrics():
    data, phi = _stable_data()
    received = []

    def fit_callback(train):
        received.append(train.copy())
        return {
            "Phi": phi,
            "Gamma": np.eye(2),
            "Q": np.eye(2) * 0.01,
            "V_inf": np.eye(2),
            "Sigma_eps": np.eye(2) * 0.01,
        }

    result = window_validation.validate_ou_window(data, fit_callback, horizons=(1, 3), covariance_lags=(1,))

    split = 40
    train_mean = data[:split].mean(axis=0)
    previous = data[split - 1] - train_mean
    expected_target = data[split] - train_mean
    expected_prediction = phi @ previous
    expected_covariance = np.eye(2) - phi @ phi.T
    expected_nll = 0.5 * (
        2 * np.log(2 * np.pi) + np.log(np.linalg.det(expected_covariance))
        + (expected_target - expected_prediction) @ np.linalg.inv(expected_covariance)
        @ (expected_target - expected_prediction)
    )

    assert len(received) == 1
    assert np.array_equal(received[0], data[:split])
    assert result["status"] == "ok"
    assert result["protocol"] == "chronological_train_test_train_centered"
    assert result["split_index"] == split
    assert result["n_train"] == split
    assert result["n_test"] == 10
    assert np.allclose(result["train_mean"], train_mean)
    assert np.allclose(result["one_step_target"][0], expected_target)
    assert np.allclose(result["one_step_prediction"][0], expected_prediction)
    assert np.isclose(result["ou_one_step_nll_per_transition"][0], expected_nll, rtol=1e-10)
    assert np.isclose(result["ou_one_step_nll"], result["ou_one_step_nll_per_transition"].mean())
    assert np.isfinite(result["r2_global"])
    assert result["r2_per_node"].shape == (2,)
    assert result["h1_status"] == "ok"
    assert np.isfinite(result["h1_rmse"])
    assert result["cov_lag1_status"] == "ok"
    assert np.isfinite(result["cov_lag1_correlation"])
    assert "residual_ljung_box" in result
    assert "residual_hosking" in result
    assert "train_Phi" in result
    assert "train_Gamma" in result
    assert "train_Q" in result
    assert "train_V_inf" in result
    assert "stability_margin" in result
    assert "stability_status" in result
    assert "ou_skill_vs_persistence" in result
    assert "ou_skill_vs_train_mean" in result
    assert "persistence_relative_mse_skill" not in result
    assert "zero_baseline_relative_mse_skill" not in result
    assert "train_mean_baseline_relative_mse_skill" not in result


def test_preprocessing_callback_receives_sole_split_and_carries_filter_state_to_test():
    rng = np.random.default_rng(13)
    raw = rng.normal(size=(50, 2))
    received = {}

    def preprocess_callback(train_raw, test_raw):
        received["train_raw"] = train_raw.copy()
        received["test_raw"] = test_raw.copy()
        train, state = ts_processing.fit_validation_preprocessor(
            train_raw, demean=True, detrend=False, bandpass=(None, 1 / 5),
            filter_order=4, dt=1.0,
        )
        test = ts_processing.transform_validation_test(test_raw, state)
        received["train"] = train.copy()
        received["test"] = test.copy()
        received["state"] = state
        return train, test

    def fit_callback(train):
        received["fit_train"] = train.copy()
        return {
            "Phi": np.eye(2) * 0.5,
            "Gamma": np.eye(2),
            "Q": np.eye(2),
            "V_inf": np.eye(2),
        }

    result = window_validation.validate_ou_window(
        raw, fit_callback, horizons=(1,), covariance_lags=(1,),
        preprocess_callback=preprocess_callback,
    )

    split = int(len(raw) * 0.8)
    train_mean = received["train"].mean(axis=0)
    assert np.array_equal(received["train_raw"], raw[:split])
    assert np.array_equal(received["test_raw"], raw[split:])
    assert np.allclose(received["fit_train"], received["train"])
    stateful_test, _ = scipy_signal.sosfilt(
        received["state"]["sos"],
        received["test_raw"] - received["state"]["train_mean"],
        axis=0,
        zi=received["state"]["zf"],
    )
    cold_start_test = scipy_signal.sosfilt(
        received["state"]["sos"],
        received["test_raw"] - received["state"]["train_mean"], axis=0,
    )
    assert np.allclose(received["test"], stateful_test)
    assert not np.allclose(received["test"], cold_start_test)
    assert np.allclose(result["one_step_target"][0], received["test"][0] - train_mean)
    assert np.allclose(
        result["one_step_prediction"][0],
        0.5 * (received["train"][-1] - train_mean),
    )


def test_insufficient_horizon_returns_nan_and_explicit_status():
    data, phi = _stable_data(n=10)

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2)}

    result = window_validation.validate_ou_window(data, fit_callback, horizons=(3,))

    assert result["h3_status"] == "insufficient_test_observations"
    assert np.isnan(result["h3_rmse"])
    assert np.isnan(result["h3_relative_mse_skill"])


def test_singular_callback_covariance_does_not_override_ou_covariance():
    data, phi = _stable_data()

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2),
                "Sigma_eps": np.array([[1.0, 1.0], [1.0, 1.0]])}

    result = window_validation.validate_ou_window(data, fit_callback)

    assert result["status"] == "ok"
    assert result["nll_status"] == "ok"
    assert np.isfinite(result["ou_one_step_nll"])

    def reduced_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2)}

    reduced = window_validation.validate_ou_window(data, reduced_callback)
    assert np.isclose(result["ou_one_step_nll"], reduced["ou_one_step_nll"])


def test_indefinite_callback_covariance_does_not_override_ou_covariance():
    data, phi = _stable_data()

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2),
                "Sigma_eps": -np.eye(2)}

    result = window_validation.validate_ou_window(data, fit_callback)

    assert result["status"] == "ok"
    assert result["nll_status"] == "ok"
    assert np.isfinite(result["ou_one_step_nll"])


def test_default_requests_skills_and_invalid_config_do_not_abort():
    data, phi = _stable_data()

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2)}

    result = window_validation.validate_ou_window(data, fit_callback)
    for horizon in (1, 3, 6, 12):
        assert "h{}_status".format(horizon) in result
        assert "h{}_rmse".format(horizon) in result
    for lag in (3, 6, 12):
        assert "cov_lag{}_status".format(lag) in result
        assert "cov_lag{}_relative_frobenius_error".format(lag) in result
    assert np.isclose(
        result["ou_skill_vs_train_mean"],
        1.0 - result["mse"] / result["train_mean_baseline_mse"],
    )

    invalid = window_validation.validate_ou_window(data, fit_callback, horizons=object(), covariance_lags=None)
    assert invalid["status"] == "ok"
    assert invalid["validation_config_status"] == "invalid_horizons_and_covariance_lags"
    assert np.isnan(invalid["h1_rmse"])
    assert invalid["h1_status"] == "invalid_validation_config"
    assert np.isnan(invalid["cov_lag3_correlation"])
    assert invalid["cov_lag3_status"] == "invalid_validation_config"


def test_invalid_data_and_train_fraction_return_status_records():
    data, phi = _stable_data()

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2)}

    for invalid_data in ([[1.0], [2.0, 3.0]], [["not-a-number"]]):
        assert window_validation.validate_ou_window(invalid_data, fit_callback)["status"] == "invalid_data"
    for fraction in ("bad", np.nan, np.inf, [0.8]):
        assert window_validation.validate_ou_window(data, fit_callback, train_fraction=fraction)["status"] == "invalid_train_fraction"

    split = window_validation.validate_ou_window(data, fit_callback, train_fraction=0.01)
    for result in (window_validation.validate_ou_window([["not-a-number"]], fit_callback),
                   window_validation.validate_ou_window(data, fit_callback, train_fraction="bad"), split):
        assert result["covariance_status"] == "unavailable"
        assert result["residual_diagnostics_status"] == "unavailable"


def test_fit_and_matrix_early_returns_mark_unavailable_diagnostics():
    data, phi = _stable_data()

    def failed_fit(train):
        raise RuntimeError("fit failed")

    def invalid_matrix_fit(train):
        return {"Phi": phi[:1], "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2)}

    for callback, status in ((failed_fit, "fit_callback_failed"), (invalid_matrix_fit, "invalid_fit_matrices")):
        result = window_validation.validate_ou_window(data, callback)
        assert result["status"] == status
        assert result["covariance_status"] == "unavailable"
        assert result["residual_diagnostics_status"] == "unavailable"


def test_derived_covariance_nonsymmetry_and_requested_values():
    data, phi = _stable_data()
    v_inf = np.eye(2)

    def derived_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2) * 99, "V_inf": v_inf}

    result = window_validation.validate_ou_window(
        data, derived_callback, horizons=(1, "bad", -2), covariance_lags=(1, 0)
    )
    expected_covariance = v_inf - phi @ v_inf @ phi.T
    assert np.allclose(result["Sigma_eps"], expected_covariance)
    assert result["requested_horizons"] == (1, "bad", -2)
    assert result["requested_covariance_lags"] == (1, 0)
    assert result["h1_status"] == "ok"
    assert result["h_invalid_2_status"] == "invalid_requested_horizon"
    assert result["h_invalid_3_status"] == "invalid_requested_horizon"
    assert result["cov_lag1_status"] == "ok"
    assert result["cov_lag_invalid_2_status"] == "invalid_requested_covariance_lag"

    def nonsymmetric_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": v_inf,
                "Sigma_eps": np.array([[1.0, 0.5], [0.0, 1.0]])}

    nonsymmetric = window_validation.validate_ou_window(data, nonsymmetric_callback)
    assert nonsymmetric["status"] == "ok"
    assert nonsymmetric["nll_status"] == "ok"
    assert np.isfinite(nonsymmetric["ou_one_step_nll"])


def test_overflow_inputs_and_tiny_covariance_asymmetry_are_rejected():
    data, phi = _stable_data()

    class OverflowingFloat:
        def __float__(self):
            raise OverflowError("overflow")

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2),
                "Sigma_eps": np.array([[1.0, 1e-13], [0.0, 1.0]])}

    assert window_validation.validate_ou_window([[OverflowingFloat()]], fit_callback)["status"] == "invalid_data"
    assert window_validation.validate_ou_window(data, fit_callback, train_fraction=OverflowingFloat())["status"] == "invalid_train_fraction"
    result = window_validation.validate_ou_window(data, fit_callback)
    assert result["status"] == "ok"
    assert np.isfinite(result["ou_one_step_nll"])


def test_invalid_covariance_keeps_metrics_and_reports_diagnostics_status():
    data, phi = _stable_data()

    class InvalidCovariance:
        def __init__(self, error):
            self.error = error

        def __array__(self, dtype=None):
            raise self.error("not an array")

    def fit_callback(train):
        return {"Phi": phi, "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": np.eye(2),
                "Sigma_eps": invalid_covariance}

    for error in (TypeError, OverflowError, RuntimeError):
        invalid_covariance = InvalidCovariance(error)
        result = window_validation.validate_ou_window(data, fit_callback, horizons=(1,), covariance_lags=(1,))

        assert result["status"] == "ok"
        assert result["covariance_status"] == "ok"
        assert result["one_step_status"] == "ok"
        assert np.isfinite(result["mse"])
        assert result["h1_status"] == "ok"
        assert result["cov_lag1_status"] == "ok"
        assert np.isfinite(result["ou_one_step_nll"])
        assert result["residual_diagnostics_status"] == "ok"
        assert len(result["residual_ljung_box"]) == 2
        assert "Q_stat" in result["residual_hosking"]


def test_ou_covariance_is_symmetrized_before_positive_definite_check():
    data, _ = _stable_data()
    v_inf = np.array([[1.0, 1e-14], [0.0, 1.0]])

    def fit_callback(train):
        return {"Phi": np.zeros((2, 2)), "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": v_inf}

    result = window_validation.validate_ou_window(data, fit_callback)

    assert result["status"] == "ok"
    assert result["covariance_status"] == "ok"
    assert np.array_equal(result["Sigma_eps"], 0.5 * (v_inf + v_inf.T))
    assert np.isfinite(result["ou_one_step_nll"])


def test_materially_asymmetric_derived_covariance_is_unavailable_before_symmetrizing():
    data, _ = _stable_data()
    v_inf = np.array([[1.0, 0.1], [0.0, 1.0]])

    def fit_callback(train):
        return {"Phi": np.zeros((2, 2)), "Gamma": np.eye(2), "Q": np.eye(2), "V_inf": v_inf}

    result = window_validation.validate_ou_window(data, fit_callback)

    assert np.array_equal(result["raw_Sigma_eps"], v_inf)
    assert result["status"] == "nonsymmetric_innovation_covariance"
    assert result["covariance_status"] == "nonsymmetric_innovation_covariance"
    assert np.isnan(result["ou_one_step_nll"])
