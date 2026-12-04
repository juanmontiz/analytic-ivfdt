import importlib.util
from pathlib import Path

import numpy as np
from scipy import signal as scipy_signal


MODULE_PATH = Path(__file__).parents[1] / "1_ts_processing.py"
SPEC = importlib.util.spec_from_file_location("ts_processing", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
ts_processing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ts_processing)


def test_train_prefix_is_invariant_to_test_suffix():
    rng = np.random.default_rng(4)
    train = rng.normal(size=(40, 2))
    test_prefix = rng.normal(size=(10, 2))
    test_a = np.vstack((test_prefix, rng.normal(size=(8, 2))))
    test_b = np.vstack((test_prefix, rng.normal(size=(8, 2))))

    train_a, state_a = ts_processing.fit_validation_preprocessor(
        train, demean=True, detrend=True, bandpass=(None, 0.2)
    )
    train_b, state_b = ts_processing.fit_validation_preprocessor(
        train, demean=True, detrend=True, bandpass=(None, 0.2)
    )
    transformed_a = ts_processing.transform_validation_test(test_a, state_a)
    transformed_b = ts_processing.transform_validation_test(test_b, state_b)

    assert np.allclose(train_a, train_b)
    assert np.allclose(state_a["train_mean"], state_b["train_mean"])
    assert np.allclose(transformed_a[:len(test_prefix)], transformed_b[:len(test_prefix)])


def test_filter_transform_matches_chunked_causal_continuation():
    rng = np.random.default_rng(8)
    train = rng.normal(size=(45, 2))
    test = rng.normal(size=(17, 2))
    _, state = ts_processing.fit_validation_preprocessor(
        train, demean=True, bandpass=(None, 0.2)
    )

    transformed = ts_processing.transform_validation_test(test, state)
    test_input = test - state["train_mean"]
    first, zf = scipy_signal.sosfilt(state["sos"], test_input[:6], axis=0, zi=state["zf"])
    second, _ = scipy_signal.sosfilt(state["sos"], test_input[6:], axis=0, zi=zf)

    assert np.allclose(transformed, np.vstack((first, second)))


def test_trend_coefficients_depend_only_on_training_data():
    train_index = np.arange(30, dtype=float)
    train = np.column_stack((2.0 + 0.7 * train_index, -3.0 + 0.2 * train_index))
    test_a = np.zeros((8, 2))
    test_b = np.full((8, 2), 1e6)

    _, state_a = ts_processing.fit_validation_preprocessor(train, detrend=True)
    _, state_b = ts_processing.fit_validation_preprocessor(train, detrend=True)
    ts_processing.transform_validation_test(test_a, state_a)
    ts_processing.transform_validation_test(test_b, state_b)

    assert np.allclose(state_a["intercept"], [2.0, -3.0])
    assert np.allclose(state_a["slope"], [0.7, 0.2])
    assert np.allclose(state_a["intercept"], state_b["intercept"])
    assert np.allclose(state_a["slope"], state_b["slope"])


def test_test_filter_starts_at_training_final_state():
    rng = np.random.default_rng(10)
    train = rng.normal(size=(35, 1))
    test = rng.normal(size=(7, 1))
    _, state = ts_processing.fit_validation_preprocessor(
        train, demean=True, bandpass=(None, 0.2)
    )

    transformed = ts_processing.transform_validation_test(test, state)
    expected, _ = scipy_signal.sosfilt(
        state["sos"], test - state["train_mean"], axis=0, zi=state["zf"]
    )
    cold_start = scipy_signal.sosfilt(state["sos"], test - state["train_mean"], axis=0)

    assert np.allclose(transformed, expected)
    assert not np.allclose(transformed, cold_start)


def test_no_filter_and_lowpass_bandpass_are_supported():
    train = np.arange(20, dtype=float).reshape(-1, 1)
    test = np.arange(20, 25, dtype=float).reshape(-1, 1)

    train_none, state_none = ts_processing.fit_validation_preprocessor(train, demean=False)
    test_none = ts_processing.transform_validation_test(test, state_none)
    train_lowpass, state_lowpass = ts_processing.fit_validation_preprocessor(
        train, demean=False, bandpass=(None, 1 / 5)
    )

    assert np.array_equal(train_none, train)
    assert np.array_equal(test_none, test)
    assert state_none["sos"] is None
    assert state_none["zf"] is None
    assert state_lowpass["sos"] is not None
    assert state_lowpass["zf"] is not None
    assert train_lowpass.shape == train.shape
    assert state_lowpass["protocol"] == "causal_train_fitted_v1"


def test_fit_rejects_nonfinite_training_data():
    train = np.array([[1.0], [np.nan]])

    with np.testing.assert_raises_regex(ValueError, "train must contain only finite values"):
        ts_processing.fit_validation_preprocessor(train)


def test_transform_rejects_nonfinite_test_data():
    _, state = ts_processing.fit_validation_preprocessor(np.array([[1.0], [2.0]]))

    with np.testing.assert_raises_regex(ValueError, "test must contain only finite values"):
        ts_processing.transform_validation_test(np.array([[np.inf]]), state)


def test_transform_returns_empty_result_before_stateful_filtering():
    _, state = ts_processing.fit_validation_preprocessor(
        np.arange(12, dtype=float).reshape(-1, 1), bandpass=(None, 1 / 5)
    )

    transformed = ts_processing.transform_validation_test(np.empty((0, 1)), state)

    assert transformed.shape == (0, 1)
    assert transformed.dtype == float
