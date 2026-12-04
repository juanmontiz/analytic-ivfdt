import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


NOTEBOOK_PATH = Path(__file__).parents[1] / "IVFDT_Markets_Standard_OU_windows_overlapping.ipynb"
PROCESSING_PATH = Path(__file__).parents[1] / "1_ts_processing.py"
VALIDATION_PATH = Path(__file__).parents[1] / "4e_window_validation.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validation_tail_source():
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    module = ast.parse("".join(notebook["cells"][19]["source"]))
    loop = next(node for node in module.body if isinstance(node, ast.For))
    start = next(index for index, node in enumerate(loop.body)
                 if isinstance(node, ast.FunctionDef) and node.name == "fit_train_only")
    return ast.Module(body=loop.body[start:], type_ignores=[])


def test_validation_cell_uses_train_fitted_stateful_preprocessing():
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    source = "".join(notebook["cells"][19]["source"])

    assert "ts_proc.fit_validation_preprocessor(" in source
    assert "ts_proc.transform_validation_test(" in source
    assert "'preprocessing_status': 'causal_train_fitted_v1'" in source
    assert "unavailable_filter_state_not_exposed" not in source
    assert "unavailable_detrend_requires_test_rows" not in source


def test_validation_npz_persists_train_fitted_preprocessing_metadata():
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    source = "".join(notebook["cells"][63]["source"])

    for field in (
        "validation_preprocessing_protocol",
        "validation_preprocessing_demean",
        "validation_preprocessing_detrend",
        "validation_preprocessing_bandpass_low",
        "validation_preprocessing_bandpass_high",
        "validation_preprocessing_dt",
        "validation_preprocessing_filter_order",
        "validation_preprocessing_burn_in_samples",
    ):
        assert field in source


def test_extracted_validation_and_npz_use_single_causal_train_fitted_protocol(tmp_path):
    processing = _load_module("notebook_ts_processing", PROCESSING_PATH)
    validation = _load_module("notebook_window_validation", VALIDATION_PATH)
    raw = np.column_stack((np.arange(50, dtype=float), np.arange(50, dtype=float) ** 2))
    captured = {}

    class ProcessingProxy:
        @staticmethod
        def fit_validation_preprocessor(train, **kwargs):
            captured["fit_validation_preprocessor_calls"] = (
                captured.get("fit_validation_preprocessor_calls", 0) + 1
            )
            captured["preprocess_train_raw"] = train.copy()
            train_proc, state = processing.fit_validation_preprocessor(train, **kwargs)
            captured["preprocess_train"] = train_proc.copy()
            captured["state"] = state
            return train_proc, state

        @staticmethod
        def transform_validation_test(test, state):
            captured["transform_validation_test_calls"] = (
                captured.get("transform_validation_test_calls", 0) + 1
            )
            captured["preprocess_test_raw"] = test.copy()
            captured["transform_state"] = state
            test_proc = processing.transform_validation_test(test, state)
            captured["preprocess_test"] = test_proc.copy()
            return test_proc

    class OuMock:
        @staticmethod
        def estimate_ou_parameters(train, **_kwargs):
            captured["fit_train"] = train.copy()
            return np.eye(2), np.eye(2), np.eye(2), np.eye(2) * 0.5

    namespace = {
        "np": np,
        "ts_proc": ProcessingProxy(),
        "ou_mod": OuMock(),
        "validation_mod": validation,
        "window_data": {"synthetic": SimpleNamespace(values=raw)},
        "label": "synthetic",
        "WINDOW_PREPROCESS": "global",
        "GLOBAL_DEMEAN": True,
        "GLOBAL_DETREND": False,
        "GLOBAL_BANDPASS": (None, 1 / 5),
        "GLOBAL_FILTER_ORDER": 4,
        "LOCAL_DEMEAN": True,
        "LOCAL_DETREND": False,
        "LOCAL_BANDPASS": None,
        "LOCAL_FILTER_ORDER": 2,
        "VAR_ORDER_WINDOWS": None,
        "OU_METHOD_WINDOWS": "mle",
        "GRADIENT_DESCENT_WINDOWS": False,
        "GD_PARAMS_WINDOWS": {},
        "window_validation_records": {},
    }
    exec(compile(_validation_tail_source(), str(NOTEBOOK_PATH), "exec"), namespace)

    record = namespace["window_validation_records"]["synthetic"]
    split = int(len(raw) * 0.8)
    train_mean = captured["preprocess_train"].mean(axis=0)
    assert captured["fit_validation_preprocessor_calls"] == 1
    assert captured["transform_validation_test_calls"] == 1
    assert np.array_equal(captured["preprocess_train_raw"], raw[:split])
    assert np.array_equal(captured["preprocess_test_raw"], raw[split:])
    assert np.allclose(captured["fit_train"], captured["preprocess_train"])
    assert captured["transform_state"] is captured["state"]
    assert np.allclose(record["one_step_target"][0], captured["preprocess_test"][0] - train_mean)
    assert record["preprocessing_status"] == "causal_train_fitted_v1"

    save_source = "".join(json.loads(NOTEBOOK_PATH.read_text())["cells"][63]["source"])
    namespace.update({
        "os": __import__("os"),
        "SAVE_RESULTS_npz": True,
        "OUT_DIR": str(tmp_path),
        "TICKER_SET": "synthetic",
        "EXCLUDE_TICKERS": [],
        "VARIANCE_NORMALIZATION": True,
        "GD_MULTISTART_WINDOWS": False,
        "N_STARTS": 1,
        "gof_primary_result": {
            "window_ends": np.array([1.0]),
            "r_FC": np.array([1.0]),
            "r_COVtau": np.zeros((1, 3)),
            "nrmse_FC": np.array([0.0]),
            "nrmse_COVtau": np.zeros((1, 3)),
            "tau_lags": (1, 2, 3),
            "fit_lags": (1, 2),
            "independent_lags": (3,),
        },
        "WINDOW_MONTHS": 6,
        "STEP_MONTHS": 1,
        "WINDOW_TIME": "center",
        "window_labels": ["synthetic"],
        "node_names": ["left", "right"],
        "n_windows": 1,
        "window_centers": [1.0],
        "window_starts": [0.0],
        "window_ends": [2.0],
        "w_times": np.array([1.0]),
        "stat_scores_arr": np.zeros(1), "stat_pvals_arr": np.zeros(1), "stat_overall_arr": np.zeros(1),
        "r2_arr": np.zeros(1), "Q_rel_err_arr": np.zeros(1), "V_rel_err_arr": np.zeros(1), "lyap_res_arr": np.zeros(1),
        "I_var_arr": np.zeros((1, 2, 2)), "I_sym_arr": np.zeros((1, 2, 2)), "I_anti_arr": np.zeros((1, 2, 2)),
        "Gamma_arr": np.zeros((1, 2, 2)), "Q_cov_arr": np.zeros((1, 2, 2)),
        "net_outflow_arr": np.zeros((1, 2)), "I_self_arr": np.zeros((1, 2)), "perturbability_arr": np.zeros((1, 2)),
        "global_metrics": {}, "J_ss_arr": np.zeros((1, 2, 2)), "J_ss_norm_arr": np.zeros((1, 2, 2)),
        "I_inf_arr": np.zeros((1, 2, 2)),
    })
    exec(compile(save_source, str(NOTEBOOK_PATH), "exec"), namespace)

    with np.load(tmp_path / "sliding_window_6mo_step1mo.npz", allow_pickle=False) as saved:
        assert saved["validation_preprocessing_status"].tolist() == ["causal_train_fitted_v1"]
        assert saved["validation_preprocessing_protocol"].tolist() == ["causal_train_fitted_v1"]
        assert saved["validation_preprocessing_demean"].tolist() == [1.0]
        assert saved["validation_preprocessing_detrend"].tolist() == [0.0]
        assert np.isnan(saved["validation_preprocessing_bandpass_low"][0])
        assert saved["validation_preprocessing_bandpass_high"].tolist() == [1 / 5]
        assert saved["validation_preprocessing_dt"].tolist() == [1.0]
        assert saved["validation_preprocessing_filter_order"].tolist() == [4.0]
        assert saved["validation_preprocessing_burn_in_samples"].tolist() == [15.0]
        assert np.allclose(saved["validation_preprocessing_train_mean"][0], captured["state"]["train_mean"])
