#!/usr/bin/env python3
"""Chronological held-out validation for fitted multivariate OU windows."""

import math
import importlib.util
from pathlib import Path

import numpy as np


DEFAULT_HORIZONS = (1, 3, 6, 12)
DEFAULT_COVARIANCE_LAGS = (3, 6, 12)


def _metric_set(target, prediction, baseline=None, prefix=""):
    error = target - prediction
    mse = float(np.mean(error ** 2))
    result: dict[str, object] = {
        prefix + "mse": mse,
        prefix + "rmse": float(np.sqrt(mse)),
        prefix + "mae": float(np.mean(np.abs(error))),
    }
    total = np.sum((target - target.mean()) ** 2)
    result[prefix + "r2_global"] = float(1.0 - np.sum(error ** 2) / total) if total else np.nan
    node_total = np.sum((target - target.mean(axis=0)) ** 2, axis=0)
    result[prefix + "r2_per_node"] = np.where(
        node_total > 0, 1.0 - np.sum(error ** 2, axis=0) / node_total, np.nan
    )
    if baseline is not None:
        baseline_mse = float(np.mean((target - baseline) ** 2))
        result[prefix + "relative_mse_skill"] = float(1.0 - mse / baseline_mse) if baseline_mse else np.nan
    return result


def _positive_integer_sequence(values):
    try:
        raw_values = tuple(values)
    except TypeError:
        raw_values = (values,)
    valid_values = []
    invalid_values = []
    for index, value in enumerate(raw_values, start=1):
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0:
            valid_values.append(value)
        else:
            invalid_values.append((index, value))
    return raw_values, tuple(valid_values), tuple(invalid_values)


def _residual_diagnostics(residuals, lags):
    diagnostics_path = Path(__file__).resolve().with_name("4_fitting_diagnostics.py")
    try:
        spec = importlib.util.spec_from_file_location("market_fitting_diagnostics", diagnostics_path)
        if spec is None or spec.loader is None:
            raise ImportError("could not load fitting diagnostics spec")
        diagnostics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(diagnostics)
        return (
            diagnostics.ljung_box_test(residuals, n_lags=lags),
            diagnostics.hosking_portmanteau_test(residuals, n_lags=lags),
            "ok",
            "",
        )
    except Exception as error:
        return [], {"Q_stat": np.nan, "p_value": np.nan, "df": np.nan}, "unavailable", type(error).__name__


def _invalid_result(status, data=None):
    d = data.shape[1] if isinstance(data, np.ndarray) and data.ndim == 2 else 0
    return {
        "status": status,
        "protocol": "chronological_train_test_train_centered",
        "split_index": np.nan,
        "n_train": np.nan,
        "n_test": np.nan,
        "train_mean": np.full(d, np.nan),
        "ou_one_step_nll": np.nan,
        "covariance_status": "unavailable",
        "residual_diagnostics_status": "unavailable",
    }


def _mark_unavailable(result):
    result["covariance_status"] = "unavailable"
    result["residual_diagnostics_status"] = "unavailable"
    return result


def validate_ou_window(data, fit_callback, train_fraction=0.8,
                       horizons=DEFAULT_HORIZONS, covariance_lags=DEFAULT_COVARIANCE_LAGS,
                       preprocess_callback=None):
    """Fit on chronological training rows and score forecasts on held-out rows.

    ``fit_callback`` receives uncentered training rows only and returns ``Phi``,
    ``Gamma``, ``Q``, and ``V_inf``; it may also provide ``Sigma_eps``.
    ``preprocess_callback``, when provided, receives the sole raw chronological
    train/test split and must return its transformed train/test segments.
    """
    try:
        values = np.asarray(data, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return _invalid_result("invalid_data")
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 1 or not np.all(np.isfinite(values)):
        return _invalid_result("invalid_data", values)
    if isinstance(train_fraction, (bool, str, bytes)) or np.ndim(train_fraction) != 0:
        return _invalid_result("invalid_train_fraction", values)
    try:
        train_fraction = float(train_fraction)
    except (TypeError, ValueError, OverflowError):
        return _invalid_result("invalid_train_fraction", values)
    if not np.isfinite(train_fraction) or not 0 < train_fraction < 1:
        return _invalid_result("invalid_train_fraction", values)
    split = int(values.shape[0] * train_fraction)
    if split < 2 or values.shape[0] - split < 1:
        return _invalid_result("invalid_split", values)

    requested_horizons, valid_horizons, invalid_horizons = _positive_integer_sequence(horizons)
    requested_covariance_lags, valid_covariance_lags, invalid_covariance_lags = _positive_integer_sequence(covariance_lags)
    horizons_valid = bool(valid_horizons) and not invalid_horizons
    covariance_lags_valid = bool(valid_covariance_lags) and not invalid_covariance_lags
    if horizons_valid and covariance_lags_valid:
        config_status = "ok"
    elif not horizons_valid and not covariance_lags_valid:
        config_status = "invalid_horizons_and_covariance_lags"
    elif not horizons_valid:
        config_status = "invalid_horizons"
    else:
        config_status = "invalid_covariance_lags"

    train, test = values[:split], values[split:]
    result = {
        "status": "ok",
        "protocol": "chronological_train_test_train_centered",
        "split_index": split,
        "n_train": split,
        "n_test": len(test),
        "validation_config_status": config_status,
        "requested_horizons": requested_horizons,
        "requested_covariance_lags": requested_covariance_lags,
    }
    if preprocess_callback is not None:
        try:
            train, test = preprocess_callback(train.copy(), test.copy())
            train = np.asarray(train, dtype=float)
            test = np.asarray(test, dtype=float)
        except Exception:
            result["status"] = "preprocess_callback_failed"
            result["train_mean"] = np.full(values.shape[1], np.nan)
            result["ou_one_step_nll"] = np.nan
            return _mark_unavailable(result)
        if (train.shape != (split, values.shape[1]) or test.shape != (len(values) - split, values.shape[1])
                or not np.all(np.isfinite(train)) or not np.all(np.isfinite(test))):
            result["status"] = "invalid_preprocess_callback_output"
            result["train_mean"] = np.full(values.shape[1], np.nan)
            result["ou_one_step_nll"] = np.nan
            return _mark_unavailable(result)
    train_mean = train.mean(axis=0)
    result["train_mean"] = train_mean
    try:
        fit = fit_callback(train)
        phi = np.asarray(fit["Phi"], dtype=float)
        gamma = np.asarray(fit["Gamma"], dtype=float)
        q = np.asarray(fit["Q"], dtype=float)
        v_inf = np.asarray(fit["V_inf"], dtype=float)
    except Exception:
        result["status"] = "fit_callback_failed"
        result["ou_one_step_nll"] = np.nan
        return _mark_unavailable(result)
    d = values.shape[1]
    if any(matrix.shape != (d, d) or not np.all(np.isfinite(matrix))
           for matrix in (phi, gamma, q, v_inf)):
        result["status"] = "invalid_fit_matrices"
        result["ou_one_step_nll"] = np.nan
        return _mark_unavailable(result)
    result.update({
        "Phi": phi, "Gamma": gamma, "Q": q, "V_inf": v_inf,
        "train_Phi": phi, "train_Gamma": gamma, "train_Q": q, "train_V_inf": v_inf,
    })
    # OU NLL needs reduced d-dimensional one-step covariance, not VAR companion residuals.
    try:
        raw_sigma = np.asarray(v_inf - phi @ v_inf @ phi.T, dtype=float)
    except Exception:
        raw_sigma = np.full((d, d), np.nan)
        sigma_eps = np.full((d, d), np.nan)
        covariance_status = "invalid_innovation_covariance"
    else:
        if raw_sigma.shape != (d, d) or not np.all(np.isfinite(raw_sigma)):
            covariance_status = "invalid_innovation_covariance"
        elif not np.allclose(raw_sigma, raw_sigma.T, rtol=1e-10, atol=1e-12):
            covariance_status = "nonsymmetric_innovation_covariance"
        else:
            covariance_status = "ok"
        # Cholesky requires an exactly symmetric covariance after raw validation.
        sigma_eps = 0.5 * (raw_sigma + raw_sigma.T)
    result["raw_Sigma_eps"] = raw_sigma
    result["Sigma_eps"] = sigma_eps
    result["train_Sigma_eps"] = sigma_eps
    if "Sigma_eps" in fit:
        try:
            result["fit_Sigma_eps"] = np.asarray(fit["Sigma_eps"], dtype=float)
            result["fit_Sigma_eps_status"] = "available"
        except Exception:
            result["fit_Sigma_eps"] = np.full((d, d), np.nan)
            result["fit_Sigma_eps_status"] = "unavailable"
    result["covariance_status"] = covariance_status

    centered_test = test - train_mean
    previous = np.vstack((train[-1] - train_mean, centered_test[:-1]))
    prediction = (phi @ previous.T).T
    result["one_step_target"] = centered_test
    result["one_step_prediction"] = prediction
    result["one_step_residuals"] = centered_test - prediction
    result["one_step_status"] = "ok"
    result.update(_metric_set(centered_test, prediction, previous))
    result.update(_metric_set(centered_test, previous, prefix="persistence_"))
    zero_prediction = np.broadcast_to(-train_mean, centered_test.shape)
    result.update(_metric_set(centered_test, zero_prediction, prefix="zero_baseline_"))
    result.update(_metric_set(centered_test, np.zeros_like(centered_test), prefix="train_mean_baseline_"))
    result["ou_skill_vs_persistence"] = (float(1.0 - result["mse"] / result["persistence_mse"])
                                           if result["persistence_mse"] else np.nan)
    result["ou_skill_vs_train_mean"] = (float(1.0 - result["mse"] / result["train_mean_baseline_mse"])
                                          if result["train_mean_baseline_mse"] else np.nan)
    result["ou_skill_vs_zero"] = (float(1.0 - result["mse"] / result["zero_baseline_mse"])
                                   if result["zero_baseline_mse"] else np.nan)

    if covariance_status != "ok":
        result["status"] = covariance_status
        result["nll_status"] = covariance_status
        result["ou_one_step_nll"] = np.nan
    else:
        try:
            cholesky = np.linalg.cholesky(sigma_eps)
        except np.linalg.LinAlgError:
            result["status"] = "non_positive_definite_innovation_covariance"
            result["covariance_status"] = "non_positive_definite_innovation_covariance"
            result["nll_status"] = "non_positive_definite_innovation_covariance"
            result["ou_one_step_nll"] = np.nan
        else:
            logdet = 2.0 * np.log(np.diag(cholesky)).sum()
            residual = result["one_step_residuals"]
            whitened = np.linalg.solve(cholesky, residual.T)
            quadratic = np.sum(whitened ** 2, axis=0)
            result["nll_status"] = "ok"
            result["ou_one_step_nll_per_transition"] = 0.5 * (d * math.log(2 * math.pi) + logdet + quadratic)
            result["ou_one_step_nll"] = float(np.mean(result["ou_one_step_nll_per_transition"]))

    eigvals = np.linalg.eigvals(gamma)
    result["gamma_eigenvalues"] = eigvals
    result["stability_margin"] = float(np.min(eigvals.real))
    result["stability_status"] = "stable" if result["stability_margin"] > 0 else "unstable"

    horizon_requests = valid_horizons or DEFAULT_HORIZONS
    for horizon in horizon_requests:
        key = "h{}".format(horizon)
        if not horizons_valid and not valid_horizons:
            result[key + "_status"] = "invalid_validation_config"
            result[key + "_rmse"] = np.nan
            result[key + "_relative_mse_skill"] = np.nan
            continue
        if not isinstance(horizon, (int, np.integer)) or horizon < 1 or horizon > len(test):
            result[key + "_status"] = "insufficient_test_observations"
            result[key + "_rmse"] = np.nan
            result[key + "_relative_mse_skill"] = np.nan
            continue
        origins = np.vstack((train[-1] - train_mean, centered_test[:-horizon]))
        target = centered_test[horizon - 1:]
        forecast = (np.linalg.matrix_power(phi, int(horizon)) @ origins.T).T
        metrics = _metric_set(target, forecast, origins)
        result[key + "_status"] = "ok"
        result[key + "_rmse"] = metrics["rmse"]
        result[key + "_relative_mse_skill"] = metrics["relative_mse_skill"]
    for index, value in invalid_horizons:
        key = "h_invalid_{}".format(index)
        result[key + "_status"] = "invalid_requested_horizon"
        result[key + "_requested_value"] = value
        result[key + "_rmse"] = np.nan
        result[key + "_relative_mse_skill"] = np.nan

    covariance_lag_requests = valid_covariance_lags or DEFAULT_COVARIANCE_LAGS
    for lag in covariance_lag_requests:
        key = "cov_lag{}".format(lag)
        if not covariance_lags_valid and not valid_covariance_lags:
            result[key + "_status"] = "invalid_validation_config"
            result[key + "_correlation"] = np.nan
            result[key + "_relative_frobenius_error"] = np.nan
            continue
        if not isinstance(lag, (int, np.integer)) or lag < 1 or lag >= len(test):
            result[key + "_status"] = "insufficient_test_observations"
            result[key + "_correlation"] = np.nan
            result[key + "_relative_frobenius_error"] = np.nan
            continue
        empirical = centered_test[lag:].T @ centered_test[:-lag] / (len(test) - lag)
        model = np.linalg.matrix_power(phi, int(lag)) @ v_inf
        mask = ~np.eye(d, dtype=bool)
        empirical_values, model_values = empirical[mask], model[mask]
        denominator = np.linalg.norm(empirical_values)
        result[key + "_status"] = "ok" if np.std(empirical_values) and np.std(model_values) else "degenerate_offdiagonal_covariance"
        result[key + "_correlation"] = (float(np.corrcoef(empirical_values, model_values)[0, 1])
                                        if result[key + "_status"] == "ok" else np.nan)
        result[key + "_relative_frobenius_error"] = (float(np.linalg.norm(empirical_values - model_values) / denominator)
                                                       if denominator else np.nan)
    for index, value in invalid_covariance_lags:
        key = "cov_lag_invalid_{}".format(index)
        result[key + "_status"] = "invalid_requested_covariance_lag"
        result[key + "_requested_value"] = value
        result[key + "_correlation"] = np.nan
        result[key + "_relative_frobenius_error"] = np.nan

    residuals = result["one_step_residuals"]
    if len(residuals) < 2:
        result["residual_ljung_box"] = []
        result["residual_hosking"] = {"Q_stat": np.nan, "p_value": np.nan, "df": np.nan}
        result["residual_diagnostics_status"] = "insufficient_residual_observations"
        result["residual_diagnostics_reason"] = ""
    else:
        lags = min(12, len(residuals) - 1)
        ljung_box, hosking, diagnostics_status, diagnostics_reason = _residual_diagnostics(residuals, lags)
        result["residual_ljung_box"] = ljung_box
        result["residual_hosking"] = hosking
        result["residual_diagnostics_status"] = diagnostics_status
        result["residual_diagnostics_reason"] = diagnostics_reason
    return result
