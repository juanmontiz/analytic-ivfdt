import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).parents[1] / "4b_gof_metrics.py"
SPEC = importlib.util.spec_from_file_location("gof_metrics", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gof_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gof_metrics)


def test_symmetric_matrix_full_and_upper_triangle_agree():
    A = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
    B = np.array([[1.0, 0.4, 0.1], [0.4, 1.0, 0.6], [0.1, 0.6, 1.0]])
    full_mask = gof_metrics.full_offdiag_mask(3)
    upper_mask = gof_metrics.upper_triangle_mask(3)
    r_full = gof_metrics.pearson_r_masked(A, B, full_mask)
    r_upper = gof_metrics.pearson_r_masked(A, B, upper_mask)
    assert np.isclose(r_full, r_upper)
    assert np.isclose(r_full, 0.4335549847620601)


def test_asymmetric_matrix_full_and_upper_triangle_differ():
    A = np.array([[0.0, 1.0, 0.2], [-1.0, 0.0, 0.4], [0.1, -0.3, 0.0]])
    B = np.array([[0.0, -1.0, 0.2], [1.0, 0.0, -0.4], [-0.1, 0.3, 0.0]])
    full_mask = gof_metrics.full_offdiag_mask(3)
    upper_mask = gof_metrics.upper_triangle_mask(3)
    r_full = gof_metrics.pearson_r_masked(A, B, full_mask)
    r_upper = gof_metrics.pearson_r_masked(A, B, upper_mask)
    assert not np.isclose(r_full, r_upper)
    assert np.isclose(r_full, -0.9708619855712821)
    assert np.isclose(r_upper, -0.9607689228305227)


def test_mse_rmse_masked_use_only_masked_entries():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    B = np.array([[0.0, 2.0], [2.0, 0.0]])
    mask = gof_metrics.full_offdiag_mask(2)
    assert np.isclose(gof_metrics.mse_masked(A, B, mask), 1.0)
    assert np.isclose(gof_metrics.rmse_masked(A, B, mask), 1.0)


def test_pearson_r_nan_for_constant_input():
    A = np.ones((3, 3))
    B = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    mask = gof_metrics.full_offdiag_mask(3)
    assert np.isnan(gof_metrics.pearson_r_masked(A, B, mask))
