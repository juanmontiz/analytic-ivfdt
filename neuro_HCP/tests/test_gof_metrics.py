"""Masking/metric checks for the GoF helpers.

These import `fdt.gof_metrics` -- the module the production pipeline actually
uses (02_gof_fixed_lag/, 03_gof_independent_lag/, 03a_gof_tier1_audit/gof_tier1_neuro.py).

They used to load the audit directory's own `gof_metrics.py` by file path. That
file was frozen on 2026-09-03 when its contents were promoted into `fdt`, and it
was archived on 2026-09-10 to `z_Old_versions/`. The two were still
function-for-function identical, so the tests passed -- but they were pinning the
dead copy: breaking the live module would not have failed anything here.
"""
import numpy as np

from fdt import gof_metrics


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
