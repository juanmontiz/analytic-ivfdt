#!/usr/bin/env python3
"""Harmonized Tier-1 GoF mask/metric helpers (2026-08-26-harmonized-gof-tier1).
Internal audit only. Duplicated verbatim per project directory —
deliberately not a shared cross-project module."""
import numpy as np


def full_offdiag_mask(n):
    """Boolean (n, n) mask selecting all N(N-1) off-diagonal entries."""
    return ~np.eye(n, dtype=bool)


def upper_triangle_mask(n):
    """Index tuple selecting the upper-triangle-only (k=1) entries."""
    return np.triu_indices(n, k=1)


def pearson_r(a_flat, b_flat):
    if np.std(a_flat) < 1e-12 or np.std(b_flat) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a_flat, b_flat)[0, 1])


def pearson_r_masked(A, B, mask):
    return pearson_r(A[mask], B[mask])


def mse_masked(A, B, mask):
    diff = A[mask] - B[mask]
    return float(np.mean(diff ** 2))


def rmse_masked(A, B, mask):
    return float(np.sqrt(mse_masked(A, B, mask)))


def rms_masked(A, mask):
    return float(np.sqrt(np.mean(A[mask] ** 2)))


def nrmse_masked(A, B, mask):
    """RMSE of (A-B) normalised by A's own RMS, over masked entries."""
    denom = rms_masked(A, mask)
    return float(rmse_masked(A, B, mask) / denom) if denom > 1e-12 else float("nan")
