"""Harmonized Tier-1 GoF mask/metric helpers (2026-08-26-harmonized-gof-tier1,
promoted to production 2026-09-03).

Full off-diagonal mask (excludes the diagonal, includes both triangles) for
comparing an empirical vs. model covariance matrix (equal-time FC or lagged
COVtau). Per the 2026-08-26 design
(``docs/superpowers/specs/2026-08-26-harmonized-gof-tier1-design.md``,
checked against Ponce-Alvarez & Deco, *Sci Rep* 2024, the paper this
project's linear-Hopf approach is built on): FC is symmetric, so the mask
choice is numerically moot there; COVtau is generally *not* symmetric
(Cov(x_i(t), x_j(t+tau)) != Cov(x_j(t), x_i(t+tau))), so an upper-triangle-only
mask silently discards half the matrix's information for the lagged case —
full off-diagonal is the literature-consistent convention (matches the
paper's Frobenius-norm/R^2 treatment, which is inherently full-matrix) and is
what this project's Markets sibling (``FDT_Markets_OU_Sliding-Windows/
4b_gof_metrics.py``) already uses in its own production GoF path
(``4a_gof_primary_tier1.py``). This module brings Neuro's primary GoF
pipeline (``02_gof_fixed_lag/``, ``03_gof_independent_lag/``) to the same
convention, so both applications report GoF the same way. It replaced the audit
directory's own verbatim copy, which was frozen on 2026-09-03 and archived on
2026-09-10 to
``z_Old_versions/2026-09-10_pre_stage_local_outputs/`` — single source of truth
going forward, unlike the original 2026-08-26 "duplicated per project" design,
now unnecessary within one project.
"""
import numpy as np


def full_offdiag_mask(n):
    """Boolean (n, n) mask selecting all N(N-1) off-diagonal entries."""
    return ~np.eye(n, dtype=bool)


def upper_triangle_mask(n):
    """Index tuple selecting the upper-triangle-only (k=1) entries.

    Retained only for legacy/continuity re-tabulation (e.g. comparing
    against a previously-published upper-triangle number) — not used for
    any current-production computation, which uses ``full_offdiag_mask``.
    """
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


def pearson_r_batch_masked(emp_3d, sim_3d, mask):
    """Per-subject/window Pearson r, full off-diagonal mask, vectorised.

    emp_3d, sim_3d : (N, n, n) arrays. mask : boolean (n, n) mask.
    Returns (N,) array of per-slice Pearson r.
    """
    e = emp_3d[:, mask]
    s = sim_3d[:, mask]
    em = e - e.mean(axis=1, keepdims=True)
    sm = s - s.mean(axis=1, keepdims=True)
    denom = np.sqrt((em ** 2).sum(axis=1) * (sm ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (em * sm).sum(axis=1) / denom
    return np.where(denom > 1e-24, r, np.nan)


def mse_batch_masked(emp_3d, sim_3d, mask):
    """Per-subject/window MSE, full off-diagonal mask. Returns (N,) array."""
    diff = emp_3d[:, mask] - sim_3d[:, mask]
    return np.mean(diff ** 2, axis=1)


def rmse_batch_masked(emp_3d, sim_3d, mask):
    """Per-subject/window RMSE, full off-diagonal mask. Returns (N,) array."""
    return np.sqrt(mse_batch_masked(emp_3d, sim_3d, mask))
