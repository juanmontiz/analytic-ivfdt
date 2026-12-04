"""
Which subjects a reduced-size null run uses, and where it is stored.

A null run with --n-subjects N fits, merges and compares only N subjects,
drawn at random with a fixed seed from the full cohort. The draw depends only
on (n_total, N), so every task gets the same subjects and every script of the
chain agrees on them without passing a list around. Everything for that run
lives in null_N/ directories (fits under 2_Ceff_fitting_Python_HCP_dk62/,
results under 3_null_distribution/output/).
"""
import numpy as np

SUBSET_SEED = 0


def subset_ids(n_total: int, n: int) -> np.ndarray:
    """The N subject_ids (0-based, sorted) used for an N-subject run."""
    if not 0 < n <= n_total:
        raise SystemExit(f"--n-subjects must be between 1 and {n_total}, got {n}")
    return np.sort(np.random.default_rng(SUBSET_SEED).choice(n_total, size=n, replace=False))


def subset_dir_name(n: int) -> str:
    return f"null_{n}"
