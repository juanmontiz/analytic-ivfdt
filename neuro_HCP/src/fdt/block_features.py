"""Pure feature-construction helpers for canonical YEO7 block-metric classification.

Consumed by FDT_subjects_04_task_classification_yeo7_blocks.ipynb.
Canonical metrics come from compute_rsn_block_metrics_from_indices; this module
only reshapes them into fixed-length feature vectors and matching names.
"""
import numpy as np

CANONICAL_MODES = ("cmag_dir", "cmag_sym", "cskew", "cmagdir_skew", "cmagsym_skew")


def strict_upper(M):
    """Strict upper-triangle (k=1) of a K×K matrix, row-major."""
    M = np.asarray(M, dtype=float)
    iu = np.triu_indices_from(M, k=1)
    return M[iu]


def symmetrized_upper(M):
    """Strict upper-triangle of the symmetrized ½(M+Mᵀ)."""
    M = np.asarray(M, dtype=float)
    S = 0.5 * (M + M.T)
    iu = np.triu_indices_from(S, k=1)
    return S[iu]


def offdiag_both_directions(M):
    """All off-diagonal entries (a≠b), row-major → length K(K−1)."""
    M = np.asarray(M, dtype=float)
    K = M.shape[0]
    mask = ~np.eye(K, dtype=bool)
    return M[mask]


from .ivfdt_metrics import (
    compute_rsn_block_metrics_from_indices,
)


def build_canonical_feature_vector(M62, rsn_indices, rsn_names, mode):
    """Build a canonical block-metric feature vector from a 62×62 matrix.

    mode ∈ CANONICAL_MODES:
        cmag_dir      : I_within (K) + I_mag off-diagonal, both orderings (K(K-1))
        cmag_sym      : I_within (K) + symmetrized I_mag upper-tri (K(K-1)/2)
        cskew         : I_skew strict upper-tri (K(K-1)/2)   [== baseline `anti`]
        cmagdir_skew  : cmag_dir + cskew
        cmagsym_skew  : cmag_sym + cskew

    I_mag is the unsigned between-block magnitude I^mag_{A,B} (rows A, cols B):
    unsigned but ordered, so I_mag[a, b] != I_mag[b, a] in general. That is why
    cmag_dir has K(K-1) entries and not K(K-1)/2. It carries no direction of
    flow; only J_tilde does (see verify_sign_convention.py).
    """
    res = compute_rsn_block_metrics_from_indices(M62, rsn_indices, rsn_names)
    I_within = np.asarray(res["I_within"], dtype=float)   # (K,)
    I_mag = np.asarray(res["I_mag"], dtype=float)      # (K, K)
    I_skew = np.asarray(res["I_skew"], dtype=float)        # (K, K)

    cmag_dir = np.concatenate([I_within, offdiag_both_directions(I_mag)])
    cmag_sym = np.concatenate([I_within, symmetrized_upper(I_mag)])
    cskew = strict_upper(I_skew)

    if mode == "cmag_dir":
        return cmag_dir
    if mode == "cmag_sym":
        return cmag_sym
    if mode == "cskew":
        return cskew
    if mode == "cmagdir_skew":
        return np.concatenate([cmag_dir, cskew])
    if mode == "cmagsym_skew":
        return np.concatenate([cmag_sym, cskew])
    raise ValueError(f"Unknown canonical mode: {mode}")


def canonical_feature_names(network_names, mode):
    """Human-readable labels aligned with build_canonical_feature_vector(mode)."""
    names = list(network_names)
    K = len(names)
    within = [f"Iwithin[{names[k]}]" for k in range(K)]
    mag_dir = [f"Imag[{names[a]},{names[b]}]"
                 for a in range(K) for b in range(K) if a != b]
    mag_sym = [f"Imag_sym[{names[a]},{names[b]}]"
                 for a in range(K) for b in range(K) if a < b]
    skew = [f"Iskew[{names[a]},{names[b]}]"
            for a in range(K) for b in range(K) if a < b]

    cmag_dir = within + mag_dir
    cmag_sym = within + mag_sym
    if mode == "cmag_dir":
        return cmag_dir
    if mode == "cmag_sym":
        return cmag_sym
    if mode == "cskew":
        return skew
    if mode == "cmagdir_skew":
        return cmag_dir + skew
    if mode == "cmagsym_skew":
        return cmag_sym + skew
    raise ValueError(f"Unknown canonical mode: {mode}")
