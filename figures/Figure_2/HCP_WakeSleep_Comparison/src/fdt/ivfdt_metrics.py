import numpy as np
from typing import Dict
from scipy.linalg import solve

try:
    # If SciPy is available, prefer its robust Lyapunov solver.
    from scipy.linalg import solve_continuous_lyapunov as lyap
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

# --------------------------
# Linear Hopf A-matrix (2N x 2N)
# --------------------------
def construct_matrix_A(a, omega, C, g):
    # Ensure inputs are numpy arrays and validate shapes
    a = np.asarray(a)
    omega = np.asarray(omega)
    C = np.asarray(C)
    
    if a.ndim != 1 or omega.ndim != 1:
        raise ValueError("a and omega must be 1D arrays")
    if C.ndim != 2:
        raise ValueError("C must be a 2D array")
    
    N = a.shape[0]
    if omega.shape[0] != N:
        raise ValueError("a and omega must have the same length")
    if C.shape != (N, N):
        raise ValueError(f"C must be a square matrix of shape ({N}, {N})")
    
    # Calculate row sums of connectivity matrix C
    S = np.sum(C, axis=1)
    
    # Precompute the shared A_xx = A_yy block
    A_xx = np.diag(a - g * S) + g * C
    
    # Construct the full 2N x 2N matrix directly for better performance and memory efficiency
    A = np.zeros((2 * N, 2 * N), dtype=A_xx.dtype)  # Preserve dtype (e.g., float64)
    A[:N, :N] = A_xx             # A_xx block (top-left)
    A[N:, N:] = A_xx             # A_yy block (bottom-right, identical to A_xx)
    A[:N, N:] = -np.diag(omega)  # A_xy block (top-right)
    A[N:, :N] = np.diag(omega)   # A_yx block (bottom-left)
    
    return A

def check_Hurwitz_stability(Gamma, tolerance=1e-10):
    """
    Check if Gamma is Hurwitz stable in the paper's convention: dynamics are
    dx/dt = -Gamma x + noise, so Gamma itself must have ALL eigenvalues with
    POSITIVE real part (equivalently, -Gamma is the conventional Hurwitz
    matrix with all eigenvalues in the left half-plane) for the stationary
    covariance Vinf to exist.

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix.
    tolerance : float
        Eigenvalues with real part <= tolerance are considered non-positive
        (i.e. destabilizing).

    Returns
    -------
    is_stable : bool
        True if ALL eigenvalues have real part > tolerance (checked via the
        minimum real part, not the maximum).
    eig_info : dict
        Contains 'eigenvalues', 'min_real_part', 'num_nonpositive', etc.
    """
    eigenvalues = np.linalg.eigvals(Gamma)
    min_real = np.min(np.real(eigenvalues))
    num_nonpositive = np.sum(np.real(eigenvalues) <= tolerance)

    is_stable = min_real > tolerance
    info = {
        'eigenvalues': eigenvalues,
        'min_real_part': min_real,
        'num_nonpositive': num_nonpositive,
        'sorted_real_parts': np.sort(np.real(eigenvalues))[:5],  # bottom 5 (closest to instability)
    }
    if not is_stable:
        print("\n" + "="*70)
        print("WARNING: Gamma matrix is NOT Hurwitz stable!")
        print("="*70)
        print(f"Min real part of eigenvalues: {info['min_real_part']:.6f}")
        print(f"Number of non-positive real eigenvalues: {info['num_nonpositive']}")
        print(f"Bottom 5 real parts: {info['sorted_real_parts']}")
        print("\nThis means:")
        print("  1. The system is unstable (u(t) → ∞)")
        print("  2. The stationary covariance Vinf does NOT exist")
        print("  3. Results from this calculation are INVALID")
        print("\nPossible fixes:")
        print("  - Check if Gamma = -A is correct (try Gamma = A instead)")
        print("  - Reduce global coupling (gconst)")
        print("  - Check that bifurcation parameter 'a' is appropriate")
        print("="*70 + "\n")
    
    return is_stable, info

# === Stationary covariance === #
def solve_Vinf_from_Lyapunov(Gamma, Q):
    """
    Solve Γ Vinf + Vinf Γ^T = Q for Vinf (the stationary covariance).
    Uses SciPy's solver if available; otherwise falls back to a vec/Kronecker solve.
    
    Parameters
    ----------
    Gamma : (n, n) array
        Drift matrix (should be Hurwitz for stability).
    Q : (n, n) array
        Noise covariance matrix.
        
    Returns
    -------
    Vinf : (n, n) array
        Stationary covariance matrix.
    """   
    n = Gamma.shape[0]
    if _HAVE_SCIPY:
        # SciPy solves A X + X A^T = Q
        return lyap(Gamma, Q)
    else:
        # Fallback: vec form: (I ⊗ Γ + Γ ⊗ I) vec(V) = vec(Q).
        I = np.eye(n)
        K = np.kron(I, Gamma) + np.kron(Gamma, I)
        v = solve(K, Q.reshape(-1))
        return v.reshape(n, n)

# === Integral VFDT === #
def I_inf_var_matrix(Gamma, Vinf, eps=1e-12):
    """
    Compute I_infty (raw) and I_infty^{(var)} (variance-normalized).
    
    I_infty^{(var)} = Delta^{-1/2} I_infty Delta^{-1/2},
    where I_infty = 0.5 (Vinf - Gamma^{-1} Vinf Gamma^T),
    and Delta = Diag(Vinf).

    Parameters
    ----------
    Gamma : (N, N) array
        Drift matrix (Hurwitz).
    Vinf : (N, N) array
        Stationary covariance matrix.
    eps : float
        Small regularizer for inverse sqrt of diagonal.

    Returns
    -------
    Iinf : (N, N) array
        Raw integral FDT violation matrix (non-normalized).
    Iinf_var : (N, N) array
        Variance-equalized integral FDT violation matrix.
    """
    V = 0.5*(Vinf + Vinf.T)

    # Check V is PSD (positive semi-definite).  For a well-conditioned Hurwitz
    # Lyapunov solve this is guaranteed, but near-bifurcation roundoff can
    # produce tiny negative eigenvalues.  Clamp to avoid silently corrupting
    # the off-diagonal I_infty^{(var)} structure.
    _psd_tol = -1e-8          # allow tiny negative eigenvalues from roundoff
    evals = np.linalg.eigvalsh(V)
    if evals[0] < _psd_tol:
        n_neg = int((evals < _psd_tol).sum())
        print(f"  [WARN] Vinf not PSD: min eigenvalue {evals[0]:.3e}, "
              f"{n_neg} eigenvalues below {_psd_tol:.0e} out of {len(evals)}; "
              "clamping to eps")
        # Shift smallest eigenvalue to eps: V ← V + (|λ_min| + eps) I
        V += (-evals[0] + 1e-12) * np.eye(V.shape[0])
        evals = np.linalg.eigvalsh(V)   # recompute for the log below
        print(f"    after clamp: min eigenvalue {evals[0]:.3e}")

    # Lock diag(V) before any potential overwrite
    dV = np.maximum(np.diag(V).astype(float), eps)
    denom = np.sqrt(dV)

    # Prevent in-place modification of the RHS
    # X = solve(Gamma, V, overwrite_b=False, check_finite=False)
    X = np.linalg.solve(Gamma, V.copy())
    M = X @ Gamma.T
    Iinf = 0.5*(V - M)

    Iinf_var = Iinf / (denom[:,None] * denom[None,:])
    return Iinf, Iinf_var

# --- Node metrics --- #
def _compute_node_metrics_from_matrix(I: np.ndarray, N: int) -> Dict[str, np.ndarray]:
    """Helper: compute {I_self, I_cross, I_tot, I_skew} from an (N, N) matrix."""
    # 1) Self
    I_self = np.diag(I).copy()
    
    # 2) Cross
    I_sq = I ** 2
    row_sums_sq = np.sum(I_sq, axis=1) - np.diag(I_sq)
    if N > 1:
        I_cross = np.sqrt(row_sums_sq / (N - 1))
    else:
        I_cross = np.zeros_like(row_sums_sq)
    
    # 3) Skew
    skew_matrix = 0.5 * (I - I.T)
    skew_sq = skew_matrix ** 2
    row_sums_skew_sq = np.sum(skew_sq, axis=1) - np.diag(skew_sq)
    if N > 1:
        I_skew = np.sqrt(row_sums_skew_sq / (N - 1))
    else:
        I_skew = np.zeros_like(row_sums_skew_sq)
    
    # 4) Total
    I_tot = np.sqrt((I_self**2 + (N - 1) * I_cross**2) / N)
    
    return {
        "I_self"  : I_self,
        "I_cross" : I_cross,
        "I_tot"   : I_tot,
        "I_skew"  : I_skew,
    }


def node_iv_fdt_metrics(
    I_inf_var: np.ndarray,
    block: str = "full",
    I_inf_raw: np.ndarray = None,
) -> Dict[str, np.ndarray]:
    """
    Compute node-wise IV–FDT metrics from the integral violation matrix
    I_infty^{(var)}, optionally restricting to the x- or y-block.
    If I_inf_raw is provided, also compute the raw (non-normalized) version.

    Parameters
    ----------
    I_inf_var : array_like, shape (d_full, d_full)
        Full matrix of integral FDT violations (variance-normalized):
            [I_infty^{(var)}]_{ij} = I_infty^{(var)}(i, j)
        - For `block="full"`: d_full = N and we use the entire matrix.
        - For `block="x"` or "y": we assume d_full = 2N and:
              x-block = rows/cols 0..N-1
              y-block = rows/cols N..2N-1

    block : {"full", "x", "y"}, optional
        Which block to use:
        - "full": use the entire (N×N) matrix.
        - "x":    use the upper-left (N×N) block (x/x block).
        - "y":    use the lower-right (N×N) block (y/y block).
    
    I_inf_raw : array_like, shape (d_full, d_full), optional
        Raw (non-normalized) I_inf matrix. If provided, compute raw metrics
        with keys "I_self_raw", "I_cross_raw", "I_tot_raw", "I_skew_raw".

    Returns
    -------
    metrics : dict of str -> np.ndarray
        Each array has length N, where N is the size of the selected block.

        Variance-normalized (always present):
        - "I_self":  diag(I_infty^{(var)})
        - "I_cross": RMS of off-diag rows in I_infty^{(var)}
        - "I_tot":   RMS combining self and cross
        - "I_skew":  RMS of antisymmetric component
        
        Raw (if I_inf_raw provided):
        - "I_self_raw", "I_cross_raw", "I_tot_raw", "I_skew_raw" (same formulas, from I_inf)
    """
    # ------------------------------------------------------------------
    # 0) Convert input to array and select block (full / x / y)
    # ------------------------------------------------------------------
    I_full = np.asarray(I_inf_var, dtype=float)
    if I_full.ndim != 2 or I_full.shape[0] != I_full.shape[1]:
        raise ValueError("I_inf_var must be a square (d_full×d_full) matrix.")

    d_full = I_full.shape[0]

    # Select block
    if block == "full":
        N = d_full
        sl = slice(0, N)
    elif block in ("x", "y"):
        if d_full % 2 != 0:
            raise ValueError("Matrix is not 2N×2N; cannot split into x/y blocks.")
        N = d_full // 2
        if block == "x":
            sl = slice(0, N)
        else:  # "y"
            sl = slice(N, 2 * N)
    else:
        raise ValueError("block must be 'x', 'y', or 'full'.")

    # Extract the selected block
    I = I_full[sl, sl]  # shape (N, N)

    # Compute variance-normalized metrics
    results = _compute_node_metrics_from_matrix(I, N)

    # Compute raw metrics if provided
    if I_inf_raw is not None:
        I_raw_full = np.asarray(I_inf_raw, dtype=float)
        I_raw = I_raw_full[sl, sl]
        raw_results = _compute_node_metrics_from_matrix(I_raw, N)
        # Rename keys to have "_raw" suffix
        for key, val in raw_results.items():
            results[key + "_raw"] = val

    return results

# --- Global metrics --- #
def _compute_global_metrics_from_matrix(I: np.ndarray, N: int) -> Dict[str, float]:
    """Helper: compute {I_self_RMS, I_cross_RMS, I_tot_RMS, I_skew_RMS} from (N, N) matrix."""
    I_sq = I**2

    # I_self^RMS: diagonal RMS
    diag_sq = np.diag(I_sq)
    I_self_RMS = np.sqrt(np.mean(diag_sq))

    # Off-diagonal mask
    offdiag_mask = ~np.eye(N, dtype=bool)
    offdiag_vals_sq = I_sq[offdiag_mask]

    # I_cross^RMS: off-diagonal RMS
    if N > 1:
        I_cross_RMS = np.sqrt(offdiag_vals_sq.mean())
    else:
        I_cross_RMS = np.nan

    # I_tot^RMS: full RMS
    I_tot_RMS = np.sqrt(I_sq.mean())

    # I_skew^RMS: global antisymmetric/off-diagonal RMS
    A = 0.5 * (I - I.T)
    A_sq = A**2
    A_offdiag_sq = A_sq[offdiag_mask]

    if N > 1:
        I_skew_RMS = np.sqrt(A_offdiag_sq.mean())
    else:
        I_skew_RMS = np.nan

    # I_sym^RMS: global symmetric/off-diagonal RMS
    Ssym = 0.5 * (I + I.T)
    Ssym_offdiag_sq = (Ssym ** 2)[offdiag_mask]
    I_sym_RMS = np.sqrt(Ssym_offdiag_sq.mean()) if N > 1 else np.nan

    return {
        "I_self_RMS":  I_self_RMS,
        "I_cross_RMS": I_cross_RMS,
        "I_tot_RMS":   I_tot_RMS,
        "I_skew_RMS":  I_skew_RMS,
        "I_sym_RMS": I_sym_RMS,
    }


def global_iv_fdt_metrics(
    I_inf_var: np.ndarray,
    block: str = "full",
    I_inf_raw: np.ndarray = None,
) -> Dict[str, float]:
    """
    Global IV–FDT metrics on I_infty^{(var)}, optionally restricted
    to x- or y-block (assuming a 2N×2N structure).
    If I_inf_raw is provided, also compute the raw (non-normalized) version.

    Parameters
    ----------
    I_inf_var : array_like, shape (d_full, d_full)
        Variance-normalized integral FDT violation matrix.
    block : {"full", "x", "y"}, optional
        Which block to use.
    I_inf_raw : array_like, shape (d_full, d_full), optional
        Raw (non-normalized) I_inf matrix. If provided, compute raw metrics
        with keys "I_self_RMS_raw", "I_cross_RMS_raw", etc.

    Returns
    -------
    dict
        Variance-normalized (always):
        - I_self_RMS, I_cross_RMS, I_tot_RMS, I_skew_RMS
        
        Raw (if I_inf_raw provided):
        - I_self_RMS_raw, I_cross_RMS_raw, I_tot_RMS_raw, I_skew_RMS_raw
    """
    I_full = np.asarray(I_inf_var, dtype=float)
    if I_full.ndim != 2 or I_full.shape[0] != I_full.shape[1]:
        raise ValueError("I_inf_var must be a square (d_full×d_full) matrix.")

    d_full = I_full.shape[0]

    # --- Block selection: full / x / y ---
    if block == "full":
        N = d_full
        sl = slice(0, N)
    elif block in ("x", "y"):
        if d_full % 2 != 0:
            raise ValueError("Matrix is not 2N×2N; cannot split into x/y blocks.")
        N = d_full // 2
        if block == "x":
            sl = slice(0, N)
        else:  # "y"
            sl = slice(N, 2 * N)
    else:
        raise ValueError("block must be 'x', 'y', or 'full'.")

    I = I_full[sl, sl]  # (N×N)

    # Compute variance-normalized metrics
    results = _compute_global_metrics_from_matrix(I, N)

    # Compute raw metrics if provided
    if I_inf_raw is not None:
        I_raw_full = np.asarray(I_inf_raw, dtype=float)
        I_raw = I_raw_full[sl, sl]
        raw_results = _compute_global_metrics_from_matrix(I_raw, N)
        # Rename keys to have "_raw" suffix
        for key, val in raw_results.items():
            results[key + "_raw"] = val

    return results


# ---------- convenience wrapper ----------

def compute_all_nodes(Gamma, Q, block='full', eps=1e-12, check_stability=True):
    """
    Compute all node-level IV-FDT metrics.
    
    Parameters
    ----------
    Gamma : (2N, 2N) array
        Drift matrix (should be Hurwitz stable).
    Q : (2N, 2N) array
        Noise covariance matrix.
    block : {'full', 'x', 'y'}, optional
        Which block to compute metrics for.
    eps : float
        Regularizer for variance equalization.
    check_stability : bool
        If True, check if Gamma is Hurwitz and warn if not.
        
    Returns
    -------
    dict
        Contains Vinf, I_inf_var, and node-level metrics.
    """
    # Optional stability check; capture result to gate downstream use
    is_stable = True
    if check_stability:
        try:
            is_stable, _ = check_Hurwitz_stability(Gamma)
        except Exception as e:
            print(f"  [WARN] Stability check failed: {e}")
    if not is_stable:
        print("  [WARN] Continuing with unstable Gamma — results will be invalid")
    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
    I_inf, I_inf_var = I_inf_var_matrix(Gamma, Vinf, eps=eps)
    results = node_iv_fdt_metrics(I_inf_var, block=block, I_inf_raw=I_inf)
    I_inf_var_node_self  = results["I_self"]
    I_inf_var_node_cross = results["I_cross"]
    I_inf_var_node_tot   = results["I_tot"]
    I_inf_var_node_skew  = results["I_skew"]
    I_inf_node_self  = results.get("I_self_raw")
    I_inf_node_cross = results.get("I_cross_raw")
    I_inf_node_tot   = results.get("I_tot_raw")
    I_inf_node_skew  = results.get("I_skew_raw")
    del results

    return {
        "Vinf": Vinf,
        "I_inf_var": I_inf_var,
        "I_inf_var_node_self": I_inf_var_node_self,
        "I_inf_var_node_cross": I_inf_var_node_cross,
        "I_inf_var_node_tot": I_inf_var_node_tot,
        "I_inf_var_node_skew": I_inf_var_node_skew,
        "I_inf": I_inf,
        "I_inf_node_self": I_inf_node_self,
        "I_inf_node_cross": I_inf_node_cross,
        "I_inf_node_tot": I_inf_node_tot,
        "I_inf_node_skew": I_inf_node_skew,
        "is_stable": is_stable,
    }

def compute_all_global(Gamma, Q, block='full', eps=1e-12, check_stability=True):
    """
    Compute all global (RMS) IV-FDT metrics.
    
    Parameters
    ----------
    Gamma : (2N, 2N) array
        Drift matrix (should be Hurwitz stable).
    Q : (2N, 2N) array
        Noise covariance matrix.
    block : {'full', 'x', 'y'}, optional
        Which block to compute metrics for.
    eps : float
        Regularizer for variance equalization.
    check_stability : bool
        If True, check if Gamma is Hurwitz and warn if not.
        
    Returns
    -------
    dict
        Contains Vinf, I_inf_var, and global metrics.
    """
    # Optional stability check; capture result to gate downstream use
    is_stable = True
    if check_stability:
        try:
            is_stable, _ = check_Hurwitz_stability(Gamma)
        except Exception as e:
            print(f"  [WARN] Stability check failed: {e}")
    if not is_stable:
        print("  [WARN] Continuing with unstable Gamma — results will be invalid")
    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
    I_inf, I_inf_var = I_inf_var_matrix(Gamma, Vinf, eps=eps)
    results = global_iv_fdt_metrics(I_inf_var, block=block, I_inf_raw=I_inf)
    I_inf_var_global_self_RMS  = results["I_self_RMS"]
    I_inf_var_global_cross_RMS = results["I_cross_RMS"]
    I_inf_var_global_tot_RMS   = results["I_tot_RMS"]
    I_inf_var_global_skew_RMS  = results["I_skew_RMS"]
    I_inf_global_self_RMS  = results["I_self_RMS_raw"]
    I_inf_global_cross_RMS = results["I_cross_RMS_raw"]
    I_inf_global_tot_RMS   = results["I_tot_RMS_raw"]
    I_inf_global_skew_RMS  = results["I_skew_RMS_raw"]
    del results

    return {
        "Vinf": Vinf,
        "I_inf": I_inf,
        "I_inf_var": I_inf_var,
        "I_inf_var_global_self_RMS":  I_inf_var_global_self_RMS,
        "I_inf_var_global_cross_RMS": I_inf_var_global_cross_RMS,
        "I_inf_var_global_tot_RMS":   I_inf_var_global_tot_RMS,
        "I_inf_var_global_skew_RMS":  I_inf_var_global_skew_RMS,
        "I_inf_global_self_RMS":  I_inf_global_self_RMS,
        "I_inf_global_cross_RMS": I_inf_global_cross_RMS,
        "I_inf_global_tot_RMS":   I_inf_global_tot_RMS,
        "I_inf_global_skew_RMS":  I_inf_global_skew_RMS,
        "is_stable": is_stable,
    }


def _compute_rsn_block_metrics(I, rsn_indices, rsn_names):
    """Helper: compute {I_within, I_mag, I_skew} from (N,N) matrix and RSN indices."""
    K = len(rsn_names)
    
    # 1) I_within(B): RMS over off-diagonal elements within each RSN
    I_within = np.full(K, np.nan, dtype=float)
    for k in range(K):
        idx = np.asarray(rsn_indices[k], dtype=int)
        n = len(idx)
        if n <= 1:
            continue
        sub = I[np.ix_(idx, idx)]
        mask_offdiag = ~np.eye(n, dtype=bool)
        vals = sub[mask_offdiag]
        if vals.size > 0:
            I_within[k] = np.sqrt(np.mean(vals**2))
    
    # 2) I^mag_{A,B}: RMS over block (rows A) x (cols B).
    #    Unsigned but ordered: I_mag[a, b] != I_mag[b, a] in general,
    #    so all K(K-1) off-diagonal entries are independent.
    I_mag = np.full((K, K), np.nan, dtype=float)
    for a in range(K):
        ia = np.asarray(rsn_indices[a], dtype=int)
        na = len(ia)
        if na == 0:
            continue
        for b in range(K):
            ib = np.asarray(rsn_indices[b], dtype=int)
            nb = len(ib)
            if nb == 0:
                continue
            block_AB = I[np.ix_(ia, ib)]
            I_mag[a, b] = np.sqrt(np.mean(block_AB**2))
    
    # 3) I^skew_{A,B}: block-level skew. Exactly antisymmetric under block
    #    exchange, so only K(K-1)/2 off-diagonal entries are independent.
    #    Row index first, column index second, matching verify_sign_convention.py.
    #    NOTE: this is a transformed observable, not a probability flux; its
    #    sign is not a driver/receiver claim (use J_tilde for that).
    I_skew = np.full((K, K), 0.0, dtype=float)
    for a in range(K):
        ia = np.asarray(rsn_indices[a], dtype=int)
        na = len(ia)
        if na == 0:
            continue
        for b in range(K):
            ib = np.asarray(rsn_indices[b], dtype=int)
            nb = len(ib)
            if nb == 0:
                continue
            block_AB = I[np.ix_(ia, ib)]  # shape (na, nb)
            block_BA = I[np.ix_(ib, ia)]  # shape (nb, na)
            sum_AB = np.sum(block_AB)
            sum_BA = np.sum(block_BA)
            I_skew[a, b] = 0.5 * (sum_AB - sum_BA) / (na * nb)
    
    # enforce exactly zero on the diagonal
    for k in range(K):
        I_skew[k, k] = 0.0
    
    return I_within, I_mag, I_skew


def compute_rsn_block_metrics_from_indices(
    I: np.ndarray,
    rsn_indices,
    rsn_names,
    I_raw: np.ndarray = None,
):
    """
    Compute RSN/block-level metrics from I = I_infty^(var) using
    pre-built RSN indices (list of arrays) and names (list of str).

    Thin wrapper around _compute_rsn_block_metrics that skips the
    AAL_labels -> indices step (caller already has indices).

    Parameters
    ----------
    I : (N, N) array
        Node-level integral FDT violation matrix.
    rsn_indices : list of np.ndarray
        List of parcel index arrays, one per RSN.
    rsn_names : list of str
        Names of each RSN, same order as rsn_indices.
    I_raw : (N, N) array, optional
        Raw (non-normalized) I_inf matrix.

    Returns
    -------
    dict with keys:
        "I_within" : (K,) array -- within-block RMS per network
        "I_mag"  : (K, K) array -- between-block RMS magnitude
        "I_skew"   : (K, K) array -- directed skew between blocks
        "rsn_names": list of str -- names passed in
        "rsn_indices": list of np.ndarray -- indices passed in

        Raw versions (if I_raw provided):
        "I_within_raw", "I_mag_raw", "I_skew_raw"
    """
    I = np.asarray(I, dtype=float)

    I_within, I_mag, I_skew = _compute_rsn_block_metrics(I, rsn_indices, rsn_names)

    results = {
        "I_within": I_within,
        "I_mag": I_mag,
        "I_skew": I_skew,
        "rsn_names": rsn_names,
        "rsn_indices": rsn_indices,
    }

    if I_raw is not None:
        I_raw = np.asarray(I_raw, dtype=float)
        I_within_raw, I_mag_raw, I_skew_raw = _compute_rsn_block_metrics(
            I_raw, rsn_indices, rsn_names
        )
        results["I_within_raw"] = I_within_raw
        results["I_mag_raw"] = I_mag_raw
        results["I_skew_raw"] = I_skew_raw

    return results


#: Permutations processed at once inside sign_flip_block_permutation_test.
#: Only affects peak memory, never the result (the statistic is a count).
_PERM_CHUNK = 500


def sign_flip_block_permutation_test(
    I_skew_sub: np.ndarray,
    n_perm: int = 10000,
    random_state=None,
):
    """
    Sign-flip permutation test for per-subject directed RSN block-skew values.

    Null hypothesis per block edge (a, b): the per-subject signed values
    I_skew_sub[:, a, b] carry no consistent cross-subject direction, i.e.
    each subject's sign is exchangeable with its negation (pure subject-level
    noise, no population-level directional bias). Under this null, randomly
    flipping each subject's sign (independently, p=0.5) and recomputing the
    cohort median gives the null distribution of the median for that edge.
    The same shared sign-flip draws are reused across all edges within a
    permutation (this does not bias any single edge's marginal null, since
    each edge's test only depends on its own column of flips).

    Parameters
    ----------
    I_skew_sub : (N_SUB, K, K) array
        Per-subject signed directed skew-between block matrices (diagonal
        is exactly zero by construction).
    n_perm : int
        Number of sign-flip permutations.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    dict with keys:
        "median_skew" : (K, K) array -- per-edge median across subjects
                         (the point estimate reported in figures)
        "p_value"     : (K, K) array -- two-sided permutation p-value of the
                         observed median against the sign-flip null
                         (diagonal is NaN)
    """
    I_skew_sub = np.asarray(I_skew_sub, dtype=float)
    N_SUB, K, K2 = I_skew_sub.shape
    assert K == K2, "I_skew_sub must have shape (N_SUB, K, K)"

    median_skew = np.median(I_skew_sub, axis=0)

    rng = np.random.default_rng(random_state)
    # int8 rather than float64: the draw is identical (rng.choice picks indices,
    # so the +-1 sequence does not depend on the dtype of the choice array), but
    # the resident array is 9 MB instead of 74 MB at n_perm=10000, N_SUB=968.
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_perm, N_SUB))

    p_value = np.full((K, K), np.nan)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            v = I_skew_sub[:, a, b]
            obs = median_skew[a, b]
            # Chunked over permutations. `signs * v` materialises an
            # (n_perm, N_SUB) float64 temporary and np.median partitions a
            # second copy -- ~148 MB per edge at the sizes above, and the
            # parcel-level call runs K*K-K = 3782 edges per task. Chunking caps
            # the transient at ~7 MB. The result is *exact*, not approximate:
            # the statistic is a count over permutations, so summing the count
            # per chunk equals counting over all permutations at once.
            count = 0
            for i in range(0, n_perm, _PERM_CHUNK):
                null = np.median(signs[i:i + _PERM_CHUNK] * v[None, :], axis=1)
                count += int(np.count_nonzero(np.abs(null) >= np.abs(obs)))
            p_value[a, b] = (count + 1) / (n_perm + 1)

    return {"median_skew": median_skew, "p_value": p_value}


def compute_RSN_block_metrics_I(
    I: np.ndarray,
    AAL_labels,
    RSN_to_labels,
    I_raw: np.ndarray = None,
):
    """
    Compute RSN/block-level metrics for I = I_infty^(var).
    If I_raw is provided, also compute the raw (non-normalized) version.

    Implements:
        - I_within(B): RMS over off-diagonal entries within each RSN B
        - I_{A<-B}: RMS over all entries in block A x B
        - I_{A<->B}^skew: average skew between A and B

    Parameters
    ----------
    I : (N, N) array
        Node-level integral FDT violation matrix, I_infty^(var).
    AAL_labels : list of str
        Length-N list of parcel names, in the same order as I.
        For the WakeSleep AAL90 data this is AAL_labels_data_order (mirrored:
        L1..L45, R45..R1), NOT AAL_labels_non_symmetric.
    RSN_to_labels : dict
        Mapping RSN_name -> list of AAL90 labels in that RSN.
        (e.g. RSN_to_AAL90_labels or RSN_to_AAL90_labels_extended)
    I_raw : (N, N) array, optional
        Raw (non-normalized) I_inf matrix. If provided, compute raw metrics
        with keys suffixed "_raw".

    Returns
    -------
    dict with keys:
        Variance-normalized:
        - "I_within", "I_mag", "I_skew"
        
        Raw (if I_raw provided):
        - "I_within_raw", "I_mag_raw", "I_skew_raw"
        
        Always:
        - "rsn_names", "rsn_indices", "unassigned"
    """
    I = np.asarray(I, dtype=float)

    # Build RSN structure
    rsn_names, rsn_indices, unassigned = build_rsn_indices(
        AAL_labels, RSN_to_labels
    )
    
    # Compute variance-normalized metrics
    I_within, I_mag, I_skew = _compute_rsn_block_metrics(I, rsn_indices, rsn_names)
    
    results = {
        "I_within": I_within,
        "I_mag": I_mag,
        "I_skew": I_skew,
        "rsn_names": rsn_names,
        "rsn_indices": rsn_indices,
        "unassigned": unassigned,
    }
    
    # Compute raw metrics if provided
    if I_raw is not None:
        I_raw = np.asarray(I_raw, dtype=float)
        I_within_raw, I_mag_raw, I_skew_raw = _compute_rsn_block_metrics(
            I_raw, rsn_indices, rsn_names
        )
        results["I_within_raw"] = I_within_raw
        results["I_mag_raw"] = I_mag_raw
        results["I_skew_raw"] = I_skew_raw
    
    return results

def build_rsn_indices(AAL_labels, RSN_to_labels):
    """
    Return:
      rsn_names: list of RSN names (in fixed order)
      rsn_indices: list of np.arrays with parcel indices for each RSN
      unassigned: list of parcel labels that are not in any RSN
    """
    label_to_idx = {lab: i for i, lab in enumerate(AAL_labels)}
    rsn_names = list(RSN_to_labels.keys())

    rsn_indices = []
    assigned = set()
    for rsn in rsn_names:
        idxs = []
        for lab in RSN_to_labels[rsn]:
            if lab not in label_to_idx:
                raise ValueError(f"Label {lab} not found in AAL_labels.")
            i = label_to_idx[lab]
            idxs.append(i)
            assigned.add(i)
        rsn_indices.append(np.array(idxs, dtype=int))

    unassigned = [AAL_labels[i] for i in range(len(AAL_labels)) if i not in assigned]
    return rsn_names, rsn_indices, unassigned
