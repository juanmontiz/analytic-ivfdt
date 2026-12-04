#!/usr/bin/env python3
"""
5_ivfdt_core.py — Step 5a: IV-FDT Computation

Core mathematical functions for the Integral Violation of the
Fluctuation-Dissipation Theorem (IV-FDT) framework.

Theory
------
For a multivariate OU process  dx/dt = -Γ x + η(t),
the IV-FDT matrix is:

    I_∞ = V_∞ - (1/2) Γ⁻¹ Q

where V_∞ is the stationary covariance, Γ the drift matrix, and Q the
noise covariance.  A variance-normalised version is also provided:

    I_var[i,j] = I_∞[i,j] / sqrt(V_∞[i,i] V_∞[j,j])

Decomposing into symmetric and antisymmetric parts:
  - Symmetric: magnitude of violation (distance from FDT equilibrium)
  - Antisymmetric: directionality of nonequilibrium heat flow (i→j vs j→i)

The static perturbability (susceptibility) is χ_∞ = Γ⁻¹.

Functions
---------
compute_ivfdt                     — I_∞ = V_∞ - (1/2) Γ⁻¹ Q
compute_variance_normalized_ivfdt — variance-normalised I_var and raw I_∞
decompose_symmetric_antisymmetric — split any matrix into S and A parts
compute_global_metrics            — RMS scalars summarising the IV-FDT matrix
compute_perturbability_map        — χ_∞ = Γ⁻¹ and column-sum perturbability
compute_node_metrics              — per-node outflow, self-violation, perturbability
"""

import numpy as np
from scipy.linalg import inv, norm


# =============================================================================
# 5A. IV-FDT matrices
# =============================================================================

def compute_ivfdt(V_inf, Gamma, Q):
    """
    Raw IV-FDT matrix.

    I_∞ = V_∞ - (1/2) Γ⁻¹ Q

    Parameters
    ----------
    V_inf : (d, d) stationary covariance
    Gamma : (d, d) drift matrix
    Q     : (d, d) noise covariance

    Returns
    -------
    I_inf : (d, d) ndarray
    """
    return V_inf - 0.5 * inv(Gamma) @ Q


def compute_variance_normalized_ivfdt(V_inf, Gamma, Q):
    """
    Variance-normalised IV-FDT.

    I_var[i,j] = I_∞[i,j] / sqrt(V_∞[i,i] · V_∞[j,j])

    Returns
    -------
    I_var : (d, d) ndarray — variance-normalised (used for all downstream analysis)
    I_inf : (d, d) ndarray — raw (un-normalised)
    """
    I_inf      = compute_ivfdt(V_inf, Gamma, Q)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(V_inf)))
    I_var      = d_inv_sqrt @ I_inf @ d_inv_sqrt
    return I_var, I_inf


def decompose_symmetric_antisymmetric(M):
    """
    Decompose M into symmetric and antisymmetric parts.

    Returns
    -------
    I_sym  : (d, d) — 0.5 (M + Mᵀ)  — FDT violation magnitude
    I_anti : (d, d) — 0.5 (M - Mᵀ)  — directionality of heat flow
    """
    return 0.5 * (M + M.T), 0.5 * (M - M.T)


# =============================================================================
# 5B. Global scalar metrics
# =============================================================================

def compute_global_metrics(I_var):
    """
    Compute global RMS metrics from the variance-normalised IV-FDT matrix.

    Metrics
    -------
    I_self_rms   : RMS of diagonal entries (self FDT violation)
    I_cross_rms  : RMS of off-diagonal entries
    I_total_rms  : Frobenius norm / d  (total violation)
    I_skew_rms   : Frobenius norm of antisymmetric part / d  (heat flow)
    ratio_anti_sym : ||I_anti||_F / ||I_sym||_F
    frob_sym     : ||I_sym||_F
    frob_anti    : ||I_anti||_F

    Returns
    -------
    dict with all metrics listed above
    """
    d = I_var.shape[0]
    I_sym, I_anti = decompose_symmetric_antisymmetric(I_var)

    diag_vals   = np.diag(I_var)
    I_self_rms  = np.sqrt(np.mean(diag_vals ** 2))

    mask_off    = ~np.eye(d, dtype=bool)
    I_cross_rms = np.sqrt(np.mean(I_var[mask_off] ** 2))
    I_total_rms = norm(I_var,  'fro') / np.sqrt(d * d)
    I_skew_rms  = norm(I_anti, 'fro') / np.sqrt(d * d)

    sym_norm  = norm(I_sym,  'fro')
    anti_norm = norm(I_anti, 'fro')
    ratio     = anti_norm / sym_norm if sym_norm > 0 else 0.0

    return {
        'I_self_rms':    I_self_rms,
        'I_cross_rms':   I_cross_rms,
        'I_total_rms':   I_total_rms,
        'I_skew_rms':    I_skew_rms,
        'ratio_anti_sym': ratio,
        'frob_sym':      sym_norm,
        'frob_anti':     anti_norm,
    }


# =============================================================================
# 5C. Perturbability
# =============================================================================

def compute_perturbability_map(Gamma, Q):
    """
    Static susceptibility χ_∞ = Γ⁻¹ and scalar perturbability per node.

    χ_∞[i,j] = steady-state displacement of mode i per unit sustained
                forcing at mode j.

    perturbability[j] = Σ_i χ_∞[i,j]  (total system response to forcing at j)

    Returns
    -------
    chi_inf        : (d, d) ndarray
    perturbability : (d,) ndarray
    """
    chi_inf        = inv(Gamma)
    perturbability = np.sum(chi_inf, axis=0)
    return chi_inf, perturbability


# =============================================================================
# 5D. Node-level metrics
# =============================================================================

def compute_node_metrics(I_var, I_anti, perturbability, node_names):
    """
    Compute per-node IV-FDT metrics.

    Metrics
    -------
    I_self[i]         = I_var[i,i]                         (diagonal FDT violation)
    I_cross[i]        = RMS of off-diagonal entries in row i
    I_total[i]        = RMS of all entries in row i
    I_skew[i]         = RMS of antisymmetric contributions involving node i
    net_outflow[i]    = +Σ_j I_anti[i,j]                  (positive = net heat sender;
                         verified sign convention: I_anti[i,j] > 0 means i → j,
                         "i drives j" — see FDT_Neuro/verify_sign_convention.py)
    perturbability[i] = Σ_j χ_∞[j,i]                      (sum of χ_∞ column i)

    Formulas (from IVFDT_equations.md):
    - I_self(i) := I_var[i,i]
    - I_cross(i) := sqrt( (1/(N-1)) * Σ_{j≠i} I_var[i,j]² )
    - I_total(i) := sqrt( (1/N) * Σ_j I_var[i,j]² )
    - I_skew(i) := sqrt( (1/(N-1)) * Σ_{j≠i} ((I_var[i,j] - I_var[j,i])/2)² )

    Returns
    -------
    dict {node_name: {'I_total': float, 'I_self': float, 'I_cross': float,
                      'I_skew': float, 'net_outflow': float, 'perturbability': float}}
    """
    N = len(node_names)
    node_metrics = {}
    
    for i, name in enumerate(node_names):
        # Self IV-FDT (diagonal)
        I_self = float(I_var[i, i])
        
        # Cross IV-FDT (RMS of off-diagonal entries in row i)
        off_diag_mask = np.arange(N) != i
        I_cross = float(np.sqrt(np.mean(I_var[i, off_diag_mask] ** 2)))
        
        # Total IV-FDT (RMS of all entries in row i)
        I_total = float(np.sqrt(np.mean(I_var[i, :] ** 2)))
        
        # Skew IV-FDT (RMS of antisymmetric contributions involving node i)
        # I_skew(i) = sqrt( (1/(N-1)) * Σ_{j≠i} ((I_var[i,j] - I_var[j,i])/2)² )
        skew_terms = np.array([(I_var[i, j] - I_var[j, i]) / 2.0 
                               for j in range(N) if j != i])
        I_skew = float(np.sqrt(np.mean(skew_terms ** 2)))
        
        # Net outflow (positive = net heat sender)
        # Verified sign convention (FDT_Neuro/verify_sign_convention.py, checked
        # against both a deterministic-flow test and a Monte Carlo circulation
        # estimator): I_anti[i,j] > 0 means i → j ("i drives j", outflow from i).
        # net_outflow = total outflow - total inflow = +row_sum(I_anti[i,:])
        net_outflow = float(np.sum(I_anti[i, :]))
        
        node_metrics[name] = {
            'I_total':        I_total,
            'I_self':         I_self,
            'I_cross':        I_cross,
            'I_skew':         I_skew,
            'net_outflow':    net_outflow,
            'perturbability': float(perturbability[i]),
        }
    
    return node_metrics

