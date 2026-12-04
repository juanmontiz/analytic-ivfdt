"""
Ground-truth check for the sign convention used throughout this project:
positive (J_ss)_{ij} denotes a net current i->j ("i drives j"), i.e. the row
index is the source and the column index is the target. See the "Sign
convention" paragraph in the main-text Methods and in the SM.

Directional claims are anchored to J_ss / J_tilde only. I_infty^skew follows
the same row->column index convention, but because I_infty = Gamma^-1 J_ss
its entries need not share the sign of the corresponding current, so its sign
is NOT a driver/receiver statement.

Method: build a 2D OU process whose deterministic/stochastic rotation
direction is unambiguous by direct inspection, then check the sign of
the corresponding antisymmetric matrix entry against that direction.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap


def check_sign_convention():
    g, c = 1.0, 0.7
    Gamma = np.array([[g, -c],
                       [c,  g]])
    Q = np.eye(2) * 2.0

    # Deterministic flow at x=(1,0): xdot = -Gamma @ x
    x0 = np.array([1.0, 0.0])
    xdot = -Gamma @ x0
    # xdot[1] < 0 means the flow at the +1-axis point moves toward -2,
    # i.e. clockwise, i.e. current direction is "2 -> 1" (j -> i for i=1,j=2).
    assert xdot[1] < 0, "test setup no longer produces clockwise flow"

    Vinf = lyap(Gamma, Q)
    Jss = 0.5 * (Gamma @ Vinf - Vinf @ Gamma.T)
    J01 = Jss[0, 1]  # (i=1, j=2) in 1-indexed notation

    # Independent confirmation via Monte Carlo circulation estimator:
    # <x_i J_j - x_j J_i> = 2 * Jss_ij, using the local current field
    # J(x)/p(x) = M @ x with M = -Gamma + 0.5 * Q @ Vinf^{-1}.
    Vinv = np.linalg.inv(Vinf)
    M = -Gamma + 0.5 * Q @ Vinv
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal(mean=[0, 0], cov=Vinf, size=2_000_000)
    Jvals = X @ M.T
    C01_mc = np.mean(X[:, 0] * Jvals[:, 1] - X[:, 1] * Jvals[:, 0])

    print(f"Deterministic flow at (1,0): xdot = {xdot}  (clockwise, current 2->1)")
    print(f"Jss[i=1,j=2] = {J01:.4f}  (negative, as expected for j->i)")
    print(f"Monte Carlo <x1 J2 - x2 J1> = {C01_mc:.4f}  (expect ~= 2*Jss = {2*J01:.4f})")

    assert J01 < 0, "sign convention check failed: expected negative entry for j->i flow"
    assert abs(C01_mc - 2 * J01) < 0.05, "Monte Carlo circulation does not match analytic Jss"

    print("\nPASS: positive (J_ss)_ij  <=>  current i->j (row = source, col = target).")
    print("      Any plotting code where a positive entry is read as 'j drives i'")
    print("      or draws an arrow j->i is using the INVERTED convention.")


if __name__ == "__main__":
    check_sign_convention()
