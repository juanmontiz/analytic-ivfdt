import math
import numpy as np
from scipy import linalg


def hopf_int(gC: np.ndarray, f_diff: np.ndarray, sigma: np.ndarray, a_vec: np.ndarray):
    N = gC.shape[0]
    wo = f_diff * (2 * math.pi)

    s = gC.sum(axis=1)
    B = np.diag(s)

    Axx = np.diag(a_vec) - B + gC
    Ayy = Axx.copy()
    Axy = -np.diag(wo)
    Ayx = np.diag(wo)

    A = np.block([[Axx, Axy], [Ayx, Ayy]])

    if np.isscalar(sigma):
        Qn = (sigma ** 2) * np.eye(2 * N)
    else:
        Qn = np.diag(np.tile(np.square(sigma), 2))

    Cvth = lyapunov_symmetric(A, Qn)
    FCth = corrcoef_from_cov(Cvth)

    FC = FCth[:N, :N]
    CV = Cvth[:N, :N]
    return FC, CV, Cvth, A


def corrcoef_from_cov(C: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(np.diag(C), 0))
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.divide(C, denom, out=np.zeros_like(C), where=denom > 0)
    np.fill_diagonal(R, 1.0)
    return R


def lyapunov_symmetric(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    # Solve A X + X A^T = -Q
    return linalg.solve_continuous_lyapunov(A, -Q)
