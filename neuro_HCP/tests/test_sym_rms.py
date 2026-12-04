import numpy as np
from fdt.ivfdt_metrics import global_iv_fdt_metrics

def _offdiag(M):
    N = M.shape[0]
    return M[~np.eye(N, dtype=bool)]

def test_sym_rms_present_and_correct():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((6, 6))
    out = global_iv_fdt_metrics(M, block="full")
    assert "I_sym_RMS" in out
    S = 0.5 * (M + M.T)
    expected = np.sqrt((_offdiag(S) ** 2).mean())
    assert np.isclose(out["I_sym_RMS"], expected)

def test_symmetric_matrix_skew_zero_sym_equals_cross():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((5, 5))
    M = A + A.T  # symmetric
    out = global_iv_fdt_metrics(M, block="full")
    assert np.isclose(out["I_skew_RMS"], 0.0, atol=1e-12)
    assert np.isclose(out["I_sym_RMS"], out["I_cross_RMS"])

def test_raw_key_present_when_raw_given():
    rng = np.random.default_rng(2)
    M = rng.standard_normal((4, 4))
    out = global_iv_fdt_metrics(M, block="full", I_inf_raw=M)
    assert "I_sym_RMS_raw" in out
