"""Additivity and stability of the directed block flux (Appendix B of Figure_3_discussion.md,
moved here 2026-11-15).

1. Additivity: the full block flux is compared with the sum of its two sources (C-asymmetry
   and frequency differences), computed separately.
2. Stability: split-half reliability (Spearman-Brown corrected), bootstrap correlation with
   the full-sample pattern, sign stability of the 21 Yeo7 network pairs, and the stability of
   the most influential network ("hub") across bootstrap resamples.

Reuses the functions of flux_decomposition.py (same directory). Caps HCP at 150 subjects per
condition; seed 0.

Usage
    python additivity_stability.py
"""
import numpy as np

from flux_decomposition import Jt, NAMES, block, cfg, load_condition

rng = np.random.default_rng(0)
ou = np.triu_indices(7, 1)
SUB = {}

for t in cfg:
    idx, D = load_condition(t)
    ns = min(D["a_sub"].shape[0], 150)
    F, A, W_ = [], [], []
    for k in range(ns):
        a = D["a_sub"][k]
        w = 2 * np.pi * D["f_diff_sub"][k]
        C = D["Ceff_sub"][k]
        s = D["sigma_sub"][k]
        one = np.ones(len(a))
        F.append(block(Jt(a, w, C, s)[0], idx))
        A.append(block(Jt(a, np.median(w) * one, C, s)[0], idx))      # C-asymmetry part
        W_.append(block(Jt(a, w, 0.5 * (C + C.T), s)[0], idx))        # frequency part
    SUB[t] = [np.array(x) for x in (F, A, W_)]
    F_med, A_med, W_med = [np.median(x, 0) for x in SUB[t]]
    res = F_med - A_med - W_med
    print(f"{t}: additivity ||full-(Casym+omega)||/||full|| = "
          f"{np.linalg.norm(res[ou]) / np.linalg.norm(F_med[ou]):.2f}"
          f"   corr(full, Casym+omega)={np.corrcoef(F_med[ou], (A_med + W_med)[ou])[0, 1]:.2f}")


def med(X):
    return np.median(X, 0)[ou]


for t in ["W", "N3", "REST1"]:
    X = SUB[t][0]
    n = len(X)
    if t == "REST1":   # mimic n = 15 by subsampling
        sh = []
        for _ in range(1000):
            p = rng.choice(n, 15, replace=False)
            sh.append(np.corrcoef(med(X[p[:7]]), med(X[p[7:]]))[0, 1])
        print(f"REST1 subsampled to n=15: split-half r median {np.median(sh):.2f}"
              f"  [IQR {np.percentile(sh, 25):.2f},{np.percentile(sh, 75):.2f}]")
        continue
    sh = []
    for _ in range(1000):
        p = rng.permutation(n)
        sh.append(np.corrcoef(med(X[p[:7]]), med(X[p[7:]]))[0, 1])
    rsh = np.median(sh)
    sb = 2 * rsh / (1 + rsh)
    full = med(X)
    bs = np.array([med(X[rng.integers(0, n, n)]) for _ in range(2000)])
    signc = (np.sign(bs) == np.sign(full)).mean(0)
    rb = np.array([np.corrcoef(b, full)[0, 1] for b in bs])
    out_full = np.median(X, 0).sum(1)
    hub = np.argmax(np.abs(out_full))
    hubs = [np.argmax(np.abs(np.median(X[rng.integers(0, n, n)], 0).sum(1))) for _ in range(2000)]
    print(f"{t}: split-half r median {rsh:.2f} [IQR {np.percentile(sh, 25):.2f},"
          f"{np.percentile(sh, 75):.2f}] -> Spearman-Brown full-n reliability {sb:.2f}")
    print(f"    bootstrap corr with full-sample pattern: median {np.median(rb):.2f} "
          f"[5%: {np.percentile(rb, 5):.2f}]")
    print(f"    edges with sign stable in >=95% of bootstraps: {(signc >= 0.95).sum()}/21 ;"
          f" >=80%: {(signc >= 0.8).sum()}/21")
    print(f"    hub = {NAMES[hub]} (out {out_full[hub] / 6:+.1e}); same hub in"
          f" {np.mean(np.array(hubs) == hub) * 100:.0f}% of bootstraps")
