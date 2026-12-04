"""SM statistics for the network-localized magnitude and the skew/sym ratio.

Numbers quoted in the SM "Supplementary results" section (network-localized
unsigned magnitude, Limbic outlier, cross-task stability, relative magnitude
of the antisymmetric component), plus the 8-panel magnitude figure
(SM_neuro_fig4_block_between_magnitude). Same inputs and block reduction as
05_IV-FDT_metrics.ipynb (variance-normalised I_inf, per-subject block
reduction, then aggregation across subjects).

Usage:
    MPLBACKEND=Agg python 05_IV-FDT_metrics/block_magnitude_sm.py   # FIT_TAU from fdt.config
    FDT_FIT_TAU=2 MPLBACKEND=Agg python 05_IV-FDT_metrics/block_magnitude_sm.py

Writes output/Ceff1_Tau{FIT_TAU}_subject_var/block_magnitude_sm.{md,pdf,png}.
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

from fdt.config import FIT_TAG, FIT_TAU, PROJECT_ROOT
from fdt.ivfdt_metrics import compute_rsn_block_metrics_from_indices
from fdt.yeo7 import get_yeo7_network_names, load_yeo7_mapping

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
PREFIX = 'I_inf_var'
METRICS_DIR = PROJECT_ROOT / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = PROJECT_ROOT / '05_IV-FDT_metrics' / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# YEO7 blocks, built exactly as in 05_IV-FDT_metrics.ipynb
_, _raw, _ = load_yeo7_mapping(csv_path=PROJECT_ROOT / 'dk62_labels_YEO7.csv')
NAMES = get_yeo7_network_names()
RSN = [np.asarray(_raw[k], dtype=int) for k in sorted(_raw, key=float)]
K = len(NAMES)
LIMBIC = NAMES.index('Limbic')
OFF = ~np.eye(K, dtype=bool)

mag_sub, skew_sub, ratio_sub, rho_sub = {}, {}, {}, {}
for t in TASKS:
    d = scipy.io.loadmat(str(METRICS_DIR / (
        f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat')))
    I = d[f'{PREFIX}_matrix_sub']
    res = [compute_rsn_block_metrics_from_indices(I[s], RSN, NAMES) for s in range(I.shape[0])]
    mag_sub[t] = np.stack([r['I_mag'] for r in res])
    skew_sub[t] = np.stack([r['I_skew'] for r in res])
    skew = d[f'{PREFIX}_global_skew_RMS_sub'].ravel()
    sym = d[f'{PREFIX}_global_sym_RMS_sub'].ravel()
    ratio_sub[t] = skew / sym
    rho_sub[t] = skew / (skew + sym)

lines = [f'# Block magnitude and skew/sym ratio, SM statistics (tau={FIT_TAU}, {FIT_TAG})', '']

# ── Relative magnitude of the antisymmetric component ───────────────────────
pooled = np.concatenate([ratio_sub[t] for t in TASKS])
q = np.percentile(pooled, [50, 25, 75])
lines += ['## skew_RMS / sym_RMS per subject', '',
          f'Pooled (n={pooled.size}): median {q[0]:.4f}  IQR [{q[1]:.4f}, {q[2]:.4f}]', '',
          '| Task | ratio median [IQR] | rho_brk median [IQR] |', '|---|---|---|']
for t in TASKS:
    a = np.percentile(ratio_sub[t], [50, 25, 75])
    b = np.percentile(rho_sub[t], [50, 25, 75])
    lines.append(f'| {t} | {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}] | {b[0]:.4f} [{b[1]:.4f}, {b[2]:.4f}] |')

# ── Limbic vs the other six networks ────────────────────────────────────────
# Per subject, each network's scalar pools its off-diagonal row and column
# entries of I_mag; Limbic's scalar minus the mean of the other six, tested
# with a Wilcoxon signed-rank test, BH-FDR across the eight conditions.
def _network_scalar(M, n):
    others = [j for j in range(K) if j != n]
    return np.concatenate([M[:, n, others], M[:, others, n]], axis=1).mean(axis=1)

rows, pvals = [], []
for t in TASKS:
    M = mag_sub[t]
    scal = np.stack([_network_scalar(M, n) for n in range(K)], axis=1)
    diff = scal[:, LIMBIC] - np.delete(scal, LIMBIC, axis=1).mean(axis=1)
    p = wilcoxon(diff).pvalue
    r = rankdata(np.abs(diff))
    rbc = (r[diff > 0].sum() - r[diff < 0].sum()) / r.sum()
    rows.append((t, np.median(diff), rbc, np.mean(diff < 0)))
    pvals.append(p)
p_fdr = multipletests(pvals, method='fdr_bh')[1]
lines += ['', '## Limbic minus mean of other six networks (I_mag, per subject)', '',
          '| Task | median diff | rank-biserial r | frac subjects < 0 | p_FDR |', '|---|---|---|---|---|']
for (t, md, rbc, fneg), pf in zip(rows, p_fdr):
    lines.append(f'| {t} | {md:.4f} | {rbc:.3f} | {fneg:.4f} | {pf:.3g} |')

# ── Cross-task stability: magnitude vs signed skew ──────────────────────────
mag_mean = np.stack([mag_sub[t].mean(axis=0) for t in TASKS])        # (8, K, K)
skew_med = np.stack([np.median(skew_sub[t], axis=0) for t in TASKS])  # (8, K, K)
lines += ['', '## Cross-task stability (off-diagonal network pairs)', '']
# Relative variability: cross-condition SD per edge, averaged over edges,
# divided by the mean |value| over edges and conditions. A per-edge SD/|mean|
# is not used because the signed skew's per-edge mean is near zero for some
# edges, which makes that ratio blow up.
for label, A in (('I_mag (subject mean)', mag_mean), ('I_skew (subject median)', skew_med)):
    v = A[:, OFF]
    r = [np.corrcoef(v[0], v[i])[0, 1] for i in range(1, len(TASKS))]
    cv = v.std(axis=0).mean() / np.abs(v).mean()
    lines.append(f'- {label}: Pearson r vs REST1 {min(r):.2f}--{max(r):.2f}; '
                 f'mean cross-condition SD / mean |value|: {100 * cv:.1f}%')

(OUT_DIR / 'block_magnitude_sm.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

# ── 8-panel figure: subject-mean I_mag per condition, shared scale ──────────
vmax = np.nanmax(mag_mean)
fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey=True)
for ax, t, M in zip(axes.ravel(), TASKS, mag_mean):
    im = ax.imshow(M, cmap='viridis', vmin=0, vmax=vmax)
    ax.set_title(t, fontsize=8)
    ax.set_xticks(range(K), NAMES, rotation=45, ha='right', fontsize=5.5)
    ax.set_yticks(range(K), NAMES, fontsize=5.5)
for ax in axes[1]:
    ax.set_xlabel('Network B', fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel('Network A', fontsize=8)
cb = fig.colorbar(im, ax=axes, shrink=0.9)
cb.set_label(r'$I^{\mathrm{mag}}_{A,B}$ (canonical RMS magnitude)', fontsize=8)
fig.suptitle(r'$I_\infty^{(\mathrm{var})}$ canonical between-block magnitude — subject mean', fontsize=10)
for ext in ('pdf', 'png'):
    fig.savefig(OUT_DIR / f'block_magnitude_sm.{ext}', dpi=150, bbox_inches='tight')
