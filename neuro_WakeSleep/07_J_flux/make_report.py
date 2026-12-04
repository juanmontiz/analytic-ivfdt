"""Stage 07 report, built from output/<config>/J_flux_results.npz.

Run automatically by the last cell of 07_J_flux.ipynb, or by hand:
    python 07_J_flux/make_report.py
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import pandas as pd

from fdt.config import FIT_TAU
from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'

d = np.load(OUT_DIR / 'J_flux_results.npz', allow_pickle=True)
tasks, names = list(d['tasks']), list(d['rsn_names'])
alpha, top_k = float(d['sig_alpha']), int(d['top_k'])
K = len(names)
iu = np.triu_indices(K, 1)

summary, top_rows, edge_tables = [], [], {}
for k, t in enumerate(tasks):
    m, p, I = d['J_tilde_median'][k], d['J_tilde_pvalue'][k], d['I_skew_median'][k]
    ff = d['flip_frac'][k]
    sig = p[iu] < alpha
    flips = np.sign(m[iu]) != np.sign(I[iu])
    summary.append({'task': t, 'stable / total subjects': f"{d['n_stable'][k]}/{d['n_total'][k]}",
                    f'significant pairs (p<{alpha:g}, of {len(iu[0])})': int(sig.sum()),
                    'parcel sign-flip vs I_skew, mean': np.nanmean(ff),
                    'parcel sign-flip, median': np.nanmedian(ff),
                    'parcel sign-flip, max': np.nanmax(ff),
                    f'block sign flips vs I_skew (of {len(iu[0])} pairs)': int(flips.sum())})
    # each unordered pair once, oriented source -> target by the sign of the median
    edges = []
    for a, b in zip(*iu):
        src, dst = (a, b) if m[a, b] >= 0 else (b, a)
        edges.append({'source': names[src], 'target': names[dst], '|median J|': abs(m[a, b]), 'p': p[a, b]})
    e = pd.DataFrame(edges).sort_values('|median J|', ascending=False)
    edge_tables[t] = e
    for r, row in enumerate(e[e['p'] < alpha].head(top_k).itertuples(), start=1):
        top_rows.append({'task': t, 'rank': r, 'edge': f'{row.source} -> {row.target}',
                         '|median J|': row._3, 'p': row.p})

rep = Report('07_J_flux', OUT_DIR, title='Directed between-network flux (z-scored current)',
             config={'permutations': int(d['n_perm']), 'alpha': alpha})
rep.text(f'Block flux J_(A->B): per-subject YEO7 block reduction of the z-scored stationary current, '
         f'median over subjects; per-pair sign-flip permutation test. Each of the {len(iu[0])} unordered '
         f'network pairs is counted once (the ordered pair and its mirror carry the same test).')
rep.section('Per task')
rep.table(pd.DataFrame(summary).set_index('task'), floatfmt='.3f')
rep.section(f'Top {top_k} significant pairs per task, by |median|')
rep.table(pd.DataFrame(top_rows).set_index(['task', 'rank']), floatfmt='.3g')
rep.section('All pairs per task')
for t in tasks:
    rep.section(t, level=3)
    rep.table(edge_tables[t], floatfmt='.3g', index=False)
rep.section('Figures')
for stem, cap in [('IVFDT_WakeSleep_J_flux_heatmap_all_tasks', 'Block flux, shared colour scale'),
                  ('IVFDT_WakeSleep_J_flux_heatmap_all_tasks_ownscale', 'Block flux, per-task colour scale'),
                  ('IVFDT_WakeSleep_J_flux_chord_median_all_tasks', 'Block flux as arrow graphs (edges below MIN_PERCENT % of max hidden)')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
for t in tasks:
    if (OUT_DIR / f'IVFDT_WakeSleep_J_flux_vs_Iskew_signflip_{t}.png').exists():
        rep.figure(f'IVFDT_WakeSleep_J_flux_vs_Iskew_signflip_{t}.png', f'{t}: J_tilde vs I_skew block medians')
rep.write()
