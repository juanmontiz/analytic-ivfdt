"""Supplementary Table 3: the five network pairs with the largest |median J_tilde| among
those significant in the sign-flip permutation test (p < 0.05), per condition.

Same selection as the "Top 5 significant pairs per task" table of each
07_J_flux_report.md, recomputed from J_flux_results.npz (direction: J[A, B] > 0 means
A -> B).  Writes top_pairs.csv and top_pairs_rows.tex.
Usage: python3 top_pairs.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import HCP_DIR, HCP_TASKS, WS_DIR, WS_STATES  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = {'hcp': HCP_DIR / '07_J_flux/output/Ceff1_Tau3_subject_var/J_flux_results.npz',
       'ws': WS_DIR / '07_J_flux/output/Ceff1_Tau1_subject_var/J_flux_results.npz'}
SHORT = {'Vis': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA', 'SalVentAttn': 'SVA',
         'Limbic': 'Lim', 'Cont': 'Cont', 'Default': 'Def'}
LONG = {'REST1': 'REST1', 'LANGUAGE': 'Language', 'RELATIONAL': 'Relational',
        'WM': 'Working memory', 'EMOTION': 'Emotion', 'GAMBLING': 'Gambling',
        'MOTOR': 'Motor', 'SOCIAL': 'Social', 'W': 'W', 'N3': 'N3'}
ALPHA, TOP = 0.05, 5

rows = []
for ds, conds in [('hcp', HCP_TASKS), ('ws', WS_STATES)]:
    z = np.load(SRC[ds])
    names = [str(n) for n in z['rsn_names']]
    tasks = list(z['tasks'])
    for c in conds:
        J, P = z['J_tilde_median'][tasks.index(c)], z['J_tilde_pvalue'][tasks.index(c)]
        cand = []
        for i in range(7):
            for j in range(i + 1, 7):
                if P[i, j] < ALPHA:
                    src, tgt = (i, j) if J[i, j] > 0 else (j, i)
                    cand.append((abs(J[i, j]), names[src], names[tgt], P[i, j]))
        cand.sort(reverse=True)
        n_sig = len(cand)
        for k, (a, s, t, p) in enumerate(cand[:TOP], 1):
            rows.append(dict(condition=c, rank=k, source=s, target=t, abs_median=a, p=p,
                             n_sig=n_sig))
df = pd.DataFrame(rows)
df.to_csv(HERE / 'top_pairs.csv', index=False)


def fmt_p(p):
    if p < 1.01e-4:                       # permutation floor 1/(10^4 + 1)
        return r'$10^{-4}$ (floor)'
    return f'{p:.4f}' if p >= 1e-3 else f'{p:.1e}'


with open(HERE / 'top_pairs_rows.tex', 'w') as f:
    for c in HCP_TASKS + WS_STATES:
        g = df[df.condition == c]
        edges = ', '.join(f'{SHORT[r.source]}$\\to${SHORT[r.target]} ({1e3 * r.abs_median:.1f})'
                          for r in g.itertuples())
        ps = g.p.to_numpy()
        prng = fmt_p(ps.min()) if ps.min() == ps.max() else f'{fmt_p(ps.min())}--{fmt_p(ps.max())}'
        f.write(f'{LONG[c]} & {int(g.n_sig.iloc[0])} & {edges} & {prng} \\\\\n')
    f.write('\\hline\n')
print(df.to_string(index=False))
