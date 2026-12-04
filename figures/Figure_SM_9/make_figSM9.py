"""Supplementary Figure 9: parcel-level consistency of the significant block flux, HCP (left) and
wake/sleep (right).

For every Yeo7 network pair whose block flux is significant (sign-flip test, p < 0.05),
the same sign-flip test is repeated on each of its parcel pairs (07a_J_flux_parcel_
consistency).
  a,b  all parcel pairs of the significant blocks, pooled: fraction significant (raw
       p < 0.05) with the block's sign (filled) and against it (open), divided by the
       chance level 0.025 (log axis; line: chance)
  c,d  sign agreement of each significant block pair: fraction of its parcel pairs whose
       median flux has the block's sign (chance 0.5)
  e,f  fraction of the block's parcel pairs NOT significant against it, 1 - raw_sig_opp
       (chance 0.975)
  c-f: swarm of block pairs (dot area ~ number of parcel pairs), large dot = median,
       black bar = interquartile range.

Data (already computed): {HCP,WS} 07a_J_flux_parcel_consistency/output/*/
  IVFDT_*_J_flux_parcel_block_homogeneity.csv
Usage: python3 make_figSM9.py [out_stem]  -> Figure_SM_9_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      MMFigure, despine, plt)

HERE = Path(__file__).resolve().parent
CSV = {'hcp': HCP_DIR / '07a_J_flux_parcel_consistency/output/Ceff1_Tau3_subject_var/'
                        'IVFDT_HCP_J_flux_parcel_block_homogeneity.csv',
       'ws': WS_DIR / '07a_J_flux_parcel_consistency/output/Ceff1_Tau1_subject_var/'
                      'IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.csv'}
FIG_H = 112.0
X0, U, GAP = 17.0, 14.2, 13.0
XW = X0 + 8 * U + GAP
ROW_A, H_A = 8.0, 24.0
ROW_C, ROW_E, H = 46.0, 80.0, 24.0
CHANCE = 0.025


def xticks(ax, conds):
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.tick_params(axis='x', length=0)
    despine(ax)


def swarm_x(v, width=0.36, step=0.06, binw=0.025):
    """Beeswarm offsets: values within one bin are spread sideways, centred."""
    x = np.zeros(len(v))
    bins = np.floor(np.asarray(v) / binw)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        k = len(idx)
        off = (np.arange(k) - (k - 1) / 2) * step
        x[idx] = np.clip(off, -width / 2, width / 2)
    return x


def enrichment(ax, df, conds):
    for j, c in enumerate(conds):
        g = df[df.task == c]
        n = g.n_parcel_pairs
        same = (g.raw_sig_same * n).sum() / n.sum() / CHANCE
        opp = max((g.raw_sig_opp * n).sum() / n.sum(), 1e-3) / CHANCE
        ax.bar(j - 0.17, same, width=0.32, color=COLORS[c], lw=0, log=True)
        ax.bar(j + 0.17, opp, width=0.32, facecolor='white', edgecolor=COLORS[c], lw=0.8,
               log=True)
    ax.axhline(1, color='0.4', lw=0.6, ls=(0, (2, 1.2)))
    ax.set_ylim(0.3, 60)
    ax.set_yticks([1, 10], ['1', '10'])
    xticks(ax, conds)


def point_range(ax, df, conds, col, ref):
    for j, c in enumerate(conds):
        g = df[df.task == c]
        v = g[col].to_numpy()
        ax.scatter(j + swarm_x(v), v, s=2 + 0.05 * g.n_parcel_pairs, color=COLORS[c],
                   edgecolor='0.2', lw=0.25, alpha=0.85, zorder=2)
        q1, m, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(j + 0.3, q1, q3, color='black', lw=1.0, zorder=3)
        ax.scatter(j + 0.3, m, s=16, color=COLORS[c], edgecolor='black', lw=0.6, zorder=4)
    ax.axhline(ref, color='0.4', lw=0.6, ls=(0, (2, 1.2)), zorder=1)
    ax.set_ylim(0.2, 1.03)
    xticks(ax, conds)


def main(out_stem=None):
    d = {k: pd.read_csv(p) for k, p in CSV.items()}
    for df in d.values():
        df['not_opp'] = 1 - df.raw_sig_opp
    F = MMFigure(FIG_H)
    wh, ww = 8 * U, 2 * U
    F.text(X0, 0.5, 'HCP (968 subjects)', fontsize=6.5, fontweight='bold')
    F.text(XW, 0.5, 'Wake/sleep (15 + 15)', fontsize=6.5, fontweight='bold')
    for (x0, w, key, conds, left) in [(X0, wh, 'hcp', HCP_TASKS, True),
                                      (XW, ww, 'ws', WS_STATES, False)]:
        ax = F.axes(x0, ROW_A, w, H_A)
        enrichment(ax, d[key], conds)
        rows = [(ax, ROW_A, 'significant / chance', 1, 'chance', 'ab')]
        for y, col, ref, lab, lets in [(ROW_C, 'sign_agree', 0.5, 'sign agreement', 'cd'),
                                       (ROW_E, 'not_opp', 0.975, 'not significant\nagainst the block', 'ef')]:
            a2 = F.axes(x0, y, w, H)
            point_range(a2, d[key], conds, col, ref)
            rows.append((a2, y, lab, ref, f'chance {ref:g}', lets))
        for a2, y, lab, ref, txt, lets in rows:
            if left:
                a2.set_ylabel(lab, labelpad=2)
                F.letter(1.0, y - 1, lets[0])
            else:
                a2.set_yticklabels([])
                F.letter(XW - 9, y - 1, lets[1])
    g = (0.55, 0.55, 0.55)
    lax = F.axes(X0, ROW_A + H_A + 4.5, 170, 4)
    lax.axis('off')
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=g, lw=0),
                plt.Rectangle((0, 0), 1, 1, fc='white', ec=g, lw=0.8)],
               ['parcel pairs significant with the block direction', 'significant against it'],
               loc='center left', ncol=2, handlelength=1.4, columnspacing=1.8, borderaxespad=0)
    lax = F.axes(X0, ROW_E + H + 4.5, 170, 4)
    lax.axis('off')
    lax.legend([plt.Line2D([], [], ls='', marker='o', mfc=g, mec='0.2', mew=0.25, ms=3),
                plt.Line2D([], [], ls='', marker='o', mfc=g, mec='black', mew=0.6, ms=4.2),
                plt.Line2D([], [], color='black', lw=1.0),
                plt.Line2D([], [], color='0.4', lw=0.6, ls=(0, (2, 1.2)))],
               ['significant block pair (area ~ parcel pairs)', 'median', 'interquartile range',
                'chance (a,b: 1; c,d: 0.5; e,f: 0.975)'],
               loc='center left', ncol=4, handlelength=1.4, columnspacing=1.8, borderaxespad=0)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_9_A4'
    F.save(out)
    print('saved', out)
    rows = []
    for key, conds in [('hcp', HCP_TASKS), ('ws', WS_STATES)]:
        for c in conds:
            g = d[key][d[key].task == c]
            n = g.n_parcel_pairs
            rows.append(dict(condition=c, n_sig_blocks=len(g),
                             pooled_same=(g.raw_sig_same * n).sum() / n.sum(),
                             pooled_opp=(g.raw_sig_opp * n).sum() / n.sum(),
                             sign_agree_median=g.sign_agree.median(),
                             not_opp_median=g.not_opp.median(),
                             fdr_same_median=g.fdr_sig_same.median()))
    t = pd.DataFrame(rows)
    t['enrich_same'] = t.pooled_same / CHANCE
    t['enrich_opp'] = t.pooled_opp / CHANCE
    t.to_csv(HERE / 'parcel_consistency_summary.csv', index=False)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
