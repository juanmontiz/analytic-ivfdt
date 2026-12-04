"""Supplementary Figure 4: symmetrised-coupling null model for the antisymmetric part, HCP (left)
and wake/sleep (right).

Null: each subject's fitted C_eff is symmetrised, synthetic data are simulated from
it, and the synthetic data are refitted with the unmodified pipeline, one null
subject per real subject. Any antisymmetric part of the null fit is estimation noise.

  a,b  rho_brk = I_skew/(I_skew + I_sym) of real fits and of null refits (log scale)
  c,e  paired, conservative comparison: null skew over (null skew + the same subject's
       REAL sym), i.e. denominator-matched, against that subject's real rho_brk
       (c HCP, e W/N3)
  d    AUC = P(real > null), raw (filled) and denominator-matched (open), per condition
  f-h  common mode (all subjects; pc1/brain_pc1_vs_rho.py, no refit): f HCP rho_brk vs
       PC1 variance share of the 62-parcel correlation matrix (subjects, condition
       medians, pooled OLS); g change of rho_brk from REST1 per task, raw (filled) and at
       equal PC1 share (open: d_rho - b_t d_PC1, b_t within-subject change-vs-change
       slope); h W and N3 rho_brk vs PC1 share

rho_brk is a monotone function of the ratio I_skew/I_sym used in the null reports, so
p-values and AUCs are identical.  Statistics are written to null_table.csv and
null_table_rows.tex.

Data (already computed, nothing refitted):
  HCP 06_null_distribution/3_null_distribution/output/null_100/null_vs_real_<c>_FULL_Tau_[3]_nullnstarts_[10]_arrays.npz
  WS  06_null_distribution/3_null_distribution/output/null_vs_real_<c>_FULL_Tau_[1]_nullnstarts_[10]_arrays.npz
Usage: python3 make_figSM4.py [out_stem]  -> Figure_SM_4_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      MMFigure, box, despine, plt, violin)

HERE = Path(__file__).resolve().parent
NULL_DIR = '06_null_distribution/3_null_distribution/output'
FIG_H = 146.0
ROW_F, H_F = 104.0, 30.0
PC1_CSV = HERE / 'pc1' / 'brain_pc1_vs_rho_subjects.csv'
LABEL_OFF = {'REST1': (-18, 5), 'LANGUAGE': (-3, 7), 'RELATIONAL': (8, -8), 'WM': (-14, -8),
             'EMOTION': (10, 9), 'SOCIAL': (18, 4), 'GAMBLING': (19, -1), 'MOTOR': (15, -7)}
X0, U, GAP = 17.0, 14.2, 13.0
XW = X0 + 8 * U + GAP
ROW_A, H_A = 8.0, 30.0
ROW_C, H_C = 50.0, 38.0
NULL_C = '0.72'
YLIM = (4e-4, 4e-2)


def load():
    d = {}
    for root, tau, sub, conds in [(HCP_DIR, 3, 'null_100/', HCP_TASKS), (WS_DIR, 1, '', WS_STATES)]:
        for c in conds:
            z = np.load(root / NULL_DIR / f'{sub}null_vs_real_{c}_FULL_Tau_[{tau}]_nullnstarts_[10]_arrays.npz')
            assert np.allclose(z['real_ratios'], z['real_skew'] / z['real_sym'])
            assert np.allclose(z['null_ratios_dmatched'], z['null_skew'] / z['real_sym'])
            real = z['real_skew'] / (z['real_skew'] + z['real_sym'])
            null = z['null_skew'] / (z['null_skew'] + z['null_sym'])
            dm = z['null_skew'] / (z['null_skew'] + z['real_sym'])
            row = dict(condition=c, n=len(real), real_median=np.median(real),
                       null_median=np.median(null), sym_ratio=np.median(z['null_sym'] / z['real_sym']),
                       paired=np.mean(dm < real))
            for tag, x in [('raw', null), ('dm', dm)]:
                u = mannwhitneyu(real, x, alternative='greater')
                row[f'{tag}_p'] = u.pvalue
                row[f'{tag}_auc'] = u.statistic / (len(real) * len(x))
            d[c] = dict(real=real, null=null, dm=dm, stats=row)
    return d


def dist_panel(ax, d, conds, small):
    for j, t in enumerate(conds):
        for v, off, face in [(d[t]['null'], -0.2, NULL_C), (d[t]['real'], 0.2, COLORS[t])]:
            (box if small else violin)(ax, j + off, np.log10(v), face)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(np.log10(YLIM[0]), np.log10(YLIM[1]))
    ax.set_yticks([-3, -2], ['10$^{-3}$', '10$^{-2}$'])
    ax.set_yticks(np.log10(np.r_[np.arange(5, 10) * 1e-4, np.arange(2, 10) * 1e-3,
                                 np.arange(2, 5) * 1e-2]), minor=True)
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.tick_params(axis='x', length=0)
    despine(ax)


def paired_panel(ax, d, conds, size):
    lo, hi = 3e-4, 4e-2
    ax.plot([lo, hi], [lo, hi], color='0.5', lw=0.5, zorder=0)
    for t in conds:
        ax.scatter(d[t]['real'], d[t]['dm'], s=size, color=COLORS[t], lw=0, alpha=0.8,
                   zorder=2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    despine(ax)


def pc1_rows(F, wh, ww):
    """f-h: rho_brk and the common mode (PC1 variance share), all subjects."""
    p = pd.read_csv(PC1_CSV)
    h, w = p[p.dataset == 'HCP'], p[p.dataset == 'WS']
    F.text(X0, ROW_F - 7.5, 'Common mode (all subjects)', fontsize=6.5, fontweight='bold')
    # f
    wf = 46.0
    ax = F.axes(X0, ROW_F, wf, H_F)
    for c in HCP_TASKS:
        g = h[h.cond == c]
        ax.scatter(g.pc1, g.rho, s=0.4, color=COLORS[c], alpha=0.3, lw=0, rasterized=True)
    for c in HCP_TASKS:
        g = h[h.cond == c]
        ax.scatter(g.pc1.median(), g.rho.median(), s=16, color=COLORS[c], edgecolor='black',
                   lw=0.5, zorder=5)
        ax.annotate(HCP_SHORT[c], (g.pc1.median(), g.rho.median()), xytext=LABEL_OFF[c],
                    textcoords='offset points', fontsize=4.5, zorder=6,
                    arrowprops=dict(arrowstyle='-', lw=0.3, color='0.3', shrinkA=0, shrinkB=1.5))
    b1, b0 = np.polyfit(h.pc1, h.rho, 1)
    xs = np.linspace(h.pc1.quantile(0.005), h.pc1.quantile(0.995), 50)
    ax.plot(xs, b0 + b1 * xs, color='black', lw=0.6, ls=(0, (3, 1.5)))
    ax.set_ylim(0, 0.02)
    ax.set_yticks([0, 0.01, 0.02], ['0', '0.01', '0.02'])
    ax.set_xlabel('PC1 share', labelpad=1)
    ax.set_ylabel('ρ$_{brk}$', labelpad=2)
    despine(ax)
    F.letter(1.0, ROW_F - 1, 'f')
    # g
    xg = X0 + wf + 16
    wg = wh - wf - 16
    ax = F.axes(xg, ROW_F, wg, H_F)
    r = h[h.cond == 'REST1'].set_index('subject')
    tasks = HCP_TASKS[1:]
    for j, t in enumerate(tasks):
        g = h[h.cond == t].set_index('subject').loc[r.index]
        dp = (g.pc1 - r.pc1).to_numpy()
        dr = (g.rho - r.rho).to_numpy()
        bt = np.polyfit(dp, dr, 1)[0]
        violin(ax, j - 0.2, dr, COLORS[t], width=0.17)
        violin(ax, j + 0.2, dr - bt * dp, 'white', edge=COLORS[t], width=0.17)
    ax.axhline(0, color='0.4', lw=0.5, ls=(0, (2, 1.2)), zorder=0)
    ax.set_xlim(-0.6, len(tasks) - 0.4)
    ax.set_ylim(-0.012, 0.012)
    ax.set_yticks([-0.01, 0, 0.01], ['−0.01', '0', '0.01'])
    ax.set_xticks(range(len(tasks)), [HCP_SHORT[t] for t in tasks])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Δρ$_{brk}$ (task − REST1)', labelpad=2)
    despine(ax)
    F.letter(xg - 12, ROW_F - 1, 'g')
    lax = F.axes(xg, ROW_F + H_F + 5.5, wg, 3)
    lax.axis('off')
    grey = (0.55, 0.55, 0.55, 1)
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=grey, ec='black', lw=0.4),
                plt.Rectangle((0, 0), 1, 1, fc='white', ec=grey, lw=0.8)],
               ['raw (Fig. 2)', 'at equal PC1 share'], loc='center left', ncol=2,
               handlelength=1.2, columnspacing=1.6, borderaxespad=0)
    # h
    ax = F.axes(XW, ROW_F, ww, H_F)
    for c in WS_STATES:
        g = w[w.cond == c]
        ax.scatter(g.pc1, g.rho, s=6, color=COLORS[c], edgecolor='black', lw=0.3)
        ax.scatter(g.pc1.median(), g.rho.median(), s=22, color=COLORS[c], edgecolor='black',
                   lw=0.7, marker='D', zorder=5)
    ax.set_ylim(0, 0.026)
    ax.set_yticks([0, 0.01, 0.02], ['0', '0.01', '0.02'])
    ax.set_xlabel('PC1 share', labelpad=1)
    despine(ax)
    F.letter(XW - 9, ROW_F - 1, 'h')


def main(out_stem=None):
    d = load()
    F = MMFigure(FIG_H)
    wh, ww = 8 * U, 2 * U
    F.text(X0, 0.5, 'HCP (100 subjects per condition)', fontsize=6.5, fontweight='bold')
    F.text(XW, 0.5, 'Wake/sleep (15 + 15)', fontsize=6.5, fontweight='bold')

    ax = F.axes(X0, ROW_A, wh, H_A)
    dist_panel(ax, d, HCP_TASKS, small=False)
    ax.set_ylabel('ρ$_{brk}$', labelpad=2)
    ax = F.axes(XW, ROW_A, ww, H_A)
    dist_panel(ax, d, WS_STATES, small=True)
    ax.set_yticklabels([])
    F.letter(1.0, ROW_A - 1, 'a')
    F.letter(XW - 9, ROW_A - 1, 'b')
    lax = F.axes(X0, ROW_A + H_A + 4.5, 160, 4)
    lax.axis('off')
    grey = (0.55, 0.55, 0.55, 1)
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=NULL_C, ec='black', lw=0.4),
                plt.Rectangle((0, 0), 1, 1, fc=grey, ec='black', lw=0.4)],
               ['null: symmetrised coupling, resimulated and refitted',
                'real data (condition colour)'], loc='center left', ncol=2,
               handlelength=1.6, columnspacing=1.8, borderaxespad=0)

    # c paired HCP, d AUC per condition, e paired W/N3
    sq = H_C
    ax = F.axes(X0, ROW_C, sq, sq)
    paired_panel(ax, d, HCP_TASKS, 1.6)
    ax.set_xlabel('ρ$_{brk}$, real', labelpad=1)
    ax.set_ylabel('null, denominator-matched', labelpad=1)
    F.letter(1.0, ROW_C - 1, 'c')

    xe, we = X0 + sq + 17, wh - sq - 17
    ax = F.axes(xe, ROW_C, we, sq * 0.78)
    conds = HCP_TASKS + WS_STATES
    xs = np.r_[np.arange(8), np.arange(8, 10) + 0.6]
    for x, t in zip(xs, conds):
        s = d[t]['stats']
        ax.scatter(x, s['raw_auc'], s=12, color=COLORS[t], edgecolor='black', lw=0.4, zorder=3)
        ax.scatter(x, s['dm_auc'], s=12, facecolor='white', edgecolor=COLORS[t], lw=0.9,
                   zorder=3)
    ax.axhline(0.5, color='0.5', lw=0.5, ls=(0, (2, 1.2)))
    ax.axvline(7.8, color='0.8', lw=0.5)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_xticks(xs, [HCP_SHORT.get(c, c) for c in conds], rotation=45, ha='right',
                  rotation_mode='anchor')
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('AUC, P(real > null)', labelpad=2)
    despine(ax)
    F.letter(xe - 12, ROW_C - 1, 'd')
    lax = F.axes(xe, ROW_C + sq * 0.78 + 9.5, we, 4)
    lax.axis('off')
    lax.legend([plt.Line2D([], [], ls='', marker='o', mfc=grey, mec='black', mew=0.4, ms=3.2),
                plt.Line2D([], [], ls='', marker='o', mfc='white', mec=grey, mew=0.9, ms=3.2)],
               ['raw', 'denominator-matched'], loc='center left', ncol=2, handlelength=1,
               columnspacing=1.6, borderaxespad=0)

    ax = F.axes(XW, ROW_C, ww, ww)
    paired_panel(ax, d, WS_STATES, 6)
    ax.set_xlabel('ρ$_{brk}$, real', labelpad=1)
    F.letter(XW - 9, ROW_C - 1, 'e')

    pc1_rows(F, wh, ww)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_4_A4'
    F.save(out)
    print('saved', out)

    tab = pd.DataFrame([d[c]['stats'] for c in conds])
    tab.to_csv(HERE / 'null_table.csv', index=False)
    def sci(p):
        if p >= 1e-3:
            return f'${p:.3f}$'
        m, e = f'{p:.1e}'.split('e')
        return f'${m}\\times10^{{{int(e)}}}$'

    with open(HERE / 'null_table_rows.tex', 'w') as f:
        for _, r in tab.iterrows():
            f.write(f"{r.condition} & {r.n} & {r.real_median:.4f} & {r.null_median:.4f} & "
                    f"{sci(r.raw_p)} & {r.raw_auc:.2f} & {sci(r.dm_p)} & {r.dm_auc:.2f} & "
                    f"{100 * r.paired:.0f}\\% & {r.sym_ratio:.2f} \\\\\n")
        f.write('\\hline\n')
    print(tab.round(4).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
