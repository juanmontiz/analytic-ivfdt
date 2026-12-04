"""Supplementary Figure 1: stationarity of the BOLD series, HCP (left) and wake/sleep (right).

  a,b  unit-root / KPSS scores per condition (parcel scores averaged over subjects
       and parcels) and fraction of parcel series declared stationary (consensus:
       >= 2 of ADF, ERS, PP at alpha = 0.05; KPSS shown for reference)
  c,d  convergence exponent beta of the sample covariances C(0) and C(tau) per
       subject (beta ~ 1: fluctuations average out as for a stationary series),
       with the 5th percentile of a stationary synthetic reference
  e,f  group split-half reliability: r between the group-average C of the first
       and second halves of the runs, raw and burst-censored, against the spread
       expected from resampling subjects (random half-groups, 5-95 %)

Data (already computed, nothing refitted):
  {HCP,WS}/01_stationarity_checks/Results_Stationarity/stationarity_notebook_summary.csv
  HCP .../secondary_tests/Results/covariance_stability_per_subject.csv
  WS  .../secondary_tests/Results/convergence_per_subject.csv
  {HCP,WS} .../secondary_tests/Results/group_reliability.csv

Usage: python3 make_figSM1.py [out_stem]  -> Figure_SM_1_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      BURST_FRAC, MMFigure, box, despine, minmax_colorbar, plt, violin)

HERE = Path(__file__).resolve().parent
ST = '01_stationarity_checks'
FIG_H = 112.0

# ── layout (mm) ───────────────────────────────────────────────────────────────
X0 = 17.0                      # left edge of the HCP panels (row labels to the left)
U = 14.2                       # width per condition
GAP = 13.0                     # between the HCP and wake/sleep columns
XW = X0 + 8 * U + GAP          # left edge of the wake/sleep panels
ROW_A, H_A = 9.0, 24.0         # heat maps
ROW_C, H_C = 43.0, 24.0        # beta
ROW_E, H_E = 82.0, 18.0        # group split-half

TESTS = [('mean_adf_score', 'ADF'), ('mean_pp_score', 'PP'), ('mean_ers_score', 'ERS'),
         ('mean_stationarity_score', 'consensus'),
         ('frac_consensus_stationary', 'stationary'),
         ('mean_kpss_score', 'KPSS (ref.)')]
CMAP = plt.get_cmap('RdYlGn')


def load():
    d = {}
    for name, root, conds in [('hcp', HCP_DIR, HCP_TASKS), ('ws', WS_DIR, WS_STATES)]:
        s = pd.read_csv(root / ST / 'Results_Stationarity' / 'stationarity_notebook_summary.csv')
        s = s.groupby('task')[[c for c, _ in TESTS]].mean()        # mean over parcels
        d[name + '_unit'] = s.loc[conds, [c for c, _ in TESTS]].to_numpy().T
        d[name + '_grp'] = pd.read_csv(root / ST / 'secondary_tests' / 'Results' /
                                       'group_reliability.csv')
    # beta per subject; stationary 5th percentile per task (HCP: one T per task) or
    # per subject (W/N3: T differs; median over subjects shown), for C(0) and C(tau)
    h = pd.read_csv(HCP_DIR / ST / 'secondary_tests' / 'Results' /
                    'covariance_stability_per_subject.csv')
    ref = pd.read_csv(HCP_DIR / ST / 'secondary_tests' / 'Results' /
                      'beta_stationary_reference.csv').set_index('task')
    d['hcp_beta'], d['hcp_q05'], d['hcp_slow'] = {}, {}, {}
    for t in HCP_TASKS:
        g = h[h.task == t]
        d['hcp_beta'][t] = (g.beta_C0.dropna().to_numpy(), g.beta_Ctau.dropna().to_numpy())
        d['hcp_q05'][t] = tuple(ref.loc[t, ['beta_C0_stationary_q05',
                                            'beta_Ctau_stationary_q05']])
        d['hcp_slow'][t] = (100 * g.slow_C0.mean(), 100 * g.slow_Ctau.mean())
    w = pd.read_csv(WS_DIR / ST / 'secondary_tests' / 'Results' / 'convergence_per_subject.csv')
    d['ws_beta'], d['ws_q05'], d['ws_slow'] = {}, {}, {}
    for t in WS_STATES:
        g = w[w.task == t]
        d['ws_beta'][t] = (g.beta_C0.to_numpy(), g.beta_Ctau.to_numpy())
        d.setdefault('ws_bursty', {})[t] = (g.n_burst_frames / g['T']).to_numpy() > BURST_FRAC
        d['ws_q05'][t] = (g.beta_C0_stationary_q05.median(),
                          g.beta_Ctau_stationary_q05.median())
        d['ws_slow'][t] = (100 * g.slow_convergence_C0.mean(),
                           100 * g.slow_convergence_Ctau.mean())
    return d


def heat(fig, ax, m, conds, labels=True):
    show = np.vstack([m[:5], np.full((1, m.shape[1]), np.nan), m[5:]])   # gap above KPSS
    im = ax.imshow(show, cmap=CMAP, vmin=0, vmax=1, aspect='auto', interpolation='none')
    for i in range(show.shape[0]):
        for j in range(show.shape[1]):
            v = show[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5,
                        color='white' if v > 0.85 or v < 0.2 else 'black')
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=1.5)
    rows = [lab for _, lab in TESTS]
    ax.set_yticks([0, 1, 2, 3, 4, 6], rows if labels else [])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(4.5, color='white', lw=2)   # separate KPSS reference row
    return im


def beta_panel(ax, beta, q05, slow, conds, small=False, bursty=None):
    for j, t in enumerate(conds):
        col = COLORS[t]
        for k, (b, off) in enumerate(zip(beta[t], (-0.2, 0.2))):
            face = col if k == 0 else (*col[:3], 0.35)
            if small:
                box(ax, j + off, b, face, highlight=bursty[t] if bursty else None)
            else:
                violin(ax, j + off, b, face)
            ax.hlines(q05[t][k], j + off - 0.19, j + off + 0.19, colors='black', lw=0.6,
                      ls=(0, (2, 1.2)), zorder=4)
        ax.text(j, 1.0, f'{slow[t][0]:.0f}%', ha='center', va='bottom', fontsize=5,
                color='0.25', transform=ax.get_xaxis_transform())
    ax.axhline(1, color='0.6', lw=0.4, zorder=0)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.tick_params(axis='x', length=0)
    despine(ax)


def grp_panel(ax, g, conds, ylim):
    for j, t in enumerate(conds):
        r = g[g.task == t].set_index(['data', 'stat'])
        lo, med, hi = r.loc[('raw', 'C0'), ['r_subgroups_q05', 'r_subgroups_median',
                                             'r_subgroups_q95']]
        # band: 5-95 % of random subject halves; bar: median (stays visible when the
        # band is narrower than a line, as in HCP with 484 subjects per half)
        ax.add_patch(plt.Rectangle((j - 0.32, lo), 0.64, hi - lo, color='0.8', lw=0,
                                   zorder=1))
        ax.hlines(med, j - 0.32, j + 0.32, colors='0.45', lw=1.6, zorder=1.5)
        for (data, stat), off, mk in [(('raw', 'C0'), -0.22, 'o'), (('raw', 'Ctau'), 0.12, '^'),
                                      (('censored', 'C0'), -0.10, 'o'),
                                      (('censored', 'Ctau'), 0.24, '^')]:
            v = r.loc[(data, stat), 'r_group_half1_vs_half2']
            filled = data == 'raw'
            ax.scatter(j + off + (0 if filled else 0.0), v, s=9 if filled else 11, marker=mk,
                       facecolor=COLORS[t] if filled else 'none',
                       edgecolor='black' if filled else COLORS[t], lw=0.4 if filled else 0.7,
                       zorder=3 if filled else 2)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', color='0.9', lw=0.4, zorder=0)
    despine(ax)


def main(out_stem=None):
    d = load()
    F = MMFigure(FIG_H)
    wh, ww = 8 * U, 2 * U

    # column headers
    F.text(X0, 1.0, 'HCP (968 subjects)', fontsize=6.5,
           fontweight='bold')
    F.text(XW, 1.0, 'Wake/sleep (15 + 15)', fontsize=6.5,
           fontweight='bold')

    # a, b unit-root scores
    ax = F.axes(X0, ROW_A, wh, H_A)
    im = heat(F.fig, ax, d['hcp_unit'], HCP_TASKS)
    ax = F.axes(XW, ROW_A, ww, H_A)
    heat(F.fig, ax, d['ws_unit'], WS_STATES, labels=False)
    cax = F.axes(XW + ww + 3, ROW_A + 2, 1.8, H_A - 4)
    minmax_colorbar(F.fig, cax, im, 0, 1, label='score')
    F.letter(1.0, ROW_A - 2, 'a')
    F.letter(XW - 9, ROW_A - 2, 'b')

    # c, d convergence exponent
    ax = F.axes(X0, ROW_C, wh, H_C)
    beta_panel(ax, d['hcp_beta'], d['hcp_q05'], d['hcp_slow'], HCP_TASKS)
    ax.set_ylabel('convergence exponent β', labelpad=2)
    ax = F.axes(XW, ROW_C, ww, H_C)
    beta_panel(ax, d['ws_beta'], d['ws_q05'], d['ws_slow'], WS_STATES, small=True,
               bursty=d['ws_bursty'])
    ax.set_yticklabels([])
    F.letter(1.0, ROW_C - 2, 'c')
    F.letter(XW - 9, ROW_C - 2, 'd')
    # legend block under c, d
    lax = F.axes(X0, ROW_C + H_C + 4.5, 160, 4)
    lax.axis('off')
    grey = (0.55, 0.55, 0.55, 1)
    h = [plt.Rectangle((0, 0), 1, 1, fc=grey, ec='black', lw=0.4),
         plt.Rectangle((0, 0), 1, 1, fc=(*grey[:3], 0.35), ec='black', lw=0.4),
         plt.Line2D([], [], color='black', lw=0.6, ls=(0, (2, 1.2))),
         plt.Line2D([], [], color='0.6', lw=0.4)]
    h.append(plt.Line2D([], [], ls='', marker=''))
    h.append(plt.Line2D([], [], ls='', marker='o', mfc='none', mec='black', mew=0.5, ms=3.2))
    lax.legend(h, ['C(0)', 'C(τ)', 'stationary ref., 5th pct.',
                   'β = 1', '%: slow C(0) convergence',
                   f'W/N3: jumps in > {BURST_FRAC:.0%} of frames'], loc='center left',
               ncol=6, handlelength=1.6, columnspacing=1.6, borderaxespad=0)

    # e, f group split-half
    ylim = (0.7, 1.01)
    ax = F.axes(X0, ROW_E, wh, H_E)
    grp_panel(ax, d['hcp_grp'], HCP_TASKS, ylim)
    ax.set_ylabel('split-half r (group)', labelpad=2)
    ax = F.axes(XW, ROW_E, ww, H_E)
    grp_panel(ax, d['ws_grp'], WS_STATES, ylim)
    ax.set_yticklabels([])
    F.letter(1.0, ROW_E - 2, 'e')
    F.letter(XW - 9, ROW_E - 2, 'f')
    lax = F.axes(X0, ROW_E + H_E + 4.5, 160, 4)
    lax.axis('off')
    h = [plt.Line2D([], [], ls='', marker='o', mfc=grey, mec='black', mew=0.4, ms=3),
         plt.Line2D([], [], ls='', marker='^', mfc=grey, mec='black', mew=0.4, ms=3),
         plt.Line2D([], [], ls='', marker='o', mfc='none', mec=grey, mew=0.7, ms=3.2),
         (plt.Rectangle((0, 0), 1, 1, fc='0.8', lw=0),
          plt.Line2D([], [], color='0.45', lw=1.6))]
    from matplotlib.legend_handler import HandlerTuple
    lax.legend(h, ['C(0)', 'C(τ)', 'open: burst-censored',
                   'random subject halves, C(0): median, 5–95%'], loc='center left', ncol=4,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               handlelength=1.4, columnspacing=1.6, borderaxespad=0)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_1_A4'
    F.save(out)
    print('saved', out)
    for t in HCP_TASKS:
        print(t, 'q05 %.3f %.3f' % d['hcp_q05'][t], 'median beta C0 %.2f Ctau %.2f' %
              tuple(np.median(b) for b in d['hcp_beta'][t]), 'slow %% %.1f %.1f' % d['hcp_slow'][t])
    for t in WS_STATES:
        print(t, 'q05 %.3f %.3f' % d['ws_q05'][t], 'median beta C0 %.2f Ctau %.2f' %
              tuple(np.median(b) for b in d['ws_beta'][t]), 'slow %% %.1f %.1f' % d['ws_slow'][t])


if __name__ == '__main__':
    main(*sys.argv[1:])
