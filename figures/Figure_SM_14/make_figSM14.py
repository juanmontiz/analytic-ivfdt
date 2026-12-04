"""Supplementary Figure 14: node-level crisis profiles of the market panels, complete (all tickers,
all signals) and robustness of the structural / exogenous split of Fig. 5.

1985 panel, Fig. 5 settings (pre-onset 3 months, baseline 24 months):
  a  pre-onset z of the I_self rise, every ticker x episode (Fig. 5a shows the top 8)
  b  crisis-period z of the I_self rise (Fig. 5b: resilience = -z, top 8)
  c  crisis-period z of the rise of the perturbability chi_inf (column sums of Gamma^-1)
  d  source / sink role from the sign of the net current phi_i = sum_j J~_ss,ij (row sum of
     the z-scored stationary current; positive = source), baseline
     -> crisis period (kept or flipped)
  e  the three market-level signals per episode: aggregate pre-onset rise and breadth
     (Fig. 5c,d) and the dispersion ratio (pre-onset / baseline cross-sectional SD)
  f,g  aggregate rise and breadth as a function of the pre-onset window length (1-12
     months, baseline 24): where the structural / exogenous split holds
2015 panel:
  h  the three signals for COVID-19 and the 2025 tariff crash, 2015 vs 1985 panel

Computed with node_crisis_influence and app_structural_vs_exogenous_precursor (pipeline
modules; no refit).  Usage: python3 make_figSM14.py [out_stem] -> Figure_SM_14_A4.*
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR, MMFigure, despine, minmax_colorbar, plt  # noqa: E402

sys.path.insert(0, str(MARKETS_DIR))
import app_structural_vs_exogenous_precursor as sve  # noqa: E402
import node_crisis_influence as nci  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = 'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]'
NPZ = {p: str(MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / f'TICKERS_{p}_2_GICS' /
              RUN / 'sliding_window_12mo_step1mo.npz') for p in ('1985', '2015')}
PRE, BASE = 3.0, 24.0                     # Fig. 5 settings
KEYS = list(nci.CRISES)
SHORT = {'black_monday_1987': 'BM', 'dot_com_2000': 'DC', 'gfc_2008': 'GFC',
         'covid_2020': 'COV', 'tariff_2025': 'TAR'}
LONG = {'black_monday_1987': 'Black Monday', 'dot_com_2000': 'Dot-com bust',
        'gfc_2008': 'Global Financial Crisis', 'covid_2020': 'COVID-19',
        'tariff_2025': '2025 tariff crash'}
CCOL = {'black_monday_1987': '#08306b', 'dot_com_2000': '#2171b5', 'gfc_2008': '#6baed6',
        'covid_2020': '#fd8d3c', 'tariff_2025': '#cb181d'}
FIG_H = 146.0
ZMAX = 3.0


def profiles(p):
    d = dict(nci.load_sliding_window_results(NPZ[p]))
    # phi_i = sum_j J~_ss,ij (directional claims use J~_ss only, never I_anti): replace the
    # stored net outflow (row sum of I_anti) by the row sum of the z-scored current J_ss_norm
    d['net_outflow_arr'] = np.asarray(d['J_ss_norm_arr']).sum(2)
    t = np.asarray(d['window_ends'])
    out = {}
    for k, c in nci.CRISES.items():
        out[k] = nci.crisis_node_profile(t, d['I_self_arr'], d['perturbability_arr'],
                                         d['net_outflow_arr'], c['crash_start'],
                                         c['crisis_end'], PRE, BASE)
    return d['node_names'], out


def signals(p, pre=PRE, base=BASE):
    d = nci.load_sliding_window_results(NPZ[p])
    t = np.asarray(d['window_ends'])
    rows = {}
    for k, c in nci.CRISES.items():
        s = sve.aggregate_crisis_signal(t, d['I_self_arr'], c['crash_start'], c['crisis_end'],
                                        pre, base)
        if s is not None:
            rows[k] = s
    return rows


def heat(ax, M, cmap, norm, names, show_names):
    ax.imshow(M, aspect='auto', cmap=cmap, norm=norm, interpolation='none')
    ax.set_xticks(range(len(KEYS)), [SHORT[k] for k in KEYS], rotation=45, ha='right',
                  rotation_mode='anchor')
    ax.set_yticks(range(len(names)), names if show_names else [], fontsize=4.3)
    ax.tick_params(length=0, pad=1)
    for b in range(2, len(names), 2):
        ax.axhline(b - 0.5, color='white', lw=0.5)
    ax.axvline(2.5, color='black', lw=0.6)          # structural | exogenous
    for s in ax.spines.values():
        s.set_visible(False)


def main(out_stem=None):
    names, P = profiles('1985')
    F = MMFigure(FIG_H)
    F.text(17, 0.5, '1985 panel: all tickers and episodes', fontsize=6.5, fontweight='bold')
    cmap = plt.get_cmap('RdBu_r')
    norm = TwoSlopeNorm(0, -ZMAX, ZMAX)
    mats = {'pre': np.array([P[k]['precursor_z'] for k in KEYS]).T,
            'sens': np.array([P[k]['sensitivity_z'] for k in KEYS]).T,
            'pert': np.array([P[k]['perturb_z'] for k in KEYS]).T}
    W, H, Y = 26.0, 52.0, 8.0
    xs = [17.0, 50.0, 83.0, 128.0]
    for x, key, let in zip(xs[:3], ['pre', 'sens', 'pert'], 'abc'):
        ax = F.axes(x, Y, W, H)
        heat(ax, np.clip(mats[key], -ZMAX, ZMAX), cmap, norm, names, show_names=(let == 'a'))
        F.letter(x - (16 if let == 'a' else 6), Y - 1, let)
    cax = F.axes(111.5, Y + 10, 1.8, 30)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    minmax_colorbar(F.fig, cax, sm, -ZMAX, ZMAX, zero=True, fmt='{:+g}')
    cax.set_title('z', fontsize=5, pad=2)
    # d: role kept / flipped
    role = np.zeros((len(names), len(KEYS)))
    for j, k in enumerate(KEYS):
        b, c = np.sign(P[k]['baseline_net_outflow']), np.sign(P[k]['crisis_net_outflow'])
        role[:, j] = np.select([(b > 0) & (c > 0), (b < 0) & (c < 0), (b > 0) & (c < 0),
                                (b < 0) & (c > 0)], [0, 1, 2, 3])
    rcols = ['#b2182b', '#2166ac', '#f4a582', '#92c5de']
    ax = F.axes(xs[3], Y, W, H)
    heat(ax, role, ListedColormap(rcols), plt.Normalize(-0.5, 3.5), names, show_names=True)
    F.letter(xs[3] - 16, Y - 1, 'd')
    lax = F.axes(xs[3] + W + 2, Y + 14, 20, 20)
    lax.axis('off')
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, lw=0) for c in rcols],
               ['source, kept', 'sink, kept', 'source → sink', 'sink → source'],
               loc='center left', handlelength=1.0, borderaxespad=0, fontsize=4.5,
               labelspacing=0.4)

    # e: three signals per episode
    S85 = signals('1985')
    Y2, H2 = 78.0, 22.0
    mets = [('aggregate_precursor_rise', 'aggregate rise', 0.0),
            ('breadth_positive_frac', 'breadth', 0.5),
            ('dispersion_ratio', 'dispersion ratio', 1.0)]
    for i, (m, lab, ref) in enumerate(mets):
        x = 17.0 + i * 22.0
        ax = F.axes(x, Y2, 17.0, H2)
        for j, k in enumerate(KEYS):
            ax.bar(j, S85[k][m] - ref, bottom=ref, color=CCOL[k], width=0.75, lw=0)
        ax.axhline(ref, color='0.4', lw=0.5)
        ax.axvline(2.5, color='0.7', lw=0.5, ls=(0, (2, 1.2)))
        ax.set_xticks(range(5), [SHORT[k] for k in KEYS], rotation=45, ha='right',
                      rotation_mode='anchor', fontsize=4.5)
        ax.tick_params(axis='x', length=0, pad=1)
        ax.set_title(lab, fontsize=5.5, pad=2)
        despine(ax)
    F.letter(1.0, Y2 - 3, 'e')

    # f, g: sweep over pre-onset window length
    grid = np.arange(1, 13)
    sw = sve.sweep_precursor_months(NPZ['1985'], grid, baseline_months=BASE)
    key_of = {nci.CRISES[k]['label']: k for k in KEYS}
    sep = {}
    for m, let, x in [('aggregate_precursor_rise', 'f', 92.0), ('breadth_positive_frac', 'g', 140.0)]:
        ax = F.axes(x, Y2, 36.0, H2)
        for lab, g in sw.groupby('crisis', sort=False):
            k = key_of[lab]
            ax.plot(g.precursor_months, g[m], color=CCOL[k], lw=0.9,
                    ls='-' if k in KEYS[:3] else (0, (3, 1.2)), marker='o', ms=1.6)
        ok = []
        for pm, g in sw.groupby('precursor_months'):
            st = g[g.origin == 'structural'][m]
            ex = g[g.origin == 'exogenous'][m]
            ok.append(st.min() > ex.max())
        sep[m] = dict(zip(grid, ok))
        for pm, o in zip(grid, ok):
            if o:
                ax.axvspan(pm - 0.5, pm + 0.5, color='0.9', lw=0, zorder=0)
        ax.axvline(PRE, color='black', lw=0.5, ls=':')
        ax.axhline(0 if m.startswith('agg') else 0.5, color='0.4', lw=0.5)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_xlabel('pre-onset window (months)', labelpad=1)
        ax.set_title('aggregate rise' if let == 'f' else 'breadth', fontsize=5.5, pad=2)
        despine(ax)
        F.letter(x - 10, Y2 - 3, let)

    lax = F.axes(92.0, Y2 + H2 + 11.0, 88, 6)
    lax.axis('off')
    lax.legend([plt.Line2D([], [], color=CCOL[k], lw=0.9, marker='o', ms=1.6,
                           ls='-' if k in KEYS[:3] else (0, (3, 1.2))) for k in KEYS] +
               [plt.Rectangle((0, 0), 1, 1, fc='0.9', lw=0)],
               [LONG[k] for k in KEYS] + ['split holds'], loc='center left', ncol=3,
               handlelength=1.8, columnspacing=1.0, borderaxespad=0, fontsize=4.8)

    # h: 2015 vs 1985 for COVID and tariff
    S15 = signals('2015')
    Y3, H3 = 124.0, 18.0
    F.text(17, Y3 - 9, '2015 panel (COVID-19 and 2025 tariff crash)', fontsize=6.5,
           fontweight='bold')
    rows = []
    for i, (m, lab, ref) in enumerate(mets):
        x = 17.0 + i * 30.0
        ax = F.axes(x, Y3, 24.0, H3)
        for j, k in enumerate(['covid_2020', 'tariff_2025']):
            for o, (p, S) in enumerate([('1985', S85), ('2015', S15)]):
                v = S[k][m] if k in S else np.nan
                ax.bar(j + (o - 0.5) * 0.36, v - ref, bottom=ref, width=0.34,
                       color=CCOL[k] if p == '1985' else 'white', edgecolor=CCOL[k], lw=0.8)
                rows.append(dict(panel=p, crisis=k, metric=m, value=v))
        ax.axhline(ref, color='0.4', lw=0.5)
        ax.set_xticks([0, 1], ['COV', 'TAR'])
        ax.tick_params(axis='x', length=0)
        ax.set_title(lab, fontsize=5.5, pad=2)
        despine(ax)
    F.letter(1.0, Y3 - 3, 'h')
    lax = F.axes(110, Y3 + 6, 60, 6)
    lax.axis('off')
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc='0.5', ec='0.5'),
                plt.Rectangle((0, 0), 1, 1, fc='white', ec='0.5', lw=0.8)],
               ['1985 panel', '2015 panel'], loc='center left', ncol=1, handlelength=1.2,
               borderaxespad=0)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_14_A4'
    F.save(out)
    print('saved', out)

    # numbers for the text
    print('\n1985 signals (pre 3, base 24):')
    print(pd.DataFrame(S85).T[[m for m, _, _ in mets]].round(3).to_string())
    print('\n2015 signals:')
    print(pd.DataFrame(S15).T[[m for m, _, _ in mets]].round(3).to_string())
    for m, s in sep.items():
        print(m, 'separates at months:', [k for k, v in s.items() if v])
    for nm, M in mats.items():
        print(nm, 'z range %.2f..%.2f' % (np.nanmin(M), np.nanmax(M)))
    flips = (role >= 2).sum(1)
    print('role flips per ticker:', dict(zip(names, flips)))
    print('fraction of ticker-episodes flipping:', (role >= 2).mean().round(3),
          'per episode:', dict(zip([SHORT[k] for k in KEYS], (role >= 2).mean(0).round(2))))
    pert = pd.Series(np.nanmean(mats['pert'], 1), index=names).sort_values()
    print('perturbability mean z top/bottom:', pert.tail(4).round(2).to_dict(), pert.head(4).round(2).to_dict())
    # does pre-onset z predict crisis z? (per episode, Spearman)
    from scipy.stats import spearmanr
    for j, k in enumerate(KEYS):
        s = spearmanr(mats['pre'][:, j], mats['sens'][:, j])
        print(f'{SHORT[k]} Spearman(pre z, crisis z) = {s.statistic:.2f} (p={s.pvalue:.2g})')
    # baseline-length robustness at pre = 3
    for base in (12, 24, 36):
        S = signals('1985', PRE, base)
        st = [S[k]['aggregate_precursor_rise'] for k in KEYS[:3] if k in S]
        ex = [S[k]['aggregate_precursor_rise'] for k in KEYS[3:] if k in S]
        print(f'baseline {base} mo: aggregate rise structural {np.round(st, 3)}, exogenous {np.round(ex, 3)}, '
              f'separates {min(st) > max(ex)}')
    pd.DataFrame(rows).to_csv(HERE / 'signals_2015_vs_1985.csv', index=False)
    sw.to_csv(HERE / 'precursor_sweep_1985.csv', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
