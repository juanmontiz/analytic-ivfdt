"""Supplementary Figure 12: all global IV-FDT components across the five market stress episodes,
1985 panel (12-month windows, 1-month step, values at the window end).

Columns: Black Monday 1987, dot-com, Global Financial Crisis, COVID-19, 2025 tariff
crash (chronological; zoom ranges and phase dates of the Appendix_Financial_Crises
notebook, cell 9, as in Fig. 4).  Rows:
  a  I_tot^RMS     b  I_self^RMS     c  I_cross^RMS     d  I_skew^RMS
     (a-d: divided by the median over the full 1986-2026 record; log axis, shared per row)
  e  rho_brk = ||I_skew||_F / (||I_skew||_F + ||I_sym||_F), from gm_ratio_anti_sym = r
     as r / (1 + r)
  f  PC1 share: fraction of variance of the first principal component of the equity
     correlation matrix of each window (measured series; checks/crisis_checks.py)
Shading: boom/expansion (light), crash/bust (crisis colour, families scheme of Figs.
4-5), NBER recession (hatched); lines: peak/trigger (dash-dot), bear-market end
(dotted).  Crash onset and end dates also in Suppl. Table 4 (crisis_table.py).

Usage: python3 make_figSM12.py [out_stem]  -> Figure_SM_12_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR, MMFigure, despine, plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = 'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]'
NPZ = (MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / 'TICKERS_1985_2_GICS' /
       RUN / 'sliding_window_12mo_step1mo.npz')

# (key, title, colour, xlim, spans); spans (x0, x1, role); x0 == x1: event line
CRISES = [
    ('black_monday_1987', 'Black Monday', '#08306b', (1985.9, 1992), [
        (1987.0000, 1987.6438, 'boom'), (1987.6493, 1987.6493, 'peak'),
        (1987.7836, 1987.7973, 'crash'), (1988.2104, 1988.2104, 'bear_end'),
        (1989.6411, 1989.6411, 'peak')]),
    ('dot_com_2000', 'Dot-com', '#2171b5', (1995, 2006), [
        (1995.6027, 1995.6027, 'peak'), (1998.7479, 2000.1858, 'boom'),
        (2000.1885, 2000.1885, 'peak'), (2000.1913, 2002.7699, 'crash'),
        (2001.1667, 2001.8333, 'nber'), (2002.8329, 2002.8329, 'bear_end')]),
    ('gfc_2008', 'Global Financial Crisis', '#6baed6', (2003, 2014), [
        (2003.7000, 2007.7753, 'boom'), (2007.6027, 2007.6027, 'peak'),
        (2007.7753, 2009.1836, 'crash'), (2007.9167, 2009.4167, 'nber'),
        (2009.2192, 2009.2192, 'bear_end'), (2013.2712, 2013.2712, 'peak')]),
    ('covid_2020', 'COVID-19', '#fd8d3c', (2018.5, 2024.5), [
        (2020.1338, 2020.1338, 'peak'), (2020.1366, 2020.2268, 'crash'),
        (2020.0833, 2020.2500, 'nber'), (2020.2685, 2020.2685, 'bear_end'),
        (2020.6311, 2022.0082, 'boom'), (2022.0082, 2022.7808, 'crash2'),
        (2023.4329, 2023.4329, 'bear_end')]),
    ('tariff_2025', '2025 tariff crash', '#cb181d', (2023, 2026.75), [
        (2025.1342, 2025.1342, 'peak'), (2025.1342, 2025.2658, 'crash'),
        (2025.4274, 2025.4274, 'bear_end'), (2025.4849, 2025.4849, 'peak')]),
]
ROWS = [('gm_I_total_rms', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
        ('gm_I_self_rms', r'$I_{\mathrm{self}}^{\mathrm{RMS}}$'),
        ('gm_I_cross_rms', r'$I_{\mathrm{cross}}^{\mathrm{RMS}}$'),
        ('gm_I_skew_rms', r'$I_{\mathrm{skew}}^{\mathrm{RMS}}$'),
        ('rho', r'$\rho_{\mathrm{brk}}$'),
        ('pc1', 'PC1 share')]
LINEAR = {'rho': (0, 0.5), 'pc1': (0, 0.75)}     # rows on a linear axis, fixed limits
PC1_CSV = HERE / 'checks' / 'pc1_vs_rho.csv'      # from checks/crisis_checks.py
FIG_H = 127.0
X0, PITCH, AW = 17.0, 32.8, 28.0
Y0, AH, VGAP = 7.0, 15.0, 3.2
LOG_TICKS = [0.3, 1, 3, 10, 30]


def shade(ax, spans, colour):
    for x0, x1, role in spans:
        if x0 == x1:
            ax.axvline(x0, color='0.25', lw=0.5, ls='-.' if role == 'peak' else ':', zorder=2)
        elif role == 'nber':
            ax.axvspan(x0, x1, facecolor='none', edgecolor='0.55', hatch='//////', lw=0,
                       zorder=1)
        else:
            alpha = {'boom': 0.18, 'crash': 0.55, 'crash2': 0.30}[role]
            ax.axvspan(x0, x1, color=colour, alpha=alpha, lw=0, zorder=1)


def pc1_series(panel, t):
    """Empirical PC1 variance share per window (checks/crisis_checks.py), aligned to t."""
    d = pd.read_csv(PC1_CSV)
    d = d[d.panel.astype(str) == panel]
    assert np.allclose(d.t.to_numpy(), t), 'pc1_vs_rho.csv out of date: rerun checks'
    return d.pc1_emp.to_numpy()


def main(out_stem=None):
    z = np.load(NPZ, allow_pickle=True)
    t = np.asarray(z['window_ends'], float)
    r = z['gm_ratio_anti_sym']
    data = {k: np.asarray(z[k], float) for k, _ in ROWS[:4]}
    rel = {k: v / np.nanmedian(v) for k, v in data.items()}
    rel['rho'] = r / (1 + r)
    rel['pc1'] = pc1_series('1985', t)
    F = MMFigure(FIG_H)
    lim = {}
    for k, _ in ROWS[:4]:
        lo, hi = np.nanmin(rel[k]), np.nanmax(rel[k])
        lim[k] = (lo / 1.3, hi * 1.3)
    lim.update(LINEAR)
    for j, (key, title, colour, xlim, spans) in enumerate(CRISES):
        x = X0 + j * PITCH
        F.text(x + AW / 2, 1.2, title, fontsize=6, fontweight='bold', ha='center')
        for i, (k, lab) in enumerate(ROWS):
            y = Y0 + i * (AH + VGAP)
            ax = F.axes(x, y, AW, AH)
            shade(ax, spans, colour)
            m = (t >= xlim[0]) & (t <= xlim[1])
            ax.plot(t[m], rel[k][m], color='black', lw=0.7, zorder=3)
            ax.set_xlim(*xlim)
            if k in LINEAR:
                ax.set_ylim(*lim[k])
            else:
                ax.set_yscale('log')
                ax.set_ylim(*lim[k])
                ax.axhline(1, color='0.5', lw=0.4, ls=(0, (2, 1.2)), zorder=2)
                ax.yaxis.set_major_locator(FixedLocator([v for v in LOG_TICKS
                                                         if lim[k][0] <= v <= lim[k][1]]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
            span = xlim[1] - xlim[0]
            step = 1 if span <= 7 else 2
            yrs = np.arange(np.ceil(xlim[0]), xlim[1] + 1e-9, step).astype(int)
            if i == len(ROWS) - 1:
                ax.set_xticks(yrs, [str(v) for v in yrs], rotation=45, ha='right',
                              rotation_mode='anchor')
            else:
                ax.set_xticks(yrs, [])
            despine(ax)
            if j == 0:
                ax.set_ylabel(lab, labelpad=2)
                F.letter(1.0, y - 1, 'abcdef'[i])
            else:
                ax.set_yticklabels([])
    lax = F.axes(X0, Y0 + len(ROWS) * (AH + VGAP) + 7.5, 160, 3)
    lax.axis('off')
    g = '#6baed6'
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=g, alpha=0.18, lw=0),
                plt.Rectangle((0, 0), 1, 1, fc=g, alpha=0.55, lw=0),
                plt.Rectangle((0, 0), 1, 1, fc='none', ec='0.55', hatch='//////', lw=0),
                plt.Line2D([], [], color='0.25', lw=0.6, ls='-.'),
                plt.Line2D([], [], color='0.25', lw=0.6, ls=':'),
                plt.Line2D([], [], color='0.5', lw=0.5, ls=(0, (2, 1.2)))],
               ['boom', 'crash / bust', 'NBER recession', 'peak, trigger or recovery',
                'bear-market end', 'record median (a–d)'],
               loc='center left', ncol=6, handlelength=1.4, columnspacing=1.4,
               borderaxespad=0)
    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_12_A4'
    F.save(out)
    print('saved', out)

    # numbers for the text: per crisis and metric, peak (ratio to record median) within
    # crash onset -> crash end + 12 months (windows still containing the crash)
    onset = {'black_monday_1987': (1987.7836, 1987.7973), 'dot_com_2000': (2000.1913, 2002.7699),
             'gfc_2008': (2007.7753, 2009.1836), 'covid_2020': (2020.1366, 2020.2268),
             'tariff_2025': (2025.1342, 2025.2658)}
    rows = []
    for key, title, *_ in CRISES:
        a, b = onset[key]
        win = (t >= a) & (t <= b + 1.0)
        pre = (t >= a - 1.0) & (t < a)
        row = dict(crisis=title)
        for k, _ in ROWS:
            row[f'{k}_peak'] = np.nanmax(rel[k][win])
            row[f'{k}_pre'] = np.nanmedian(rel[k][pre])
        row['rho_min'] = np.nanmin(rel['rho'][win])
        row['t_rho_min'] = t[win][np.nanargmin(rel['rho'][win])]
        rows.append(row)
    out_t = pd.DataFrame(rows)
    out_t.to_csv(HERE / 'crisis_component_peaks.csv', index=False)
    print(out_t.round(2).T.to_string())
    print('record median rho', np.nanmedian(rel['rho']), 'range', np.nanmin(rel['rho']),
          np.nanmax(rel['rho']))


if __name__ == '__main__':
    main(*sys.argv[1:])
