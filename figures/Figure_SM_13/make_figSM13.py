"""Supplementary Figure 13: as Supplementary Fig. 12 for the 2015 panel (22 equities, 129 windows,
2016-2026), which covers two of the five episodes: COVID-19 and the 2025 tariff crash.
The 1985 panel (Supplementary Fig. 12) is overlaid in grey for comparison.

Rows a-e as in SM11: I_tot^RMS, I_self^RMS, I_cross^RMS, I_skew^RMS (each divided by
the median over its own panel's full record; log axis, shared per row) and rho_brk.
Episode definitions, shading and phase dates are imported from make_figSM12.py.

Usage: python3 make_figSM13.py [out_stem]  -> Figure_SM_13_A4.{pdf,svg,png}
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR, MMFigure, despine, plt  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    'sm11', HERE.parent / 'Figure_SM_12' / 'make_figSM12.py')
sm11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm11)

NPZ = {p: MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / f'TICKERS_{p}_2_GICS' /
          sm11.RUN / 'sliding_window_12mo_step1mo.npz' for p in ('2015', '1985')}
KEEP = ('covid_2020', 'tariff_2025')
FIG_H = 127.0
X0, PITCH, AW = 17.0, 82.0, 74.0
Y0, AH, VGAP = 7.0, 15.0, 3.2
C85 = '0.6'
LOG_TICKS = [0.3, 1, 3, 10, 30]


def load(p):
    z = np.load(NPZ[p], allow_pickle=True)
    r = z['gm_ratio_anti_sym']
    rel = {k: np.asarray(z[k], float) / np.nanmedian(z[k]) for k, _ in sm11.ROWS[:4]}
    rel['rho'] = r / (1 + r)
    rel['pc1'] = sm11.pc1_series(p, np.asarray(z['window_ends'], float))
    return np.asarray(z['window_ends'], float), rel


def main(out_stem=None):
    D = {p: load(p) for p in NPZ}
    crises = [c for c in sm11.CRISES if c[0] in KEEP]
    t15, rel15 = D['2015']
    lim = {}
    for k, _ in sm11.ROWS[:4]:
        vals = np.r_[rel15[k], D['1985'][1][k][D['1985'][0] >= 2016]]
        lim[k] = (np.nanmin(vals) / 1.3, np.nanmax(vals) * 1.3)
    lim.update(sm11.LINEAR)
    F = MMFigure(FIG_H)
    for j, (key, title, colour, xlim, spans) in enumerate(crises):
        x = X0 + j * PITCH
        F.text(x + AW / 2, 1.2, title, fontsize=6, fontweight='bold', ha='center')
        for i, (k, lab) in enumerate(sm11.ROWS):
            y = Y0 + i * (AH + VGAP)
            ax = F.axes(x, y, AW, AH)
            sm11.shade(ax, spans, colour)
            for p, c, lw, z in [('1985', C85, 0.6, 3), ('2015', 'black', 0.8, 4)]:
                t, rel = D[p]
                m = (t >= xlim[0]) & (t <= xlim[1])
                ax.plot(t[m], rel[k][m], color=c, lw=lw, zorder=z)
            ax.set_xlim(*xlim)
            ax.set_ylim(*lim[k])
            if k not in sm11.LINEAR:
                ax.set_yscale('log')
                ax.set_ylim(*lim[k])
                ax.axhline(1, color='0.5', lw=0.4, ls=(0, (2, 1.2)), zorder=2)
                ax.yaxis.set_major_locator(FixedLocator([v for v in LOG_TICKS
                                                         if lim[k][0] <= v <= lim[k][1]]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
            yrs = np.arange(np.ceil(xlim[0]), xlim[1] + 1e-9, 1).astype(int)
            if i == len(sm11.ROWS) - 1:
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
    lax = F.axes(X0, Y0 + len(sm11.ROWS) * (AH + VGAP) + 7.5, 160, 3)
    lax.axis('off')
    g = '#fd8d3c'
    lax.legend([plt.Line2D([], [], color='black', lw=0.9),
                plt.Line2D([], [], color=C85, lw=0.9),
                plt.Rectangle((0, 0), 1, 1, fc=g, alpha=0.18, lw=0),
                plt.Rectangle((0, 0), 1, 1, fc=g, alpha=0.55, lw=0),
                plt.Rectangle((0, 0), 1, 1, fc='none', ec='0.55', hatch='//////', lw=0),
                plt.Line2D([], [], color='0.25', lw=0.6, ls='-.'),
                plt.Line2D([], [], color='0.25', lw=0.6, ls=':'),
                plt.Line2D([], [], color='0.5', lw=0.5, ls=(0, (2, 1.2)))],
               ['2015 panel', '1985 panel', 'recovery boom', 'crash', 'NBER recession',
                'peak or recovery', 'bear-market end', 'record median (a–d)'],
               loc='center left', ncol=8, handlelength=1.2, columnspacing=1.0,
               borderaxespad=0)
    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_13_A4'
    F.save(out)
    print('saved', out)

    onset = {'covid_2020': (2020.1366, 2020.2268), 'tariff_2025': (2025.1342, 2025.2658)}
    rows = []
    for key, title, *_ in crises:
        a, b = onset[key]
        for p in ('2015', '1985'):
            t, rel = D[p]
            win = (t >= a) & (t <= b + 1.0)
            pre = (t >= a - 1.0) & (t < a)
            row = dict(crisis=title, panel=p)
            for k, _ in sm11.ROWS:
                row[f'{k}_peak'] = np.nanmax(rel[k][win])       # maximum over the window
                row[f'{k}_wmed'] = np.nanmedian(rel[k][win])    # median over the window (quoted in the SI)
                row[f'{k}_pre'] = np.nanmedian(rel[k][pre])
            row['rho_min'] = np.nanmin(rel['rho'][win])
            rows.append(row)
    out_t = pd.DataFrame(rows)
    out_t.to_csv(HERE / 'crisis_component_peaks_2015.csv', index=False)
    print(out_t.round(2).T.to_string())
    # agreement of the two panels over their common windows
    t85, rel85 = D['1985']
    common = np.intersect1d(np.round(t15, 4), np.round(t85, 4))
    i15 = np.isin(np.round(t15, 4), common)
    i85 = np.isin(np.round(t85, 4), common)
    for k, _ in sm11.ROWS:
        a, b = rel15[k][i15], rel85[k][i85]
        if k not in sm11.LINEAR:
            a, b = np.log(a), np.log(b)
        print(k, 'r(2015, 1985) over common windows = %.2f' % np.corrcoef(a, b)[0, 1])
    print('2015 record median rho %.3f, min %.3f at %.2f' % (
        np.nanmedian(rel15['rho']), np.nanmin(rel15['rho']), t15[np.nanargmin(rel15['rho'])]))


if __name__ == '__main__':
    main(*sys.argv[1:])
