"""Supplementary Figure 10: stationarity of the market window series; 1985 panel (left, used in
Figs. 4-5) and 2015 panel (right, composition check).

Tests per equity and window, on the filtered window series that are fitted, at
alpha = 0.05 (2_stationarity_checks.py): ADF and ERS (DF-GLS), null = unit root, pass if
rejected; KPSS, null = stationarity, pass if not rejected. Consensus: >= 2 of 3 pass.
  a,b  fraction of the 22 equities passing each test, and by consensus, per window
  c,d  number of tests passed (0-3) per equity and window; equities in GICS order
       (two per sector), lines separate sectors
Values plotted at the window end time (12-month windows, 1-month step).

Data: sliding_window_12mo_step1mo.npz of each panel (FDT_Markets_OU_Sliding-Windows).
Usage: python3 make_figSM10.py [out_stem]  -> Figure_SM_10_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR, MMFigure, despine, plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = 'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]'
NPZ = {p: MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / f'TICKERS_{p}_2_GICS' /
          RUN / 'sliding_window_12mo_step1mo.npz' for p in ('1985', '2015')}
ALPHA = 0.05
FIG_H = 104.0
X0 = 17.0
W85, W15, GAP = 113.0, 34.0, 16.0      # panel widths (mm); gap holds the 2015 ticker labels
X15 = X0 + W85 + GAP
ROW_A, H_A = 8.0, 24.0
ROW_C, H_C = 49.0, 40.0
TESTS = ['ADF', 'KPSS', 'ERS']
C_STAT = {'consensus': 'black', 'ADF': '#1b9e77', 'KPSS': '#7570b3', 'ERS': '#d95f02'}
C_NPASS = ['#cb181d', '#fcbba1', '#9ecae1', '#2171b5']   # 0, 1, 2, 3 tests passed


def load(p):
    z = np.load(NPZ[p], allow_pickle=True)
    P = z['stat_pvals_arr']                               # windows x equities x (ADF, KPSS, ERS)
    passed = np.stack([P[:, :, 0] < ALPHA, P[:, :, 1] > ALPHA, P[:, :, 2] < ALPHA], -1)
    npass = passed.sum(-1)
    return dict(t=z['window_ends'], names=[str(n) for n in z['node_names']], npass=npass,
                cons=(npass >= 2).mean(1),
                tests={k: passed[:, :, i].mean(1) for i, k in enumerate(TESTS)})


def time_axis(ax, t, years):
    ax.set_xlim(t.min() - 0.3, t.max() + 0.3)
    ax.set_xticks(years, [str(y) for y in years], rotation=45, ha='right',
                  rotation_mode='anchor')


def main(out_stem=None):
    D = {p: load(p) for p in NPZ}
    F = MMFigure(FIG_H)
    F.text(X0, 0.5, '1985 panel (22 equities, 489 windows)', fontsize=6.5, fontweight='bold')
    F.text(X15, 0.5, '2015 panel (129 windows)', fontsize=6.5, fontweight='bold')
    cmap = ListedColormap(C_NPASS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    for p, x0, w, years, lets in [('1985', X0, W85, list(range(1990, 2030, 5)), 'ac'),
                                  ('2015', X15, W15, [2016, 2020, 2024], 'bd')]:
        d = D[p]
        t = d['t']
        ax = F.axes(x0, ROW_A, w, H_A)
        for k in TESTS:
            ax.plot(t, d['tests'][k], color=C_STAT[k], lw=0.6, alpha=0.9)
        ax.plot(t, d['cons'], color=C_STAT['consensus'], lw=0.9)
        ax.set_ylim(0, 1.03)
        time_axis(ax, t, years)
        despine(ax)
        # equity x window map; pcolormesh edges at half-steps of the window ends
        ax2 = F.axes(x0, ROW_C, w, H_C)
        dt = np.median(np.diff(t))
        edges = np.r_[t - dt / 2, t[-1] + dt / 2]
        n = len(d['names'])
        ax2.pcolormesh(edges, np.arange(n + 1) - 0.5, d['npass'].T, cmap=cmap, norm=norm,
                       rasterized=True)
        for b in range(2, n, 2):
            ax2.axhline(b - 0.5, color='white', lw=0.6)
        ax2.set_ylim(n - 0.5, -0.5)
        ax2.set_yticks(range(n), d['names'], fontsize=4.3)
        ax2.tick_params(axis='y', length=0, pad=1)
        time_axis(ax2, t, years)
        ax2.set_xlim(edges[0], edges[-1])
        for s in ax2.spines.values():
            s.set_visible(False)
        if p == '1985':
            ax.set_ylabel('fraction of equities', labelpad=2)
            F.letter(1.0, ROW_A - 1, lets[0])
            F.letter(1.0, ROW_C - 1, lets[1])
        else:
            ax.set_yticklabels([])
            F.letter(X15 - 13, ROW_A - 1, lets[0])
            F.letter(X15 - 13, ROW_C - 1, lets[1])
    lax = F.axes(X0, ROW_A + H_A + 9.5, 160, 3)
    lax.axis('off')
    lax.legend([plt.Line2D([], [], color=C_STAT[k], lw=1.0) for k in C_STAT],
               ['consensus (≥ 2 of 3 tests)', 'ADF', 'KPSS', 'ERS'],
               loc='center left', ncol=4, handlelength=1.4, columnspacing=1.8, borderaxespad=0)
    lax = F.axes(X0, ROW_C + H_C + 9.5, 160, 3)
    lax.axis('off')
    lax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, lw=0) for c in C_NPASS],
               ['0 tests passed', '1', '2', '3'], loc='center left', ncol=4,
               handlelength=1.4, columnspacing=1.8, borderaxespad=0)
    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_10_A4'
    F.save(out)
    print('saved', out)

    rows = []
    for p, d in D.items():
        cons_eq = (d['npass'] >= 2).mean(0)            # per equity: fraction of windows
        rows.append(dict(panel=p, n_windows=len(d['t']), cons_median=np.median(d['cons']),
                         cons_min=d['cons'].min(),
                         **{f'pass_{k}': np.mean(v) for k, v in d['tests'].items()},
                         frac_all3=np.mean(d['npass'] == 3), frac_none=np.mean(d['npass'] == 0),
                         worst_equity=d['names'][int(np.argmin(cons_eq))],
                         worst_equity_cons=cons_eq.min(),
                         best_equity=d['names'][int(np.argmax(cons_eq))],
                         best_equity_cons=cons_eq.max()))
    out_t = pd.DataFrame(rows)
    out_t.to_csv(HERE / 'markets_stationarity_summary.csv', index=False)
    print(out_t.T.to_string())
    for p, d in D.items():
        cons_eq = (d['npass'] >= 2).mean(0)
        print(p, ' '.join(f'{n}:{c:.2f}' for n, c in zip(d['names'], cons_eq)))


if __name__ == '__main__':
    main(*sys.argv[1:])
