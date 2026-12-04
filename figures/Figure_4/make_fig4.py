"""Figure 4: I_tot^RMS of the 1985 two-ticker market panel (12-month sliding window,
step 1 month), plotted directly at the final size.

  a  full record, crisis periods shaded (one hue per crisis)
  b  Global Financial Crisis zoom, numbered phases
  c  COVID-19 & aftermath zoom, numbered phases
  with a legend under each panel explaining its shading / lines.

Data: sliding_window_12mo_step1mo.npz of the main markets notebook (window end times,
as in the Appendix_Financial_Crises notebook, WINDOW_TIME='end').  Crisis spans and
phase dates are copied from that notebook (cells "05c" and "05d"); only the colours
and the layout differ.  The metric name (I_tot^RMS) goes in the caption.

Usage: python3 make_fig4.py [scheme] [out_stem]   -> Figure_4_A4.{pdf,svg,png}
  scheme: families (default; blues = structural, orange/red = exogenous, as Fig. 5) | crisis_hues
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
NPZ = (HERE.parents[1] / 'markets' /
       'Results_notebook_overlapping_windows_causal' / 'TICKERS_1985_2_GICS' /
       'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]'
       '_MULTISTART-[True]' / 'sliding_window_12mo_step1mo.npz')
MM = 1 / 25.4
Y_SCALE = 1e-4                         # y axis shown in units of 1e-4

# ── panel a: crisis periods, one hue per crisis (x0 == x1: single-day event) ──────
A_SPANS = [
    (1987.0000, 1987.6438, '#9e9ac8', 'Black Monday boom (Jan – Aug 24 1987)'),
    (1987.6466, 1987.6466, '#54278f', 'Black Monday peak (Aug 25 1987)'),
    (1987.7836, 1987.7973, '#54278f', 'Black Monday crash (Oct 14 – 19 1987)'),
    (1995.6027, 1995.6027, '#2171b5', 'Dot-com start: Netscape IPO (Aug 9 1995)'),
    (1998.7479, 2000.1858, '#9ecae1', 'Dot-com boom (Oct 1998 – Mar 9 2000)'),
    (2000.1885, 2000.1885, '#08306b', 'Dot-com peak (Mar 10 2000)'),
    (2000.1885, 2002.7699, '#4292c6', 'Dot-com bust (Mar 10 2000 – Oct 9 2002)'),
    (2007.6027, 2009.1836, '#41ab5d', 'Global Financial Crisis (Aug 9 2007 – Mar 9 2009)'),
    (2020.1366, 2022.7781, '#df65b0', 'COVID-19 & aftermath (Feb 20 2020 – Oct 12 2022)'),
    (2025.1342, 2025.2658, '#02818a', '2025 tariff crash (Feb 19 – Apr 8 2025)'),
]
A_ALPHA = 0.45
# 'families' scheme (matches Fig. 5): structural crises in blues, exogenous in oranges;
# colours in A_SPANS order
A_COLORS_FAMILIES = ['#9aa9c6', '#08306b', '#08306b',              # Black Monday
                     '#2171b5', '#c6dbef', '#08519c', '#2171b5',   # dot-com
                     '#6baed6',                                    # GFC
                     '#fd8d3c',                                    # COVID-19
                     '#cb181d']                                    # 2025
# span opacity per entry (lines ignore it): GFC drawn stronger so it separates from
# the pale dot-com boom
A_ALPHA_FAMILIES = [0.55, 1, 1, 1, 0.80, 1, 0.50, 0.85, 0.65, 0.75]

# ── panels b, c: crisis phases by role (warm palette, distinct from panel a) ──────
ROLE = {   # colour, alpha (spans) / line style (events)
    'anchor':   ('#525252', '--'),
    'peak':     ('#b2182b', '-.'),
    'bear_end': ('#8c510a', ':'),
    'boom':     ('#fec44f', 0.40),
    'crash':    ('#e34a33', 0.45),
    'infbear':  ('#fdae6b', 0.55),
    'nber':     ('#737373', 0.25),
}
# 'families' scheme: each zoom drawn in the colour family of its crisis, neutral lines
_LINES = {'anchor': ('#525252', '--'), 'peak': ('#252525', '-.'), 'bear_end': ('#737373', ':'),
          'nber': ('#737373', 0.25)}
ROLE_FAMILIES = {
    'b': {**_LINES, 'boom': ('#c6dbef', 0.70), 'crash': ('#4292c6', 0.55)},
    'c': {**_LINES, 'boom': ('#fdd0a2', 0.70), 'crash': ('#e6550d', 0.75),
          'infbear': ('#fdae6b', 0.60)},
}
SCHEMES = {'crisis_hues': dict(a=[c for _, _, c, _ in A_SPANS], alpha=[A_ALPHA] * len(A_SPANS),
                               roles={'b': ROLE, 'c': ROLE}),
           'families': dict(a=A_COLORS_FAMILIES, alpha=A_ALPHA_FAMILIES, roles=ROLE_FAMILIES)}
SCHEME = SCHEMES['families']
CRISES = {
    'b': {'title': 'Global Financial Crisis', 'xlim': (2000, 2018), 'spans': [
        (2003.6000, 2003.6000, 'anchor', 'Macro start: Fed rate 1 % (mid-2003)'),
        (2003.7000, 2007.7753, 'boom', 'Housing boom (mid-2003 – Oct 9 2007)'),
        (2007.6027, 2007.6027, 'peak', 'Trigger: BNP Paribas freeze (Aug 9 2007)'),
        (2007.7753, 2009.1836, 'crash', 'Crash: S&P 500 −57 % (Oct 9 2007 – Mar 9 2009)'),
        (2007.9167, 2009.4167, 'nber', 'NBER recession (Dec 2007 – Jun 2009)'),
        (2009.2192, 2009.2192, 'bear_end', 'Bear-market end: +20 % from trough (Mar 23 2009)'),
        (2013.2712, 2013.2712, 'peak', 'Full price recovery: S&P 500 1,565 (Apr 10 2013)'),
    ]},
    'c': {'title': 'COVID-19 & aftermath', 'xlim': (2019, 2024.5), 'spans': [
        (2020.1338, 2020.1338, 'anchor', 'Bull peak: S&P 500 3,386 (Feb 19 2020)'),
        (2020.1366, 2020.2268, 'crash', 'Crash: −34 % (Feb 20 – Mar 23 2020)'),
        (2020.0833, 2020.2500, 'nber', 'NBER recession (Feb – Apr 2020)'),
        (2020.2685, 2020.2685, 'bear_end', 'Bear-market end: +20 % from trough (Apr 8 2020)'),
        (2020.6311, 2020.6311, 'peak', 'Full price recovery: S&P 500 3,386 (Aug 18 2020)'),
        (2020.6311, 2022.0082, 'boom', 'Recovery boom (Aug 18 2020 – Jan 3 2022)'),
        (2022.0082, 2022.7808, 'infbear', 'Inflation bear: −25 % (Jan 3 – Oct 12 2022)'),
        (2023.4329, 2023.4329, 'bear_end', 'Inflation-bear end: +20 % from trough (Jun 8 2023)'),
        (2024.0534, 2024.0534, 'peak', 'Full recovery above Jan 2022 high (Jan 19 2024)'),
    ]},
}

# ── layout (mm) ───────────────────────────────────────────────────────────────────
FIG_W, COL_W = 180.0, 60.0
AX_L, AX_W = 9.0, 49.0                 # axes left offset / width inside a column
HEAD_H, AX_H = 6.0, 32.0               # header strip above axes / axes height
TICK_H = 8.0                           # rotated year labels below the axes
LEG_H = 27.0                           # legend block
FIG_H = HEAD_H + AX_H + TICK_H + LEG_H
LINE_C, FILL_C = '#252525', '#d9d9d9'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'font.size': 5.5, 'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    'legend.fontsize': 5.0, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


def mm_axes(fig, x, y_top, w, h):
    """Axes placed in mm from the figure's top-left corner."""
    return fig.add_axes([x / FIG_W, 1 - (y_top + h) / FIG_H, w / FIG_W, h / FIG_H])


def plot_series(ax, t, y, xlim):
    m = (t >= xlim[0]) & (t <= xlim[1]) & np.isfinite(y)
    tm, ym = t[m], y[m] / Y_SCALE
    lo, hi = float(ym.min()), float(ym.max())
    pad = 0.08 * (hi - lo)
    ax.fill_between(tm, ym, lo - pad, color=FILL_C, lw=0, zorder=1)
    ax.plot(tm, ym, color=LINE_C, lw=0.8, zorder=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(lo - pad, hi + pad)
    ax.tick_params(axis='x', rotation=45, pad=1)
    for lab in ax.get_xticklabels():
        lab.set_ha('right'); lab.set_rotation_mode('anchor')
    ax.text(0.0, 1.01, r'$\times10^{-4}$', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=5)


def legend_below(fig, x, y_top, handles):
    lax = mm_axes(fig, x, y_top, COL_W - 2, LEG_H - 1)
    lax.set_axis_off()
    lax.legend(handles=handles, loc='upper left', frameon=False, borderaxespad=0,
               handlelength=1.8, handleheight=0.9, labelspacing=0.35,
               handletextpad=0.6)


def panel_a(fig, x0, t, y):
    ax = mm_axes(fig, x0 + AX_L, HEAD_H, AX_W, AX_H)
    xlim = (t[0], t[-1])
    handles = []
    for (a, b, _, lbl), c, alpha in zip(A_SPANS, SCHEME['a'], SCHEME['alpha']):
        if a == b:
            ax.axvline(a, color=c, ls='--', lw=0.7, zorder=3)
            handles.append(mlines.Line2D([], [], color=c, ls='--', lw=0.7, label=lbl))
        else:
            ax.axvspan(a, b, color=c, alpha=alpha, lw=0, zorder=2)
            handles.append(mpatches.Patch(color=c, alpha=alpha, lw=0, label=lbl))
    plot_series(ax, t, y, xlim)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    legend_below(fig, x0 + 1, HEAD_H + AX_H + TICK_H, handles)
    return ax


def panel_zoom(fig, x0, t, y, crisis, letter):
    ax = mm_axes(fig, x0 + AX_L, HEAD_H, AX_W, AX_H)
    lo, hi = crisis['xlim']
    handles, marks = [], []
    for n, (a, b, role, lbl) in enumerate(crisis['spans'], start=1):
        c, style = SCHEME['roles'][letter][role]
        if a == b:
            ax.axvline(a, color=c, ls=style, lw=0.8, zorder=3)
            h = mlines.Line2D([], [], color=c, ls=style, lw=0.8, label=f'{n}  {lbl}')
            xm = a
        else:
            hatch = '/////' if role == 'nber' else None
            ax.axvspan(max(a, lo), min(b, hi), facecolor=c if not hatch else 'none',
                       edgecolor=c if hatch else 'none', hatch=hatch, alpha=style,
                       lw=0, zorder=2)
            h = mpatches.Patch(facecolor=c if not hatch else 'none',
                               edgecolor=c if hatch else 'none', hatch=hatch,
                               alpha=style, lw=0, label=f'{n}  {lbl}')
            xm = (max(a, lo) + min(b, hi)) / 2 if b - a > 1 else a
        handles.append(h)
        marks.append((xm, n, c))
    plot_series(ax, t, y, crisis['xlim'])
    ax.xaxis.set_major_locator(MultipleLocator(2 if hi - lo > 10 else 1))
    # phase numbers along the top of the axes, staggered when events crowd together
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    min_dx = 0.045 * (hi - lo)
    placed = []
    for xm, n, c in marks:                       # in phase order: crowded stacks read 1, 2, ...
        level = 0
        while any(abs(xm - px) < min_dx and pl == level for px, pl in placed):
            level += 1
        placed.append((xm, level))
        ax.text(xm, 0.965 - 0.075 * level, str(n), transform=tr, ha='center', va='top',
                fontsize=5, fontweight='bold', color='black', zorder=6,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec=c, lw=0.5))
    legend_below(fig, x0 + 1, HEAD_H + AX_H + TICK_H, handles)
    return ax


def main(scheme='families', out_stem=None):
    global SCHEME
    SCHEME = SCHEMES[scheme]
    out = Path(out_stem) if out_stem else HERE / 'Figure_4_A4'
    d = np.load(NPZ)
    t = np.asarray(d['window_ends'], dtype=float)
    y = np.asarray(d['gm_I_total_rms'], dtype=float)
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
    heads = {'a': 'Full record', 'b': CRISES['b']['title'], 'c': CRISES['c']['title']}
    for k, letter in enumerate('abc'):
        x0 = k * COL_W
        if letter == 'a':
            ax = panel_a(fig, x0, t, y)
        else:
            ax = panel_zoom(fig, x0, t, y, CRISES[letter], letter)
        fig.text(x0 / FIG_W, 1 - 0.5 / FIG_H, letter, ha='left', va='top',
                 fontsize=9, fontweight='bold')
        fig.text((x0 + AX_L + AX_W / 2) / FIG_W, 1 - 0.8 / FIG_H, heads[letter],
                 ha='center', va='top', fontsize=7, fontweight='bold')
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out.with_suffix(f'.{ext}'), dpi=300)
    print(f'{out.name} ({scheme}): {FIG_W:.0f} x {FIG_H:.0f} mm')


if __name__ == '__main__':
    main(*sys.argv[1:])
