"""Figure 5: node-level crisis precursors and resilience in the 1985 market panel.

  a  top-8 precursor tickers: per-crisis z of the I_self rise before the crash
  b  top-8 resilient tickers: per-crisis z of the (negated) I_self rise during the crash
     (bars per crisis, pale bar = mean over crises)
  c  market-wide aggregate precursor rise per crisis
  d  breadth: fraction of nodes with a positive precursor rise
     (c, d: n = 5 crises, descriptive; the dispersion ratio is left to the SM)

Scores are recomputed with node_crisis_influence.run() and
app_structural_vs_exogenous_precursor.run() on the 12-month / 1-month-step run, with
the Node_Crisis_Influence notebook settings (precursor 3 mo, baseline 24 mo, top 8).
Crises ordered structural -> exogenous; structural crises in blues, exogenous shocks in
oranges (scheme 'families'; other schemes kept in SCHEMES).

Usage: python3 make_fig5.py [scheme] [out_stem]   -> Figure_5_A4.{pdf,svg,png}
  scheme: families (default) | outlined | accent_grey | okabe_ito (see SCHEMES)
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MKT = HERE.parents[1] / 'markets'
NPZ = (MKT / 'Results_notebook_overlapping_windows_causal' / 'TICKERS_1985_2_GICS' /
       'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]'
       '_MULTISTART-[True]' / 'sliding_window_12mo_step1mo.npz')
sys.path.insert(0, str(MKT))
import node_crisis_influence as nci                       # noqa: E402
import app_structural_vs_exogenous_precursor as sve       # noqa: E402

_spec = importlib.util.spec_from_file_location('lfd', MKT / '0_load_financial_data.py')
_lfd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lfd)
SECTOR = _lfd.SECTOR_MAP

PRECURSOR_MONTHS, BASELINE_MONTHS, TOP_N = 3.0, 24.0, 8
MM = 1 / 25.4
FIG_W, FIG_H = 180.0, 118.0
# crisis order (structural first) and legend label
CRISES = [
    ('black_monday_1987', 'Black Monday 1987'),
    ('dot_com_2000', 'Dot-com bust'),
    ('gfc_2008', 'Global Financial Crisis'),
    ('covid_2020', 'COVID-19 crash'),
    ('tariff_2025', '2025 tariff crash'),
]
EDGE_C = '#252525'
# colour schemes: one colour per crisis (in CRISES order), how exogenous bars are
# muted (alpha), whether structural bars are outlined, the mean-bar style, legend note
SCHEMES = {
    'outlined': dict(colors=['#54278f', '#4292c6', '#41ab5d', '#f16913', '#cb181d'],
                     exo_alpha=0.45, outline=True, mean='grey',
                     note='outlined: structural (endogenous) crises   ·   muted: exogenous shocks'),
    'families': dict(colors=['#08306b', '#2171b5', '#6baed6', '#fd8d3c', '#cb181d'],
                     exo_alpha=1.0, outline=False, mean='grey',
                     note='blues: structural (endogenous) crises   ·   orange/red: exogenous shocks'),
    'accent_grey': dict(colors=['#0072b2', '#56b4e9', '#009e73', '#636363', '#bdbdbd'],
                        exo_alpha=1.0, outline=False, mean='hollow',
                        note='coloured: structural (endogenous) crises   ·   grey: exogenous shocks'),
    'okabe_ito': dict(colors=['#0072b2', '#56b4e9', '#009e73', '#e69f00', '#d55e00'],
                      exo_alpha=1.0, outline=False, mean='grey',
                      note='blue/green: structural (endogenous) crises   ·   '
                           'orange: exogenous shocks'),
}
SCHEME = SCHEMES['families']
MEAN_C = '#bdbdbd'
SECTOR_SHORT = {
    'Communication Services': 'Comm.', 'Consumer Discretionary': 'Cons. disc.',
    'Consumer Staples': 'Cons. stap.', 'Energy': 'Energy', 'Financials': 'Fin.',
    'Health Care': 'Health', 'Industrials': 'Ind.', 'Information Technology': 'IT',
    'Materials': 'Mat.', 'Real Estate': 'Real est.', 'Utilities': 'Util.',
}
TITLES = {'a': 'Precursors: rise before the crash',
          'b': 'Resilient: smallest rise during the crash'}
XLAB = {'a': r'precursor $z$', 'b': r'resilience $z$'}
C_METRICS = [
    ('aggregate_precursor_rise', 'aggregate precursor rise\n(market-mean $I_{\\mathrm{self}}$)', 0.0),
    ('breadth_positive_frac', 'breadth\n(fraction of nodes rising)', 0.5),
]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 5.5,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 0, 'axes.titlesize': 6.5,
    'legend.fontsize': 5.5, 'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})


def exogenous(key):
    return sve.CRISIS_ORIGIN[key]['origin'] == 'exogenous'


def load():
    summary, profiles = nci.run(str(NPZ), PRECURSOR_MONTHS, BASELINE_MONTHS, top_n=TOP_N)
    names = list(summary['node'])
    panels = {}
    for key, score, zkey, sign in [('a', 'precursor_score', 'precursor_z', 1.0),
                                   ('b', 'resilience_score', 'sensitivity_z', -1.0)]:
        top = summary.sort_values(score, ascending=False).head(TOP_N)
        idx = [names.index(n) for n in top['node']]
        z = np.array([sign * profiles[c][zkey][idx] for c, _ in CRISES])   # crises x nodes
        labels = [f'{n}  ({SECTOR_SHORT.get(SECTOR.get(n, ""), "?")})' for n in top['node']]
        panels[key] = dict(labels=labels, z=z, mean=top[score].to_numpy())
    sv = sve.run(str(NPZ), PRECURSOR_MONTHS, BASELINE_MONTHS, out_dir=None, save_plot=False)
    return panels, sv.set_index('crisis')


def mm_axes(fig, x, y_top, w, h):
    """Axes placed in mm from the figure's top-left corner."""
    return fig.add_axes([x / FIG_W, 1 - (y_top + h) / FIG_H, w / FIG_W, h / FIG_H])


def color_of(key):
    return SCHEME['colors'][[c for c, _ in CRISES].index(key)]


def bar_kw(key):
    color = color_of(key)
    if exogenous(key):
        return dict(facecolor=matplotlib.colors.to_rgba(color, SCHEME['exo_alpha']), lw=0)
    if SCHEME['outline']:
        return dict(facecolor=color, edgecolor=EDGE_C, lw=0.4)
    return dict(facecolor=color, lw=0)


def mean_kw():
    if SCHEME['mean'] == 'hollow':
        return dict(facecolor='none', edgecolor='black', lw=0.6)
    return dict(facecolor=matplotlib.colors.to_rgba(MEAN_C, 0.55), lw=0)


def bar_panel(ax, p, key):
    n = len(p['labels'])
    y = np.arange(n)[::-1]
    row_h = 0.8
    sub_h = row_h / len(CRISES)
    off = (np.arange(len(CRISES)) - (len(CRISES) - 1) / 2) * sub_h
    ax.barh(y, p['mean'], height=row_h, zorder=1 if SCHEME['mean'] == 'grey' else 4,
            **mean_kw())
    for j, (c, _) in enumerate(CRISES):
        ax.barh(y - off[j], p['z'][j], height=sub_h * 0.9, zorder=2, **bar_kw(c))
    ax.axvline(0, color='black', lw=0.5, zorder=3)
    ax.set_yticks(y, p['labels'])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(XLAB[key])
    ax.set_title(TITLES[key], fontweight='bold', loc='left')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def strip_panel(ax, sv, metric, title, ref):
    for j, (c, _) in enumerate(CRISES):
        lab = nci.CRISES[c]['label']
        v = float(sv.loc[lab, metric]) if lab in sv.index else np.nan
        ax.bar(j, v, width=0.7, zorder=2, **bar_kw(c))
    ax.axhline(ref, color='0.3', lw=0.5, zorder=3)
    ax.axvline(2.5, color='0.3', lw=0.5, ls=':', zorder=3)
    ax.set_xticks([])
    ax.set_title(title, fontsize=5.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def letter(fig, x_mm, y_mm, s):
    fig.text(x_mm / FIG_W, 1 - y_mm / FIG_H, s, fontsize=9, fontweight='bold',
             ha='left', va='top')


def main(scheme='families', out_stem=None):
    global SCHEME
    SCHEME = SCHEMES[scheme]
    out = Path(out_stem) if out_stem else HERE / 'Figure_5_A4'
    panels, sv = load()
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
    for k, (key, x0) in enumerate([('a', 24.0), ('b', 115.0)]):
        bar_panel(mm_axes(fig, x0, 6.0, 60.0, 50.0), panels[key], key)
        letter(fig, 0.0 if key == 'a' else 91.0, 0.5, key)
    handles = [mpatches.Patch(label=lbl, **bar_kw(c)) for c, lbl in CRISES]
    handles.append(mpatches.Patch(label='mean over crises', **mean_kw()))
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 1 - 67.5 / FIG_H),
               ncol=6, frameon=False, columnspacing=1.4, handlelength=1.6,
               handletextpad=0.4)
    fig.text(0.5, 1 - 72 / FIG_H, SCHEME['note'], ha='center', va='center', fontsize=5,
             color='0.3')
    for (metric, title, ref), x0, lab in zip(C_METRICS, (24.0, 115.0), 'cd'):
        strip_panel(mm_axes(fig, x0, 88.0, 60.0, 26.0), sv, metric, title, ref)
        letter(fig, 0.0 if lab == 'c' else 91.0, 78.0, lab)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out.with_suffix(f'.{ext}'), dpi=300)
    print(f'{out.name} ({scheme}): {FIG_W:.0f} x {FIG_H:.0f} mm')


if __name__ == '__main__':
    main(*sys.argv[1:])
