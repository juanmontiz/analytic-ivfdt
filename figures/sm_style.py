"""Shared style and data paths for the Supplementary Material figures (Figure_SM_N/).

Same conventions as the main figures: DejaVu Sans for text and math, 180 mm wide,
5-7 pt text, 9 pt bold panel letters, colour bars with extreme labels only.
Condition colours follow Fig. 2: N3 orange, W blue, HCP conditions in shades of
Reds (REST1 lightest), tasks ordered by increasing median I_tot^RMS.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]                 # repository root
HCP_DIR = ROOT / 'neuro_HCP'
WS_DIR = ROOT / 'neuro_WakeSleep'
MARKETS_DIR = ROOT / 'markets'

# W/N3 subjects ringed in the SM figures: large global signal jumps (burst frames,
# 01_stationarity_checks/secondary_tests) in more than this fraction of the run
BURST_FRAC = 0.03

FIG_W = 180.0                                               # mm, double column
MM = 1 / 25.4

# order of Fig. 2 (non-REST1 tasks by increasing median I_tot^RMS)
HCP_TASKS = ['REST1', 'LANGUAGE', 'RELATIONAL', 'WM', 'EMOTION', 'GAMBLING', 'MOTOR', 'SOCIAL']
HCP_SHORT = {'REST1': 'REST1', 'LANGUAGE': 'LANG', 'RELATIONAL': 'REL', 'WM': 'WM',
             'EMOTION': 'EMO', 'GAMBLING': 'GAMB', 'MOTOR': 'MOT', 'SOCIAL': 'SOC'}
WS_STATES = ['W', 'N3']
_reds = plt.get_cmap('Reds')(np.linspace(0.35, 0.9, len(HCP_TASKS)))
COLORS = {t: tuple(c) for t, c in zip(HCP_TASKS, _reds)}
COLORS.update({'W': matplotlib.colors.to_rgba('tab:blue'),
               'N3': matplotlib.colors.to_rgba('tab:orange')})

RC = {
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 5.5,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'axes.titlesize': 6.5,
    'axes.labelsize': 5.5, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    'legend.fontsize': 5.5, 'legend.frameon': False, 'pdf.fonttype': 42,
    'svg.fonttype': 'none', 'lines.linewidth': 0.8,
}
plt.rcParams.update(RC)


class MMFigure:
    """Figure whose axes are placed in mm from the top-left corner."""

    def __init__(self, height, width=FIG_W):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width * MM, height * MM))

    def axes(self, x, y_top, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y_top + h) / self.h,
                                  w / self.w, h / self.h], **kw)

    def letter(self, x, y, s):
        self.fig.text(x / self.w, 1 - y / self.h, s, fontsize=9, fontweight='bold',
                      ha='left', va='top')

    def text(self, x, y, s, **kw):
        kw.setdefault('ha', 'left')
        kw.setdefault('va', 'top')
        self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def save(self, stem, dpi=600):
        for ext in ('pdf', 'svg'):
            self.fig.savefig(f'{stem}.{ext}')
        self.fig.savefig(f'{stem}.png', dpi=dpi)


def despine(ax, left=False):
    for s in ('top', 'right') + (('left',) if left else ()):
        ax.spines[s].set_visible(False)


def minmax_colorbar(fig, cax, mappable, vmin, vmax, label=None, zero=False, fmt='{:g}'):
    """Colour bar showing only the extreme labels (plus 0 on signed scales)."""
    cb = fig.colorbar(mappable, cax=cax)
    ticks = [vmin, 0, vmax] if zero else [vmin, vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([fmt.format(t) for t in ticks])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5)
    if label:
        cb.set_label(label, labelpad=1)
    return cb


def half_violin(ax, x, v, side, face, edge='black', width=0.36, points=False, seed=1):
    """Half violin at x (side -1: left, +1: right) with median tick and IQR bar.

    Gaussian KDE (Scott bandwidth) cut at the data range, scaled to `width` at its
    maximum.  With points=True (small samples) the subjects are drawn as dots on the
    same side."""
    from scipy.stats import gaussian_kde
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    y = np.linspace(v.min(), v.max(), 200)
    dens = gaussian_kde(v)(y)
    xs = x + side * width * dens / dens.max()
    ax.fill_betweenx(y, x, xs, facecolor=face, edgecolor='none', zorder=2)
    ax.plot(xs, y, color=edge, lw=0.4, zorder=2.1)
    ax.plot([x, x], [v.min(), v.max()], color=edge, lw=0.4, zorder=2.1)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    xi = x + side * 0.035
    ax.vlines(xi, q1, q3, color='black', lw=1.1, zorder=3)
    ax.hlines(med, x, x + side * 0.6 * width, color='black', lw=0.7, zorder=3)
    if points:
        rng = np.random.default_rng(seed)
        ax.scatter(x + side * rng.uniform(0.1, 0.3, v.size) * width / 0.36, v, s=1.2,
                   color='0.15', lw=0, zorder=4)


def violin(ax, x, v, face, edge='black', width=0.16):
    """Full violin at x (half-width `width` at the density maximum), Gaussian KDE cut at
    the data range, with IQR bar and median tick. For large samples (HCP)."""
    from scipy.stats import gaussian_kde
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    y = np.linspace(v.min(), v.max(), 200)
    dens = gaussian_kde(v)(y)
    w = width * dens / dens.max()
    ax.fill_betweenx(y, x - w, x + w, facecolor=face, edgecolor=edge, lw=0.4, zorder=2)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.vlines(x, q1, q3, color='black', lw=1.2, zorder=3)
    ax.hlines(med, x - 0.55 * width, x + 0.55 * width, color='black', lw=0.7, zorder=3)


def box(ax, x, v, face, edge='black', width=0.26, points=True, seed=1, highlight=None):
    """Box (IQR, median, whiskers 5-95 %) with every subject as a dot. For small
    samples (W/N3), where a density estimate would not be representative."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    hl = np.zeros(v.size, bool) if highlight is None else np.asarray(highlight, bool)
    v, hl = v[ok], hl[ok]
    bp = ax.boxplot([v], positions=[x], widths=width, whis=(5, 95), showfliers=False,
                    patch_artist=True, medianprops=dict(color='black', lw=0.7),
                    whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                    boxprops=dict(lw=0.4))
    bp['boxes'][0].set_facecolor(face)
    bp['boxes'][0].set_edgecolor(edge)
    if points:
        rng = np.random.default_rng(seed)
        xs = x + rng.uniform(-0.06, 0.06, v.size)
        ax.scatter(xs, v, s=1.2, color='0.15', lw=0, zorder=3)
        if hl.any():                      # ring flagged subjects
            ax.scatter(xs[hl], v[hl], s=9, facecolor='none', edgecolor='black', lw=0.5,
                       zorder=4)
