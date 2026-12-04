"""Figure 1: the method in three panels.

  a  model: a 6-node OU network with directed, asymmetric couplings (the off-diagonal part
     of Gamma), beyond nearest neighbours and with uncoupled pairs; no current drawn here
  -> chain: Gamma and Q give V_inf, J_ss and I_inf
  b  readouts: I_sym and I_skew (magnitude), J~_ss and its graph (direction). The flux graph
     is a separate network: flux also links uncoupled nodes (dashed)
  c  from the fit to the reported quantities, without numerical values

Conventions: coupling arrow j -> i if C_ij > 0 (Gamma = leak*I - C); flux arrow i -> j if
J~_ss,ij > 0. Q is isotropic, so the current comes only from the asymmetry of C.
Usage: python3 make_fig1.py [out_stem]   -> Figure_1.{pdf,svg,png} in this folder
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.linalg import solve_continuous_lyapunov

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # repository root (location of the saved IV-FDT metrics)
MM = 1 / 25.4
FIG_W, FIG_H = 180.0, 106.0
FS, FS_S, FS_T, FS_L = 7.0, 6.3, 7.6, 9.0
C_TXT, C_GREY = '#1a1a1a', '0.40'
C_DIR = '#c03a2b'        # direction / probability current
C_MAG = '#2c6e9b'        # magnitude
C_MODEL = '#3a5a78'      # model / closed form
C_APP = '0.45'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': FS,
    'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})

# ── demonstrative network ───────────────────────────────────────────────────────────
D, LEAK, SIGMA2 = 6, 1.4, 0.1
# (source, target, weight), 1-based
COUPLINGS = [(1, 2, 0.9), (2, 1, 0.3), (2, 3, 0.7), (3, 4, 0.8), (4, 3, 0.4), (4, 5, 0.3),
             (5, 6, 0.8), (6, 1, 0.6), (1, 6, 0.2), (1, 4, 0.5), (5, 2, 0.6), (2, 5, 0.2),
             (3, 6, 0.4)]


def drift():
    C = np.zeros((D, D))
    for src, tgt, w in COUPLINGS:
        C[tgt - 1, src - 1] = w
    return LEAK * np.eye(D) - C, C


def ivfdt(G, Q):
    V = solve_continuous_lyapunov(G, Q)
    J = 0.5 * (G @ V - V @ G.T)
    I = V - 0.5 * np.linalg.solve(G, Q)
    S = np.diag(1 / np.sqrt(np.diag(V)))
    Iv, Jt = S @ I @ S, S @ J @ S
    return dict(V=V, J=J, I=I, Iv=Iv, Jt=Jt, sym=0.5 * (Iv + Iv.T), skew=0.5 * (Iv - Iv.T))


GAM, CPL = drift()
Q = SIGMA2 * np.eye(D)
NE = ivfdt(GAM, Q)
RHO = np.linalg.norm(NE['skew']) / (np.linalg.norm(NE['skew']) + np.linalg.norm(NE['sym']))
UNCOUPLED = (CPL == 0) & (CPL.T == 0) & ~np.eye(D, dtype=bool)
# checks: stable drift, closed form, antisymmetry, flux on uncoupled pairs, zero current if symmetric
assert np.linalg.eigvals(GAM).real.min() > 0
assert np.allclose(NE['I'], np.linalg.solve(GAM, NE['J']))
assert np.allclose(NE['Jt'], -NE['Jt'].T)
assert np.abs(NE['Jt'][UNCOUPLED]).max() > 0.05 * np.abs(NE['Jt']).max()
_SYM = ivfdt(LEAK * np.eye(D) - 0.5 * (CPL + CPL.T), Q)
assert np.allclose(_SYM['J'], 0)


# ── helpers (canvas in mm, y downwards) ─────────────────────────────────────────────
def canvas():
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(FIG_H, 0)
    ax.set_axis_off()
    return fig, ax


def sub_axes(fig, x, y, w, h):
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H])


def panel_title(ax, x, y, letter, text):
    ax.text(x, y, letter, fontsize=FS_L, fontweight='bold', va='top', ha='left')
    ax.text(x + 4.0, y + 0.5, text, fontsize=FS_T, fontweight='bold', va='top', color=C_TXT)


def hexagon(cx, cy, r):
    t = np.pi / 2 - 2 * np.pi * np.arange(D) / D
    return np.column_stack([cx + r * np.cos(t), cy - r * np.sin(t)])


def nodes(ax, p, r=2.1):
    for i, (x, y) in enumerate(p):
        ax.add_patch(mpatches.Circle((x, y), r, fc='white', ec=C_TXT, lw=0.7, zorder=5))
        ax.text(x, y + 0.1, str(i + 1), ha='center', va='center', fontsize=FS_S - 0.6, zorder=6)


def arrow(ax, a, b, lw, color, rad=0.0, ls='-', ms=5.0, shrink=6.6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color,
                                 linestyle=ls, shrinkA=shrink, shrinkB=shrink, zorder=3,
                                 connectionstyle=f'arc3,rad={rad}'))


def heat(fig, M, x, y, s, vmax):
    a = sub_axes(fig, x, y, s, s)
    im = a.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')
    a.set_xticks(range(D))
    a.set_yticks(range(D))
    a.set_xticklabels([str(i + 1) for i in range(D)], fontsize=FS_S - 1.2)
    a.set_yticklabels([str(i + 1) for i in range(D)], fontsize=FS_S - 1.2)
    a.tick_params(length=1.2, width=0.4, pad=1)
    for sp in a.spines.values():
        sp.set_linewidth(0.4)
    return im


def hbar(fig, im, x, y, w, h):
    cax = sub_axes(fig, x, y, w, h)
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.2, width=0.4, labelsize=FS_S - 0.6, pad=1)
    lo, hi = im.get_clim()
    cb.set_ticks([lo, 0, hi])
    cb.set_ticklabels(['−', '0', '+'])


RAD = 0.18       # curvature of every arrow in the two network graphs


# ── panel a: model ──────────────────────────────────────────────────────────────────
def panel_a(ax, x0, y0, w):
    panel_title(ax, x0, y0, 'a', 'Linear Langevin system')
    cx = x0 + w / 2
    p = hexagon(cx, y0 + 23.0, 13.5)
    wmax = CPL.max()
    for src, tgt, c in COUPLINGS:
        # same curvature for all: reciprocal pairs give two separate arcs
        arrow(ax, p[src - 1], p[tgt - 1], 0.35 + 1.35 * c / wmax, C_MODEL, rad=RAD)
    nodes(ax, p)
    ax.text(cx, y0 + 44.0, r'$\dot{\mathbf{x}}=-\mathbf{\Gamma}\mathbf{x}+\boldsymbol{\eta}(t)$',
            ha='center', va='center', fontsize=FS_T)
    ax.text(cx, y0 + 49.0, r'$\langle\boldsymbol{\eta}\boldsymbol{\eta}^{\top}\rangle=\mathbf{Q}\,\delta(t-s)$',
            ha='center', va='center', fontsize=FS_S, color=C_TXT)
    ax.text(cx, y0 + 54.0, 'arrows: directed couplings in ' + r'$\mathbf{\Gamma}$',
            ha='center', va='center', fontsize=FS_S - 0.4, color=C_GREY)


# ── transition a -> b ───────────────────────────────────────────────────────────────
# last box of the chain: one form, or both equivalent forms
I_FORMS = {'short': r'$\mathbf{I}_\infty=\mathbf{\Gamma}^{-1}\mathbf{J}_{ss}$',
           'both': r'$\mathbf{I}_\infty=\mathcal{V}_\infty-\frac{1}{2}\mathbf{\Gamma}^{-1}\mathbf{Q}=\mathbf{\Gamma}^{-1}\mathbf{J}_{ss}$'}
I_FORM = 'both'


def chain(ax, x0, y0, w):
    cx = x0 + w / 2
    steps = [r'$\mathbf{\Gamma},\ \mathbf{Q}$',
             r'$\mathbf{\Gamma}\mathcal{V}_\infty+\mathcal{V}_\infty\mathbf{\Gamma}^{\top}=\mathbf{Q}$',
             r'$\mathbf{J}_{ss}=\frac{1}{2}(\mathbf{\Gamma}\mathcal{V}_\infty-\mathcal{V}_\infty\mathbf{\Gamma}^{\top})$',
             I_FORMS[I_FORM]]
    titles = ['drift and noise', 'stationary covariance', 'steady-state current',
              'integral FDT violation']
    ys = [y0 + 9.0, y0 + 21.0, y0 + 33.0, y0 + 45.0]
    for k, (t, y) in enumerate(zip(steps, ys)):
        last = k == len(steps) - 1
        ax.text(cx, y - 2.5, titles[k], ha='center', va='center', zorder=3,
                fontsize=FS_S - 1.0, color=C_MODEL if last else C_GREY,
                fontweight='bold' if last else 'normal')
        y = y + 1.1
        ax.add_patch(mpatches.FancyBboxPatch((x0 + 0.8, y - 5.0), w - 1.6, 8.8,
                                             boxstyle='round,pad=0,rounding_size=1.2',
                                             fc='#e8eef4' if last else 'white',
                                             ec=C_MODEL, lw=0.9 if last else 0.5, zorder=2))
        ax.text(cx, y, t, ha='center', va='center', color=C_MODEL if last else C_TXT, zorder=3,
                fontsize=(FS_S - 0.3 if I_FORM == 'both' else FS + 0.4) if last
                else (FS + 0.4 if k == 0 else FS_S - 0.5))
        if k < 3:
            ax.add_patch(FancyArrowPatch((cx, y + 3.9), (cx, ys[k + 1] + 1.1 - 5.1), arrowstyle='-|>',
                                         mutation_scale=6, lw=0.7, color=C_MODEL, shrinkA=0, shrinkB=0))
    ax.text(cx, y0 + 53.0, 'zero iff detailed balance', ha='center', va='center',
            fontsize=FS_S - 0.4, color=C_GREY)


def big_arrow(ax, x, y, w):
    ax.add_patch(FancyArrowPatch((x, y), (x + w, y), arrowstyle='-|>', mutation_scale=9, lw=1.2,
                                 color=C_MODEL, shrinkA=0, shrinkB=0))


# Chord curvature signs of the flux graph (0-based i -> j), chosen by exhaustive search over the
# signs to maximise the smallest angle between two chord ends at a node.
CHORD_SIGN = {(0, 2): -1, (0, 3): 1, (1, 3): -1, (1, 5): 1, (2, 5): 1, (4, 0): -1,
              (4, 1): 1, (4, 2): 1, (5, 3): 1}


def flux_rad(p, i, j):
    """Curvature of a flux arrow: neighbours bow outwards; chords use CHORD_SIGN."""
    sep = min((i - j) % D, (j - i) % D)
    if sep > 1:
        return CHORD_SIGN[(i, j)] * (0.26 if sep == 2 else 0.14)
    dx, dy = p[j, 0] - p[i, 0], -(p[j, 1] - p[i, 1])         # display axes: y upwards
    c = p.mean(0)
    mx, my = 0.5 * (p[i, 0] + p[j, 0]) - c[0], -(0.5 * (p[i, 1] + p[j, 1]) - c[1])
    return np.sign(mx * dy - my * dx) * 0.24                 # arc3: control = mid + rad*(dy, -dx)


# ── panel b: readouts ───────────────────────────────────────────────────────────────
def panel_b(fig, ax, x0, y0):
    panel_title(ax, x0, y0, 'b', 'Readouts')
    s, gap = 18.5, 4.5
    yh = y0 + 12.0
    xs = [x0 + 3.5, x0 + 3.5 + s + gap, x0 + 3.5 + 2 * (s + gap)]
    vmax = max(np.abs(NE['sym']).max(), np.abs(NE['skew']).max())
    im_i = heat(fig, NE['sym'], xs[0], yh, s, vmax)
    heat(fig, NE['skew'], xs[1], yh, s, vmax)
    im_j = heat(fig, NE['Jt'], xs[2], yh, s, np.abs(NE['Jt']).max())
    for xi, lab, col in [(xs[0], r'$\mathbf{I}^{\mathrm{sym}}$', C_MAG),
                         (xs[1], r'$\mathbf{I}^{\mathrm{skew}}$', C_MAG),
                         (xs[2], r'$\tilde{\mathbf{J}}_{ss}$', C_DIR)]:
        ax.text(xi + s / 2, yh - 1.6, lab, ha='center', va='bottom', fontsize=FS, color=col)
    hbar(fig, im_i, xs[0], yh + s + 4.6, 2 * s + gap, 1.5)
    hbar(fig, im_j, xs[2], yh + s + 4.6, s, 1.5)
    # graph of the current
    cx = xs[2] + s + 3.0 + 12.0
    p = hexagon(cx, yh + s / 2, 10.4)
    jmax = np.abs(NE['Jt']).max()
    for i in range(D):
        for j in range(D):
            if NE['Jt'][i, j] > 0:
                arrow(ax, p[i], p[j], 0.3 + 1.4 * NE['Jt'][i, j] / jmax, C_DIR, rad=flux_rad(p, i, j),
                      ls=(0, (2.2, 1.6)) if UNCOUPLED[i, j] else '-', ms=4.4, shrink=6.4)
    nodes(ax, p, r=1.7)
    ax.text(cx, yh + s + 5.4, 'dashed: uncoupled pairs', ha='center', va='center',
            fontsize=FS_S - 0.4, color=C_GREY)
    # readouts
    xm = xs[0] + s + gap / 2
    ax.text(xm, y0 + 46.5, 'magnitude', ha='center', va='center', fontsize=FS, fontweight='bold', color=C_MAG)
    ax.text(xm, y0 + 51.8, r'$\mathbf{I}^{(\mathrm{var})}_\infty=\mathbf{I}^{\mathrm{sym}}+\mathbf{I}^{\mathrm{skew}}$',
            ha='center', va='center', fontsize=FS_S)
    ax.text(xm, y0 + 57.0, r'$\rho_{\mathrm{brk}}=\|\mathbf{I}^{\mathrm{skew}}\|_F/(\|\mathbf{I}^{\mathrm{skew}}\|_F'
            r'+\|\mathbf{I}^{\mathrm{sym}}\|_F)$', ha='center', va='center', fontsize=FS_S)
    xd = (xs[2] + cx + 12.0) / 2
    ax.text(xd, y0 + 46.5, 'direction', ha='center', va='center', fontsize=FS, fontweight='bold', color=C_DIR)
    ax.text(xd, y0 + 51.8, 'exactly antisymmetric;', ha='center', va='center', fontsize=FS_S)
    ax.text(xd, y0 + 57.0, r'its sign is the flow ($i\to j$ if $>0$)', ha='center', va='center', fontsize=FS_S)


# ── panel c: from the fit to the reported quantities ────────────────────────────────
HCP_DIR = 'neuro_HCP/FDT_Metrics_HCP/Subjects'
WS_DIR = 'neuro_WakeSleep/FDT_Metrics_WakeSleep/Subjects'


def rho_per_subject(subdir, tag):
    """Per-subject rho_brk from the saved variance-normalised IV-FDT matrices (dimensionless)."""
    import scipy.io as sio
    files = sorted((ROOT / subdir).glob(f'*{tag}*'))
    M = sio.loadmat(files[0], squeeze_me=True)['I_inf_var_matrix_sub']
    T = np.swapaxes(M, 1, 2)
    ns = np.sqrt(((0.5 * (M - T)) ** 2).sum((1, 2)))
    ny = np.sqrt(((0.5 * (M + T)) ** 2).sum((1, 2)))
    return ns / (ns + ny)


def glyph_series(ax, x, y, w, h):
    rng = np.random.default_rng(0)
    n, dt = 440, 0.05
    X = np.zeros((n, D))
    L = np.linalg.cholesky(Q)
    for k in range(n - 1):
        X[k + 1] = X[k] - GAM @ X[k] * dt + np.sqrt(dt) * (L @ rng.standard_normal(D))
    X = X[40:]
    # four of the six nodes (1-4), blue and orange/red
    for m, (node, col) in enumerate([(0, C_MAG), (1, '#e08a2e'), (2, '#6fa8cf'), (3, C_DIR)]):
        z = (X[:, node] - X[:, node].mean()) / X[:, node].std()
        ax.plot(x + np.linspace(0, w, len(z)), y + 0.6 + h * (0.12 + 0.27 * m) - 0.055 * h * z,
                color=col, lw=0.5)
    ax.text(x, y - 1.6, 'unperturbed time series', fontsize=FS_S - 0.6, color=C_GREY, va='center')


def glyph_branches(ax, x, y, w, h):
    """I_inf, J~_ss and chi_inf come from the same Gamma and Q."""
    bx, yc = x + 6.5, y + h / 2
    ax.add_patch(mpatches.FancyBboxPatch((x + 1.0, yc - 3.2), 11.0, 6.4, fc='white', ec=C_MODEL, lw=0.6,
                                         boxstyle='round,pad=0,rounding_size=1.0'))
    ax.text(bx, yc, r'$\mathbf{\Gamma},\mathbf{Q}$', ha='center', va='center', fontsize=FS_S)
    for dy, lab, col in [(-4.6, r'$\mathbf{I}_\infty$  magnitude', C_MAG),
                         (0.0, r'$\tilde{\mathbf{J}}_{ss}$  direction', C_DIR),
                         (4.6, r'$\boldsymbol{\chi}_\infty$  response', C_APP)]:
        ax.add_patch(FancyArrowPatch((x + 12.4, yc + dy * 0.35), (x + 19.0, yc + dy), arrowstyle='-|>',
                                     mutation_scale=5, lw=0.7, color=col, shrinkA=0, shrinkB=0))
        ax.text(x + 20.2, yc + dy, lab, ha='left', va='center', fontsize=FS_S, color=col)


def glyph_share(ax, x, y, w, h):
    yb = y + h / 2 - 1.6
    ax.add_patch(mpatches.Rectangle((x, yb), w, 3.2, fc='#cfdde8', ec='none'))
    ax.add_patch(mpatches.Rectangle((x, yb), w * RHO, 3.2, fc=C_MAG, ec='none'))
    ax.text(x + w * RHO / 2, yb - 2.2, 'skew', ha='center', va='center', fontsize=FS_S - 0.4, color=C_MAG)
    ax.text(x + w * (1 + RHO) / 2, yb - 2.2, 'sym', ha='center', va='center', fontsize=FS_S - 0.4, color=C_GREY)
    ax.text(x + w / 2, yb + 5.6, r'directional share $\rho_{\mathrm{brk}}$', ha='center', va='center',
            fontsize=FS_S - 0.4, color=C_GREY)


def glyph_subjects(ax, x, y, w, h):
    groups = [('REST1', rho_per_subject(HCP_DIR, '_REST1_'), C_MAG),
              ('SOCIAL', rho_per_subject(HCP_DIR, '_SOCIAL_'), C_MAG),
              ('W', rho_per_subject(WS_DIR, '_W_'), C_DIR),
              ('N3', rho_per_subject(WS_DIR, '_N3_'), C_DIR)]
    rng = np.random.default_rng(0)
    ymax = max(g[1].max() for g in groups)
    ax.plot([x, x + w], [y + h, y + h], color='0.6', lw=0.4)
    ax.text(x, y - 1.6, r'per-subject $\rho_{\mathrm{brk}}$', fontsize=FS_S - 0.6, color=C_GREY, va='center')
    for i, (lab, vals, col) in enumerate(groups):
        xc = x + (i + 0.5) * w / 4
        ax.scatter(xc + rng.uniform(-0.9, 0.9, len(vals)), y + h - vals / ymax * h, s=0.8, color=col,
                   alpha=0.5, lw=0, zorder=2)
        ax.plot([xc - 2.2, xc + 2.2], [y + h - np.median(vals) / ymax * h] * 2, color=C_TXT, lw=0.9, zorder=3)
        ax.text(xc, y + h + 2.2, lab, fontsize=FS_S - 0.6, ha='center', va='center', color=C_TXT)
    print('subjects:', {g[0]: len(g[1]) for g in groups}, 'ymax', round(float(ymax), 4))


def panel_c(ax, x0, y0, w):
    panel_title(ax, x0, y0, 'c', 'From the fit to the reported quantities')
    stages = [
        ('fit', C_MODEL, glyph_series, ['$\\mathbf{\\Gamma},\\,\\mathbf{Q}$ from spontaneous', 'fluctuations (OU fit)']),
        ('closed form', C_MODEL, glyph_branches, ['$\\mathbf{I}_\\infty=\\mathbf{\\Gamma}^{-1}\\mathbf{J}_{ss}$', 'no simulation or perturbation']),
        ('readouts', C_MAG, glyph_share, ['total violation $I^{\\mathrm{RMS}}_{\\mathrm{tot}}$;  $\\rho_{\\mathrm{brk}}$',
                                          'flux $\\tilde{J}_{A\\to B}$;  response $\\boldsymbol{\\chi}_\\infty$']),
        ('applications', C_APP, glyph_subjects, ['brain: Figs. 2, 3 (HCP, sleep)', 'markets: Figs. 4, 5 (equities)']),
    ]
    gap = 5.0
    sw = (w - 3 * gap) / 4
    for k, (head, col, gl, lines) in enumerate(stages):
        x = x0 + k * (sw + gap)
        ax.text(x, y0 + 7.0, head, fontsize=FS_T - 0.2, fontweight='bold', color=col, va='center')
        ax.plot([x, x + sw], [y0 + 10.0, y0 + 10.0], color=col, lw=0.8)
        gl(ax, x, y0 + 14.0, sw, 11.0)
        for m, line in enumerate(lines):
            ax.text(x, y0 + 33.0 + m * 5.0, line, fontsize=FS_S, va='center', color=C_TXT)
        if k < 3:
            ax.annotate('', xy=(x + sw + gap - 0.8, y0 + 7.0), xytext=(x + sw + 0.8, y0 + 7.0),
                        arrowprops=dict(arrowstyle='-|>', lw=0.6, color=C_GREY, mutation_scale=6))


def main(out_stem=None):
    out = Path(out_stem) if out_stem else HERE / 'Figure_1'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = canvas()
    panel_a(ax, 0.0, 0.0, 40.0)
    big_arrow(ax, 39.0, 23.0, 5.0)
    chain(ax, 45.0, 4.0, 31.0)
    big_arrow(ax, 77.0, 49.0, 4.0)
    panel_b(fig, ax, 80.0, 0.0)
    ax.plot([0.0, FIG_W], [62.0, 62.0], color='0.85', lw=0.5)
    panel_c(ax, 1.0, 64.0, FIG_W - 2.0)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out.with_suffix(f'.{ext}'), dpi=300)
    nu = int(UNCOUPLED.sum() / 2)
    print(f'{out.name}: {FIG_W:.0f} x {FIG_H:.0f} mm; rho_brk {RHO:.3f}; uncoupled pairs {nu}; '
          f'max|Jt| uncoupled/all {np.abs(NE["Jt"][UNCOUPLED]).max() / np.abs(NE["Jt"]).max():.2f}')


if __name__ == '__main__':
    main(*sys.argv[1:])
