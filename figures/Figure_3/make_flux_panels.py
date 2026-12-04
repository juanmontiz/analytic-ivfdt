"""Re-plot the Figure 3 flux panels (3a1-3d2) in the style of Supplementary Fig. 7.

  heat maps (3a1 3b1 3c1 3d1): subject-median J_tilde_{A->B} (row A, column B; positive:
      A drives B), symmetric colour scale shared within each dataset (SCALE_GROUPS:
      REST1 + SOCIAL, W + N3); black dot: pair not significant in the sign-flip
      permutation test (p >= 0.05)
  chords (3a2 3b2 3c2 3d2): same values as directed graphs, no significance mask; colour
      and width on the same shared scale; edges below 30 % of the panel's own maximum
      hidden (as in Supplementary Fig. 7); drawn with the same proportions as
      Supplementary Fig. 7 (small arrowheads, thin node outlines)

Data: J_flux_results.npz of 07_J_flux (HCP and WakeSleep), as make_chords.py.
Output: panels_flux/<id>.pdf, then (as before)
  inkscape panels_flux/<id>.pdf --export-type=svg --export-plain-svg --export-filename=svg_panels/<id>.svg
  python3 build_fig3.py svg_panels Figure_3_A4.svg
Usage: python3 make_flux_panels.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'neuro_HCP' / 'src'))
from fdt.perturbability_plots import _draw_rsn_direction_graph  # noqa: E402

RESULTS = {
    'HCP': ROOT / 'neuro_HCP/07_J_flux/output/Ceff1_Tau3_subject_var/J_flux_results.npz',
    'WakeSleep': ROOT / 'neuro_WakeSleep/07_J_flux/output/Ceff1_Tau1_subject_var/J_flux_results.npz',
}
PANELS = {'3a': ('HCP', 'REST1'), '3b': ('HCP', 'SOCIAL'),
          '3c': ('WakeSleep', 'W'), '3d': ('WakeSleep', 'N3')}
# panels sharing one colour scale (heat map and chord): max |J| over the group
SCALE_GROUPS = [('3a', '3b'), ('3c', '3d')]
HEAT_NAMES = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NODE_NAMES = ['Vis', 'SM', 'DA', 'SVA', 'Lim', 'Cont', 'Def']   # key in the caption
TICK_NAMES = NODE_NAMES       # heat-map axes use the short names too (2026-11-04)
CHORD_W = 45.5                # chord panel width, mm (was 44): graph 36 mm + colorbar
CBAR_X = 39.5                 # colorbar left edge, mm (was 37.8): clear of the circles
NODE_SIZE = 480               # chord circles (420 -> 650 -> 480, 2026-11-04); font set in build_fig3.py
MIN_FRAC, ALPHA = 0.30, 0.05
MM = 1 / 25.4
OUT = Path(__file__).resolve().parent / 'panels_flux'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                     'font.size': 5.5, 'axes.linewidth': 0.5, 'pdf.fonttype': 42})


def heatmap(J, P, vmax, out):
    off = ~np.eye(7, dtype=bool)
    fig = plt.figure(figsize=(42 * MM, 36 * MM))
    ax = fig.add_axes([0.30, 0.30, 0.52, 0.62])
    im = ax.imshow(J, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='none')
    ii, jj = np.nonzero((P >= ALPHA) & off)
    ax.scatter(jj, ii, s=2.5, color='black', lw=0)
    ax.set_yticks(range(7), TICK_NAMES)
    ax.set_xticks(range(7), TICK_NAMES, rotation=45, ha='right', rotation_mode='anchor')
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel('Network A', labelpad=2)
    ax.set_xlabel('Network B', labelpad=2)
    cax = fig.add_axes([0.85, 0.30, 0.03, 0.62])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f'{-vmax:.3f}', '0.000', f'{vmax:.3f}'])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5)
    fig.savefig(out)
    plt.close(fig)


def chord(J, vmax, out):
    fig = plt.figure(figsize=(CHORD_W * MM, 36 * MM))
    ax = fig.add_axes([0.0, 0.0, 36 / CHORD_W, 1.0])
    # colour/width on the shared scale vmax; hide edges below 30 % of this panel's max
    pmax = float(np.abs(J[~np.eye(7, dtype=bool)]).max())
    sm = _draw_rsn_direction_graph(J, NODE_NAMES, ax, abs_max=vmax,
                                   min_frac=MIN_FRAC * pmax / vmax,
                                   cmap_name='Reds', node_size=NODE_SIZE, node_font_size=4.5,
                                   lw_min=0.6, lw_max=2.6)
    for art in ax.patches + ax.collections + ax.texts:
        art.set_clip_on(False)        # circles at the edge of the axes are not cut
    for patch in ax.patches:          # helper's arrowsize 18 is meant for large panels
        if hasattr(patch, 'set_mutation_scale'):
            patch.set_mutation_scale(7)
    cax = fig.add_axes([CBAR_X / CHORD_W, 0.18, 1.3 / CHORD_W, 0.64])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.set_ylim(0, vmax)
    cb.set_ticks([0, vmax])
    cb.set_ticklabels(['0.000', f'{vmax:.3f}'])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5)
    fig.savefig(out)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    off = ~np.eye(7, dtype=bool)
    data = {}
    for pid, (ds, task) in PANELS.items():
        d = np.load(RESULTS[ds])
        assert [str(n) for n in d['rsn_names']] == HEAT_NAMES
        k = list(d['tasks']).index(task)
        data[pid] = d['J_tilde_median'][k], d['J_tilde_pvalue'][k]
    scale = {}
    for group in SCALE_GROUPS:
        gmax = max(float(np.abs(data[p][0][off]).max()) for p in group)
        for p in group:
            scale[p] = gmax
    for pid, (ds, task) in PANELS.items():
        J, P = data[pid]
        vmax = scale[pid]
        heatmap(J, P, vmax, OUT / f'{pid}1.pdf')
        chord(J, vmax, OUT / f'{pid}2.pdf')
        ns = int(((P >= ALPHA) & off).sum() // 2)
        print(f'{pid}: {ds} {task}  max|J| {np.abs(J[off]).max():.4f}  '
              f'shared scale {vmax:.3f}  n.s. pairs {ns}/21')


if __name__ == '__main__':
    main()
