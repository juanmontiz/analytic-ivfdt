"""Re-plot the Figure 3 chord panels (3a2 3b2 3c2 3d2) with bigger nodes and short
network names that fit inside the circles at the final figure size.

Same call as cell 23 of each 07_J_flux.ipynb (per-subject median J_tilde, edges
below 30 % of the panel max hidden), reading the saved J_flux_results.npz instead
of recomputing.  Only node_size and the node labels differ.

Usage: python3 make_chords.py   -> chords/3a2.pdf ... chords/3d2.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'neuro_HCP' / 'src'))
from fdt.perturbability_plots import plot_network_flux_chord  # noqa: E402

RESULTS = {
    'HCP': ROOT / 'neuro_HCP/07_J_flux/output/Ceff1_Tau3_subject_var/J_flux_results.npz',
    'WakeSleep': ROOT / 'neuro_WakeSleep/07_J_flux/output/Ceff1_Tau1_subject_var/J_flux_results.npz',
}
PANELS = {'3a2': ('HCP', 'REST1'), '3b2': ('HCP', 'SOCIAL'),
          '3c2': ('WakeSleep', 'W'), '3d2': ('WakeSleep', 'N3')}
SHORT = {'Vis': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA', 'SalVentAttn': 'SVA',
         'Limbic': 'Lim', 'Cont': 'Cont', 'Default': 'Def'}
MIN_PERCENT = 30
NODE_SIZE = 2000                  # notebook: 1500
OUT = Path(__file__).resolve().parent / 'chords'


def main():
    OUT.mkdir(exist_ok=True)
    for pid, (ds, task) in PANELS.items():
        d = np.load(RESULTS[ds], allow_pickle=False)
        k = list(d['tasks']).index(task)
        names = [SHORT[str(n)] for n in d['rsn_names']]
        plot_network_flux_chord(
            {task: d['J_tilde_median'][k]}, names, [task],
            ncols=1,
            min_frac=MIN_PERCENT / 100,
            cmap_name='Reds',
            suptitle=(r'Directed network flux - per-subject median '
                      r'$\tilde{\mathbf{J}}_{A\to B}$' f' (larger than {MIN_PERCENT}%)'),
            node_font_size=6,
            title_font_size=7,
            suptitle_font_size=7,
            cbar_font_size=6,
            node_size=NODE_SIZE,
            suptitle_y=1.05,
            save_fn=lambda stem, pid=pid: plt.gcf().savefig(OUT / f'{pid}.pdf', bbox_inches='tight'),
            cbar_label=r'$|\tilde{\mathbf{J}}_{A\to B}|$ (net flux magnitude)',
            save_stem=pid,
        )
        plt.close('all')
        print(f'{pid}: {ds} {task} -> {OUT / (pid + ".pdf")}')


if __name__ == '__main__':
    main()
