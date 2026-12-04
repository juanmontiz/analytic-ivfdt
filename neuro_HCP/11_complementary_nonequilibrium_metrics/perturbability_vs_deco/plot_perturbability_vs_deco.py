"""Generalised D^(gen)/P^(gen) vs. Deco (2023) D^(Deco)/P^(Deco): two scatter panels."""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from fdt.plot_config import apply_plot_config

PLOT_DPI, FONT_SCALE = apply_plot_config('nature')   # matches the original 08_perturbability.ipynb setting -- this is the SM's fig:SM_neuro_perturbability (S9)

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
TASK_COLORS = plt.get_cmap('tab10').colors[:len(TASKS)]

data = {t: np.load(OUT_DIR / f'perturbability_vs_deco_{t}.npz', allow_pickle=True) for t in TASKS}
pooled = np.load(OUT_DIR / 'perturbability_vs_deco_pooled.npz', allow_pickle=True)
r_D, r_P = float(pooled['r_D']), float(pooled['r_P'])

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
for ti, task in enumerate(TASKS):
    d = data[task]
    axes[0].scatter(d['D_gen'], d['D_deco_over_beta'], s=10, alpha=0.5,
                     color=TASK_COLORS[ti], label=task, rasterized=True)
    axes[1].scatter(d['P_gen'].ravel(), d['P_deco_over_beta'].ravel(), s=6, alpha=0.25,
                     color=TASK_COLORS[ti], rasterized=True)

axes[0].set(xlabel=r'$D^{(\mathrm{gen})}_{\mathrm{tot}}$', ylabel=r'$D^{(\mathrm{Deco})}/\beta_{\mathrm{tot}}$',
            title=f'Global total RMS\nPearson $r$ = {r_D:.4f}')
axes[1].set(xlabel=r'$P^{(\mathrm{gen})}_j$', ylabel=r'$P^{(\mathrm{Deco})}/\beta_j$',
            title=f'Node-wise perturbability\nPearson $r$ = {r_P:.4f}')
for ax in axes:
    ax.grid(True, alpha=0.25, linewidth=0.5)
axes[0].legend(fontsize=6, ncol=2, loc='best')

fig.suptitle(r'Generalised $D^{(\mathrm{gen})}/P^{(\mathrm{gen})}$ vs. Deco et al. (2023) '
             r'$D^{(\mathrm{Deco})}/\beta$, $P^{(\mathrm{Deco})}/\beta$', y=1.03)

save_path = OUT_DIR / 'perturbability_vs_deco'
fig.savefig(str(save_path) + '.png', dpi=PLOT_DPI, bbox_inches='tight')
fig.savefig(str(save_path) + '.pdf', dpi=PLOT_DPI, bbox_inches='tight')
print(f'Saved: {save_path}.png / .pdf')


def _update_summary_figures(summary_path, script_tag, entries):
    """Idempotently replace this script's own Figures block in summary_path
    (delimited by HTML-comment markers keyed on script_tag), preserving
    everything else in the file. entries: list of (filename, caption)."""
    begin, end = f'<!-- BEGIN FIGURES: {script_tag} -->', f'<!-- END FIGURES: {script_tag} -->'
    lines = [begin, '', '## Figures', '']
    for fname, caption in entries:
        lines += [f'![{caption}]({fname})', '', f'*{caption}*', '']
    block = '\n'.join(lines) + end + '\n'
    content = summary_path.read_text() if summary_path.exists() else ''
    if begin in content and end in content:
        content = content.split(begin)[0] + block + content.split(end)[1]
    else:
        content = content.rstrip('\n') + '\n\n' + block
    summary_path.write_text(content)


_update_summary_figures(
    OUT_DIR / 'perturbability_vs_deco_summary.md', 'plot_perturbability_vs_deco',
    [('perturbability_vs_deco.png',
      'Two scatter panels: D_gen_tot vs. D_Deco/beta_tot (global RMS, one '
      'point per subject-condition); P_gen_j vs. P_Deco/beta_j (node-wise, '
      'all parcels pooled). Reference line: y=x.')],
)
