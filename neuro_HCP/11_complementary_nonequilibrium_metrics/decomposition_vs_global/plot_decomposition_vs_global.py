"""osc_frac/sigma_osc/sigma_nn vs. global IV-FDT magnitude metrics: 3x3 scatter grid, coloured by task."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
PRIMARIES = [('osc_frac', r'$\sigma^{\mathrm{osc}}/\sigma^{\mathrm{st}}$'),
             ('sigma_osc', r'$\sigma^{\mathrm{osc}}$'),
             ('sigma_nn', r'$\sigma^{\mathrm{nn}}$')]
TARGETS = [('I_tot_RMS', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
           ('I_skew_RMS', r'$I_{\mathrm{skew}}^{\mathrm{RMS}}$'),
           ('I_self_RMS', r'$I_{\mathrm{self}}^{\mathrm{RMS}}$')]

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
TASK_COLORS = plt.get_cmap('tab10').colors[:len(TASKS)]

keys = [p[0] for p in PRIMARIES] + [t[0] for t in TARGETS]
data = {t: {k: np.load(OUT_DIR / f'decomposition_vs_global_{t}.npz', allow_pickle=True)[k]
            for k in keys} for t in TASKS}

fig, axes = plt.subplots(3, 3, figsize=(13, 11))

for row, (pkey, plabel) in enumerate(PRIMARIES):
    primary_pooled = np.concatenate([data[t][pkey] for t in TASKS])
    for col, (tkey, tlabel) in enumerate(TARGETS):
        ax = axes[row, col]
        target_pooled = np.concatenate([data[t][tkey] for t in TASKS])
        valid = np.isfinite(primary_pooled) & np.isfinite(target_pooled)
        r_pooled = pearsonr(primary_pooled[valid], target_pooled[valid])[0]

        for i, t in enumerate(TASKS):
            primary = data[t][pkey]
            target = data[t][tkey]
            v = np.isfinite(primary) & np.isfinite(target)
            ax.scatter(target[v], primary[v], s=3, alpha=0.3, color=TASK_COLORS[i], label=t)
        ax.set_xlabel(tlabel, fontsize=9)
        ax.set_ylabel(plabel, fontsize=9)
        ax.set_title(f'pooled $r={r_pooled:+.2f}$', fontsize=9)

axes[0, 0].legend(loc='upper left', fontsize=6, markerscale=3, ncol=2)

fig.suptitle(r'$\sigma^{\mathrm{osc}}/\sigma^{\mathrm{st}}$, $\sigma^{\mathrm{osc}}$, $\sigma^{\mathrm{nn}}$ vs. global IV-FDT magnitude metrics',
             fontsize=12)
plt.tight_layout()

save_path = OUT_DIR / 'decomposition_vs_global'
fig.savefig(str(save_path) + '.png', dpi=150, bbox_inches='tight')
fig.savefig(str(save_path) + '.pdf', dpi=150, bbox_inches='tight')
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
    OUT_DIR / 'decomposition_vs_global_summary.md', 'plot_decomposition_vs_global',
    [('decomposition_vs_global.png',
      '3x3 grid: rows osc_frac / sigma_osc / sigma_nn, columns I_tot_RMS / '
      'I_skew_RMS / I_self_RMS, coloured by task, pooled Pearson r annotated '
      'per panel.')],
)
