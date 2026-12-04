"""Oscillatory-nonnormal decomposition of Phi -- two panels.

Panel A: validation scatter, Phi (this project's existing formula) vs.
sigma^osc + sigma^nn (the paper's decomposed sum) -- should sit exactly on
y=x if the decomposition is correctly implemented; this is the plotted
form of the cross-check compute_epr_decomposition.py already performs
numerically.
Panel B: violin of per-subject osc_fraction = sigma^osc/sigma^st, one
violin per task -- same style as the other violin comparisons in this
directory (plot_qirr_vs_iskew.py).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
TASK_COLORS = plt.get_cmap('tab10').colors[:len(TASKS)]

data = {t: {k: np.load(OUT_DIR / f'epr_decomposition_{t}.npz', allow_pickle=True)[k]
            for k in ['phi', 'sigma_osc', 'sigma_nn', 'osc_frac']} for t in TASKS}

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# --- Panel A: Phi vs. sigma_osc + sigma_nn, pooled, coloured by task ---
for i, t in enumerate(TASKS):
    phi = data[t]['phi']
    decomposed = data[t]['sigma_osc'] + data[t]['sigma_nn']
    v = np.isfinite(phi) & np.isfinite(decomposed)
    axes[0].scatter(phi[v], decomposed[v], s=4, alpha=0.35, color=TASK_COLORS[i], label=t)

phi_all = np.concatenate([data[t]['phi'] for t in TASKS])
phi_all = phi_all[np.isfinite(phi_all)]
lims = [phi_all.min(), phi_all.max()]
axes[0].plot(lims, lims, color='k', linestyle='--', linewidth=0.8, alpha=0.6, label='y=x')
axes[0].set_xlabel(r'$\Phi$ (this project'"'"'s existing formula)')
axes[0].set_ylabel(r'$\sigma^{\mathrm{osc}} + \sigma^{\mathrm{nn}}$')
axes[0].set_title('Decomposition validity (should sit on y=x)', fontsize=9)
axes[0].legend(loc='upper left', fontsize=6, markerscale=3, ncol=2)

# --- Panel B: violin of osc_frac per task ---
osc_frac_by_task = [data[t]['osc_frac'][np.isfinite(data[t]['osc_frac'])] for t in TASKS]
parts = axes[1].violinplot(osc_frac_by_task, positions=range(len(TASKS)), showmedians=True, showextrema=True)
for pc, c in zip(parts['bodies'], TASK_COLORS):
    pc.set_facecolor(c)
    pc.set_alpha(0.4)
    pc.set_edgecolor('none')
parts['cmedians'].set_color('#333')
parts['cmedians'].set_linewidth(1.2)
for key in ('cbars', 'cmaxes', 'cmins'):
    parts[key].set_color('gray')
    parts[key].set_linewidth(0.6)
axes[1].set_xticks(range(len(TASKS)))
axes[1].set_xticklabels(TASKS, rotation=45, ha='right', fontsize=7)
axes[1].set_ylabel(r'$\sigma^{\mathrm{osc}} / \sigma^{\mathrm{st}}$')
axes[1].set_title('Oscillatory fraction of dissipation, per subject', fontsize=9)

fig.suptitle(r'Oscillatory-nonnormal decomposition of $\Phi$ (Nagayama, Kolchinsky & Ito 2026)',
             fontsize=11)
plt.tight_layout()

save_path = OUT_DIR / 'epr_decomposition'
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
    OUT_DIR / 'epr_decomposition_summary.md', 'plot_epr_decomposition',
    [('epr_decomposition.png',
      'Panel A: validation scatter, Phi vs. sigma_osc + sigma_nn (dashed line: '
      'y=x). Panel B: per-subject osc_frac = sigma_osc/sigma_st, '
      'one violin per task.')],
)
