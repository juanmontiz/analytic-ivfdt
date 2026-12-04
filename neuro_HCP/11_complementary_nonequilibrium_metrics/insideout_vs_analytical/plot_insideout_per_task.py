"""INSIDEOUT I(T) vs. each of the 3 targets, broken out PER TASK -- not pooled.

Matches the source paper's own convention (Deco et al. 2022, Fig. 3c):
conditions/tasks are compared separately, never pooled into one number.
One row of 3 panels, one per target, 8 task-bars each, at the
autocorrelation-selected T.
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
from scipy.stats import pearsonr

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
TARGETS = [
    ('rho_brk', r'$\rho_{\mathrm{brk}}$'),
    ('jss_rms', r'$\mathrm{RMS}(\mathbf{J}_{ss})$'),
    ('tot_rms', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
]

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
TASK_COLORS = plt.get_cmap('tab10').colors[:len(TASKS)]

pooled = np.load(OUT_DIR / 'insideout_vs_analytical_pooled.npz', allow_pickle=True)
T_selected = int(pooled['T_selected'])

per_task = {t: np.load(OUT_DIR / f'insideout_vs_analytical_{t}.npz', allow_pickle=True) for t in TASKS}

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, (key, label) in zip(axes, TARGETS):
    r_by_task = []
    for t in TASKS:
        d = per_task[t]
        I_T = d[f'I_T{T_selected}']
        target = d[key]
        v = np.isfinite(I_T) & np.isfinite(target)
        r_by_task.append(pearsonr(I_T[v], target[v])[0] if v.sum() > 2 else np.nan)

    ax.bar(range(len(TASKS)), r_by_task, color=TASK_COLORS)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels(TASKS, rotation=45, ha='right', fontsize=8)
    ax.set_title(f'vs. {label}', fontsize=11)
    ax.set_ylabel('Pearson $r$', fontsize=9)

fig.suptitle(f'INSIDEOUT $I(T={T_selected})$ vs. each target, PER TASK (not pooled)', fontsize=12)
plt.tight_layout()

save_path = OUT_DIR / 'insideout_per_task'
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
    OUT_DIR / 'insideout_vs_analytical_summary.md', 'plot_insideout_per_task',
    [('insideout_per_task.png',
      'One panel per target (rho_brk, RMS(J_ss), I_tot_RMS), 8 task-bars '
      'each, matching the source paper\'s own per-condition (not pooled) '
      'reporting convention.')],
)
