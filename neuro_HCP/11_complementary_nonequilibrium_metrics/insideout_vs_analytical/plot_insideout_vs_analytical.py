"""INSIDEOUT I(T) vs. 3 targets: T-robustness line plot + bar at selected T."""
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

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'

# (key, label, group) -- group distinguishes the two directional targets from
# the one magnitude-only specificity-control target, styled differently.
TARGETS = [
    ('rho_brk', r'$\rho_{\mathrm{brk}}$', 'directional'),
    ('jss_rms', r'$\mathrm{RMS}(\mathbf{J}_{ss})$', 'directional'),
    ('tot_rms', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$', 'magnitude'),
]
STYLE = {'directional': dict(linestyle='-', marker='o'), 'magnitude': dict(linestyle='--', marker='s')}
COLORS = plt.get_cmap('tab10').colors

d = np.load(OUT_DIR / 'insideout_vs_analytical_pooled.npz', allow_pickle=True)
T_selected = int(d['T_selected'])
T_keys = sorted(int(k.replace('I_T', '')) for k in d.files if k.startswith('I_T'))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

r_at_selected = {}
for i, (key, label, group) in enumerate(TARGETS):
    r_by_T = []
    for T in T_keys:
        I_T = d[f'I_T{T}']
        v = np.isfinite(I_T) & np.isfinite(d[key])
        r_by_T.append(pearsonr(I_T[v], d[key][v])[0])
    axes[0].plot(T_keys, r_by_T, color=COLORS[i], label=label, linewidth=1.5, markersize=6, **STYLE[group])
    r_at_selected[key] = r_by_T[T_keys.index(T_selected)]

axes[0].axvline(T_selected, color='gray', linestyle=':', linewidth=1, alpha=0.7)
axes[0].axhline(0, color='gray', linestyle='--', linewidth=0.7, alpha=0.7)
axes[0].set_xlabel('$T$ (timepoints)')
axes[0].set_ylabel(r'pooled Pearson $r(I(T), \cdot)$')
axes[0].set_title('Solid = directional, dashed = magnitude-only control', fontsize=9)
axes[0].legend(loc='center left', fontsize=8)

labels = [t[1] for t in TARGETS]
values = [r_at_selected[t[0]] for t in TARGETS]
bar_colors = [COLORS[i] for i in range(len(TARGETS))]
axes[1].bar(range(len(TARGETS)), values, color=bar_colors)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=0.7)
axes[1].set_xticks(range(len(TARGETS)))
axes[1].set_xticklabels(labels, fontsize=10)
axes[1].set_ylabel(r'pooled Pearson $r$')
axes[1].set_title(f'At selected $T={T_selected}$', fontsize=9)

fig.suptitle('INSIDEOUT non-reversibility $I(T)$ vs. three analytical targets', fontsize=11)
plt.tight_layout()

save_path = OUT_DIR / 'insideout_vs_analytical'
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
    OUT_DIR / 'insideout_vs_analytical_summary.md', 'plot_insideout_vs_analytical',
    [('insideout_vs_analytical.png',
      'Pooled view: (A) Pearson r vs. T for all three targets (solid = '
      'directional, dashed = magnitude control); (B) bar chart at the '
      'selected T.')],
)
