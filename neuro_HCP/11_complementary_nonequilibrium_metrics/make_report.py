"""Stage 11 report: the four sub-study summaries in one file, in order.

Each sub-study's compute_*.py writes output/<name>_summary.md (tables) and its
plot_*.py appends a figure block. This script collects them, with figure
paths made relative to this report, under one header.

    python 11_complementary_nonequilibrium_metrics/make_report.py
"""
import re
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
STUDIES = [
    ('perturbability_vs_deco', 'Generalised D/P vs. Deco et al. (2023) D/P'),
    ('epr_decomposition', 'Entropy production: oscillatory and non-normal parts'),
    ('decomposition_vs_global', 'EPR parts vs. global IV-FDT magnitudes'),
    ('insideout_vs_analytical', 'INSIDEOUT non-reversibility (Deco et al. 2022) vs. IV-FDT targets'),
]

rep = Report('11_complementary_nonequilibrium_metrics', OUT_DIR, title='Complementary nonequilibrium metrics')
rep.text('Each section is the generated summary of one sub-study (its own directory, compute_*.py and plot_*.py).')
for name, heading in STUDIES:
    f = HERE / name / 'output' / f'{name}_summary.md'
    rep.section(f'{heading} (`{name}/`)')
    if not f.exists():
        rep.text(f'Missing: {f.relative_to(HERE)} -- run {name}/compute_{name}.py.')
        continue
    body = f.read_text(encoding='utf-8').splitlines()[1:]              # drop the sub-study title
    body = [l for l in body if not l.startswith('<!--')]                # figure-block markers
    body = [('#' + l) if l.startswith('#') else l for l in body]        # demote headings one level
    body = [re.sub(r'\]\((?!http)([^)]+)\)', rf'](../{name}/output/\1)', l) for l in body]  # figure paths
    rep.lines += body + ['']
rep.write()
