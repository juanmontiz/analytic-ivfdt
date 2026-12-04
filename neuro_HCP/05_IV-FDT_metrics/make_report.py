"""Stage 05 report: rho_brk statistics, block-magnitude statistics and figures.

Runs rho_brk_stats.py, block_magnitude_sm.py and plot_fig2_order_parameter.py
(each also writes its own file) and collects their tables into one report.
Run automatically by the last cell of 05_IV-FDT_metrics.ipynb, or by hand:
    MPLBACKEND=Agg python 05_IV-FDT_metrics/make_report.py
"""
import runpy
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

from fdt.config import FIT_TAU
from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']


def body(lines):
    """A script's markdown lines without its title line."""
    return [l for l in lines[1:]]


rho = runpy.run_path(str(HERE / 'rho_brk_stats.py'))
blk = runpy.run_path(str(HERE / 'block_magnitude_sm.py'))
runpy.run_path(str(HERE / 'plot_fig2_order_parameter.py'))

rep = Report('05_IV-FDT_metrics', OUT_DIR, title='IV-FDT metrics: order parameter and block structure')
rep.section('Order parameter rho_brk (rho_brk_stats.py)')
rep.lines += [l.replace('## ', '### ') for l in body(rho['lines'])] + ['']
rep.section('Block magnitude and skew/sym ratio (block_magnitude_sm.py)')
rep.lines += [l.replace('## ', '### ') for l in body(blk['lines'])] + ['']
rep.section('Figures')
for stem, cap in [('fig2_neuro_order_parameter_panel', 'Global RMS and rho_brk per condition (main-text Fig. 2)'),
                  ('IVFDT_HCP_global_metrics_panel', 'All global RMS metrics per condition'),
                  ('block_magnitude_sm', 'Between-block magnitude, subject mean')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
for t in TASKS:
    if (OUT_DIR / f'IVFDT_HCP_block_matrices_{t}_mean.png').exists():
        rep.figure(f'IVFDT_HCP_block_matrices_{t}_mean.png', f'{t}: block matrices, subject mean/median')
rep.write()
