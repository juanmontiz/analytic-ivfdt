"""Batch-run GoF_LinHopf_analysis.ipynb for all tasks via papermill."""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break


import papermill as pm
from pathlib import Path
from fdt.config import FIT_TAU, FIT_TAG

NOTEBOOK = Path('GoF_LinHopf_analysis.ipynb')
OUT_DIR  = Path('output')
OUT_DIR.mkdir(exist_ok=True)

TASKS = [
    'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR',
    'RELATIONAL', 'REST1', 'SOCIAL', 'WM',
]

CEFFNORM = [1]
FREQS_TYPE = ['subject']

for ceff_norm in CEFFNORM:
    for freqs in FREQS_TYPE:
        results = {}
        for task in TASKS:
            out = OUT_DIR / f'GoF_LinHopf_analysis_{task}_Ceffnorm_[{ceff_norm}]_Tau_[{FIT_TAU}]_Freqs_[{freqs}]_{FIT_TAG}.ipynb'
            print(f'\n[{task}] Executing...')
            try:
                pm.execute_notebook(
                    str(NOTEBOOK),
                    str(out),
                    parameters=dict(TASK=task,
                                    CEFFNORM=ceff_norm,
                                    FREQS_TYPE=freqs,
                                    ),
                    kernel_name='python3',
                    progress_bar=True,
                )
                results[task] = 'OK'
                print(f'[{task}] Done -> {out.name}')
            except Exception as e:
                results[task] = str(e)
                print(f'[{task}] FAILED: {e}')

        print('\n' + '=' * 55)
        print('Batch Summary')
        print('=' * 55)
        for task, status in results.items():
            mark = 'OK' if status == 'OK' else f'FAIL'
            print(f'  {task:12s} {mark}')
        print(f'\nOutputs: {OUT_DIR.resolve()}')
