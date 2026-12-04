#!/usr/bin/env python3
import papermill as pm
from pathlib import Path
# NOTE (causal project): this notebook is standalone — it only reads the
# .npz results saved by the main notebook (which uses preprocess_causal()),
# it doesn't filter anything itself. Its OUT_DIR was updated to match the
# main notebook's causal results tree (see 1_README_TS_Processing.md).
NOTEBOOK_IN  = 'IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb'

STEP_MONTHS = 1
GRADIENT_DESCENT_WINDOWS = True

TICKER_SET = ['TICKERS_2015_2_GICS'] #, 'TICKERS_2015_1_GICS', 'TICKERS_2005_2_GICS', 'TICKERS_2005_1_GICS', 'TICKERS_1995_2_GICS', 'TICKERS_1995_1_GICS', 'TICKERS_1985_2_GICS', 'TICKERS_1985_1_GICS']

WINDOW_MONTHS_VALUES = [24, 12, 6]

for ticker_set in TICKER_SET:
    OUTPUT_DIR = Path(f'runs/{ticker_set}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'\n{"#"*60}')
    print(f'Running for TICKER_SET = {ticker_set}')
    print(f'{"#"*60}')
    for window_months in WINDOW_MONTHS_VALUES:
        output_nb = OUTPUT_DIR / f'output_WINDOW_{window_months}mo_App.ipynb'
        print(f'\n{"="*50}')
        print(f'Running WINDOW_MONTHS = {window_months} → {output_nb}')
        print(f'        STEP_MONTHS = {STEP_MONTHS}')
        print(f'        GRADIENT_DESCENT_WINDOWS = {GRADIENT_DESCENT_WINDOWS}')
        print(f'{"="*50}')
        try:
            pm.execute_notebook(
                NOTEBOOK_IN,
                str(output_nb),
                parameters={'TICKER_SET': ticker_set,
                            'WINDOW_MONTHS': window_months, 
                            'STEP_MONTHS': STEP_MONTHS, 
                            'GRADIENT_DESCENT_WINDOWS': GRADIENT_DESCENT_WINDOWS,
                            },
                kernel_name='python3',
            )
            print(f'  Done: WINDOW_MONTHS = {window_months}')
        except Exception as e:
            print(f'  FAILED (WINDOW_MONTHS={window_months}): {e}')