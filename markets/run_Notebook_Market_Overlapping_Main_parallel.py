#!/usr/bin/env python3
import os
import sys
import time
import signal
import threading
import importlib.util
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import nbformat

# NOTE (causal project): this notebook uses preprocess_causal() for both
# 'global' and 'local' preprocessing modes (see 1_README_TS_Processing.md).
NOTEBOOK_IN = 'IVFDT_Markets_Standard_OU_windows_overlapping.ipynb'

# Must match CACHE_MAX_AGE_DAYS in the notebook's data-loading cell — keep in sync.
CACHE_MAX_AGE_DAYS = 5

STEP_MONTHS = 1
GRADIENT_DESCENT_WINDOWS = True
N_STARTS = 20

# TICKER_SET = ['TICKERS_2015_2_GICS', 'TICKERS_2015_1_GICS', 'TICKERS_2005_2_GICS', 'TICKERS_2005_1_GICS', 'TICKERS_1995_2_GICS', 'TICKERS_1995_1_GICS', 'TICKERS_1985_2_GICS', 'TICKERS_1985_1_GICS']
TICKER_SET = ['TICKERS_2015_2_GICS', 'TICKERS_2015_1_GICS', 'TICKERS_1985_2_GICS', 'TICKERS_1985_1_GICS']

WINDOW_MONTHS_VALUES = [24, 12, 6]

# Number of notebooks to run at once. Each notebook run is capped to
# THREADS_PER_JOB BLAS threads (see _worker_init) to avoid CPU oversubscription,
# so MAX_WORKERS * THREADS_PER_JOB should stay near os.cpu_count().
# Capped below os.cpu_count() (20) because the notebook's OU-validation
# animation cell spawns an ffmpeg subprocess per job that can need >1GB RSS
# on wide ticker sets (many GICS nodes -> huge rawvideo frames); running
# 20 at once on this machine's 15GB RAM OOM-killed ffmpeg mid-render.
MAX_WORKERS = 8
THREADS_PER_JOB = 1


def _load_module(filename):
    # Module filenames start with a digit, so plain `import` doesn't work.
    spec = importlib.util.spec_from_file_location(filename, f'{filename}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cache_is_stale(path, max_age_days):
    if not os.path.exists(path):
        return True
    try:
        import pandas as pd
        last = pd.read_csv(path, index_col=0, parse_dates=True).index.max()
        lag = (pd.Timestamp.today().normalize() - last.normalize()).days
        return lag > max_age_days
    except Exception:
        return True


def _prewarm_data_cache(ticker_sets):
    # Several WINDOW_MONTHS jobs share the same TICKER_SET and therefore the
    # same 'data/financial_data_{ticker_set}.csv' cache file. If that cache is
    # stale/missing, the notebook downloads and overwrites it — running that
    # download in 3 parallel workers at once races on the same file and
    # triples the yfinance load. Warm each ticker set's cache here, serially,
    # before the pool starts so every parallel job just reads a fresh file.
    fin_mod = _load_module('0_load_financial_data')
    for ticker_set in ticker_sets:
        cache_path = os.path.join('data', f'financial_data_{ticker_set}.csv')
        if not _cache_is_stale(cache_path, CACHE_MAX_AGE_DAYS):
            print(f'  Cache fresh: {ticker_set}')
            continue
        print(f'  Downloading: {ticker_set} ...')
        selected_tickers = getattr(fin_mod, ticker_set)
        date_start = fin_mod.TICKER_SET_DATE_START.get(ticker_set, None)
        df_raw = fin_mod.load_financial_series(
            tickers=selected_tickers, date_start=date_start, source='yfinance')
        os.makedirs('data', exist_ok=True)
        df_raw.to_csv(cache_path)
        print(f'  Saved to cache: {cache_path}')


def _total_code_cells(notebook_path):
    nb = nbformat.read(notebook_path, as_version=4)
    return sum(1 for c in nb.cells if c.cell_type == 'code')


def _job_progress(output_nb_path):
    # Papermill writes output_nb incrementally, one cell at a time, so reading
    # it mid-run gives a live count of cells actually finished executing.
    if not output_nb_path.exists():
        return 0
    try:
        nb = nbformat.read(str(output_nb_path), as_version=4)
    except Exception:
        return 0  # file mid-write / truncated JSON
    return sum(1 for c in nb.cells
               if c.cell_type == 'code' and c.execution_count is not None)


def _progress_reporter(jobs, total_cells, stop_event, interval=5):
    while not stop_event.wait(interval):
        lines = []
        for ticker_set, window_months in jobs:
            output_nb = Path(f'runs/{ticker_set}') / f'output_WINDOW_{window_months}mo.ipynb'
            done = _job_progress(output_nb)
            lines.append(f'  {ticker_set:30s} WINDOW={window_months:>2} '
                         f'{done:>3}/{total_cells} cells')
        print('--- progress ---\n' + '\n'.join(lines), flush=True)


def _worker_init(threads_per_job):
    # Must run before numpy/scipy/papermill are imported in the child process.
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = str(threads_per_job)
    # New session/process-group per worker (pid == pgid), so the jupyter
    # kernel papermill spawns as a child inherits this pgid. Lets the main
    # process kill worker + its kernel together via killpg on shutdown.
    os.setsid()
    # Ignore SIGINT here too: the main process's handler decides shutdown
    # (graceful killpg on 1st Ctrl+C, force kill on 2nd) rather than the
    # worker dying uncoordinated on a stray signal.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_one(ticker_set, window_months):
    import papermill as pm

    output_nb = Path(f'runs/{ticker_set}') / f'output_WINDOW_{window_months}mo.ipynb'
    output_nb.parent.mkdir(parents=True, exist_ok=True)
    try:
        pm.execute_notebook(
            NOTEBOOK_IN,
            str(output_nb),
            parameters={'TICKER_SET': ticker_set,
                        'WINDOW_MONTHS': window_months,
                        'STEP_MONTHS': STEP_MONTHS,
                        'GRADIENT_DESCENT_WINDOWS': GRADIENT_DESCENT_WINDOWS,
                        'N_STARTS': N_STARTS
                        },
            kernel_name='python3',
            progress_bar=False,
        )
        return (ticker_set, window_months, None)
    except Exception as e:
        return (ticker_set, window_months, str(e))


# Populated with the live ProcessPoolExecutor once the pool starts, so the
# signal handler (registered before pool creation) can reach it.
_pool_ref = {}


def _kill_workers(sig_num):
    pool = _pool_ref.get('pool')
    if pool is None:
        return
    # pool._processes (pid -> Process) is private API, but there is no public
    # way to get worker pids out of ProcessPoolExecutor. Each worker is its
    # own process-group leader (see _worker_init's os.setsid()), so killpg
    # takes the worker and any jupyter kernel it spawned together.
    for pid in list(getattr(pool, '_processes', {})):
        try:
            os.killpg(pid, sig_num)
        except ProcessLookupError:
            pass


def _make_signal_handler(stop_event):
    state = {'hits': 0}

    def _handler(signum, frame):
        state['hits'] += 1
        stop_event.set()
        if state['hits'] == 1:
            print(f'\nReceived signal {signum}: terminating running notebook jobs '
                  f'(Ctrl+C again to force-kill)...', flush=True)
            _kill_workers(signal.SIGTERM)
        else:
            print('\nForce-killing workers...', flush=True)
            _kill_workers(signal.SIGKILL)

    return _handler


if __name__ == '__main__':
    print('Pre-warming per-ticker-set data cache (serial, avoids parallel download races)...')
    _prewarm_data_cache(TICKER_SET)

    jobs = list(itertools.product(TICKER_SET, WINDOW_MONTHS_VALUES))
    print(f'Submitting {len(jobs)} runs, {MAX_WORKERS} in parallel '
          f'({THREADS_PER_JOB} BLAS threads each)...')

    total_cells = _total_code_cells(NOTEBOOK_IN)
    stop_event = threading.Event()
    reporter = threading.Thread(
        target=_progress_reporter, args=(jobs, total_cells, stop_event), daemon=True)
    reporter.start()

    handler = _make_signal_handler(stop_event)
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

    interrupted = False
    try:
        with ProcessPoolExecutor(
            max_workers=MAX_WORKERS,
            initializer=_worker_init,
            initargs=(THREADS_PER_JOB,),
        ) as pool:
            _pool_ref['pool'] = pool
            futures = {pool.submit(_run_one, ts, wm): (ts, wm) for ts, wm in jobs}
            try:
                for fut in as_completed(futures):
                    ticker_set, window_months, err = fut.result()
                    if err is None:
                        print(f'  Done:   {ticker_set} / WINDOW_MONTHS={window_months}')
                    else:
                        print(f'  FAILED: {ticker_set} / WINDOW_MONTHS={window_months}: {err}')
            except BrokenProcessPool:
                interrupted = True
    finally:
        _pool_ref.pop('pool', None)
        stop_event.set()
        reporter.join()

    if interrupted:
        print('Stopped: pool terminated by signal, some jobs left unfinished.')
        sys.exit(130)
