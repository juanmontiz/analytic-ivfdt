# IV-FDT Markets (Causal) — Quick Start Guide

## 30-Second Intro

This is a research pipeline for measuring **how far a multivariate financial system deviates from thermodynamic equilibrium**, using the **Integral Violation of the Fluctuation-Dissipation Theorem (IV-FDT)** applied to an Ornstein-Uhlenbeck (OU) model fitted on sliding windows of daily stock log-returns.

Preprocessing here is **causal**: the bandpass filter (`preprocess_causal()` in `1_ts_processing.py`) is one-way — output at time `t` never depends on data from `t' > t`. That makes the filtered series (and anything fit on it) valid for real-time / predictive use, at the cost of a burn-in warm-up period and frequency-dependent phase lag instead of the sharper, zero-phase (but non-causal) filter response. See `1_README_TS_Processing.md` for the full discussion — that file also documents `preprocess()`, the non-causal alternative kept alongside it for purely descriptive/in-sample use.

---

## 5-Minute Setup

### 1. Install dependencies

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib
pip install yfinance          # for downloading price data
pip install papermill nbformat ffmpeg-python  # only needed to run notebooks via the a_run_*/b_run_* scripts
```
(`ffmpeg` itself, as a system binary, is also required for the OU-validation animation — install via your OS package manager, e.g. `apt install ffmpeg`.)

### 2. Two notebooks, run in order

| Notebook | Role |
|---|---|
| `IVFDT_Markets_Standard_OU_windows_overlapping.ipynb` | **Run first.** Full pipeline: load data → causally preprocess → sliding-window OU fitting → IV-FDT metrics → figures → saves results to `Results_notebook_overlapping_windows_causal/<TICKER_SET>/...` |
| `IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb` | **Run second.** Standalone — reads the `.npz` results the main notebook saved and overlays historical bull/bear-market and crisis annotations on the metric evolution plots. Its config block must match the main notebook's run (same `TICKER_SET`, `WINDOW_MONTHS`, `STEP_MONTHS`, etc.) so it finds the right output folder. |

```bash
jupyter notebook IVFDT_Markets_Standard_OU_windows_overlapping.ipynb
# ... then, using the same config values ...
jupyter notebook IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb
```

Both notebooks can also be driven headlessly via the `a_run_*` / `b_run_*` runner scripts (they use `papermill` to execute the notebook with parameters and save an output copy) — see the comments at the top of each runner for the exact call.

The first run downloads price data via `yfinance` (a few minutes) and caches it in `data/`; later runs reuse the cache.

---

## What You'll Get

- **Figures** (`Results_notebook_overlapping_windows_causal/<TICKER_SET>/.../`): IV-FDT heatmaps, global/node metric evolution, Γ/Q diagonal trajectories, an OU-validation animation, and (from the Appendix) crisis-annotated dashboards.
- **CSV / compressed `.npz`**: per-window OU parameters (Γ, Q, V∞, Φ), IV-FDT matrices, diagnostics.
- **Markdown summaries**: concise per-window and evolution tables.
- **Console output** noting the causal filter's burn-in span and its group delay across the passband (from `group_delay_causal()`) — check these before treating early windows or "current" values as reliable.

---

## The Analysis Pipeline

```
1. Data loading (0_load_financial_data.py)
   ↓
2. Causal preprocessing — demean / detrend / bandpass, one-way filter (1_ts_processing.py: preprocess_causal)
   ↓
3. Sliding-window loop, one iteration per window (backward-anchored: each window
   only ever uses data up to its own end date):
   ├─ Stationarity tests — ADF, KPSS, ERS (2_stationarity_checks.py)
   ├─ OU parameter estimation — 5 methods available (3_ou_parameters_fitting.py)
   ├─ Goodness-of-fit diagnostics (4_fitting_diagnostics.py)
   └─ IV-FDT computation (5_ivfdt_core.py)
   ↓
4. Results export — figures (6_ivfdt_plotting.py), CSV/npz/markdown (7_results_writer.py)
```

---

## Customization (Edit the Config Cell Near the Top of the Notebook)

```python
TICKER_SET               = 'TICKERS_2015_1_GICS'  # which ticker panel to load — see 0_README_Financial_Data_TS.md
WINDOW_MONTHS             = 24        # sliding window width, months
STEP_MONTHS               = 1         # advance per step, months (1 = densest monthly scan)
WINDOW_PREPROCESS         = 'global'  # 'global' (causally filter full series once) | 'local' (filter each window independently, cold-start each time — worse burn-in cost)
GLOBAL_DETREND            = False     # keep False for genuine causality — see 1_README_TS_Processing.md sec 5.4
OU_METHOD_WINDOWS         = 'mle'     # 'yule-walker' | 'mle' | 'lse' | 'em' | 'robust'
VAR_ORDER_WINDOWS         = None      # None = standard OU; integer >= 2 = VAR(p) companion embedding
GRADIENT_DESCENT_WINDOWS  = True      # refine Gamma via gradient descent (Q fixed)
VARIANCE_NORMALIZATION    = False     # I_var (True, normalised) vs I_inf (False, raw)
```

No code changes needed elsewhere — everything downstream reads from this block.

---

## Key Concepts (Minimal Math)

**OU model** — linear mean-reverting dynamics, described by a damping matrix Γ and noise covariance Q.

**IV-FDT** — measures how far the system is from equilibrium:
- I∞ = 0 → detailed balance (equilibrium)
- I∞ ≠ 0 → nonequilibrium; the antisymmetric part measures directional (time-irreversible) flows between stocks.

**Global metrics** (evolution plots):
- `I_self_rms` — each stock's own deviation from FDT
- `I_cross_rms` — cross-stock (network) nonequilibrium
- `I_skew_rms` — net directional/asymmetric violation across the whole system

**Perturbability (χ∞)** — how strongly the system responds to a small nudge in one node; high = tightly coupled, low = localized response.

**Causal filter burn-in** — the leading span (~756 trading days by default) of any causally-filtered run where the filter hasn't yet "seen" enough history to settle. Not trimmed, just flagged — windows overlapping it are marked `[BURN-IN OVERLAP]` in the notebook's window-splitting output.

**Causal filter group delay** — the causal filter's output at time `t` reflects the true signal from some time before `t`, with the lag depending on frequency (worse near the low-frequency/annual cutoff). `group_delay_causal()` quantifies this — check it before treating the "current" filtered value as a live signal.

---

## Module Architecture

```
0_load_financial_data.py    ← Load US (S&P 500) daily prices (yfinance), convert to log-returns
1_ts_processing.py          ← Align, demean/detrend/bandpass (causal + non-causal paths), plot, persist
2_stationarity_checks.py    ← ADF / KPSS / ERS unit-root tests
3_ou_parameters_fitting.py  ← Fit OU model (5 estimators) or VAR(p)
4_fitting_diagnostics.py    ← Goodness-of-fit scoring and diagnostics
5_ivfdt_core.py             ← Core IV-FDT equations
6_ivfdt_plotting.py         ← Figures (heatmaps, evolution, sector-grouped flows)
7_results_writer.py         ← Export to CSV / npz / markdown
```

The notebook loads these as plain modules (via `importlib`, not package imports) and calls their functions explicitly — no hidden pipeline object.

---

## Interpreting Results

- **Rising `I_skew_rms`** → the market is becoming more "driven" (further from equilibrium) — often coincides with stress periods (see the Appendix's crisis annotations).
- **Falling `I_skew_rms`** → relaxation toward equilibrium.
- **IV-FDT heatmap**: red/hot cells = strong nonequilibrium at that stock pair; blue/cool = weak.
- **Perturbability map**: hot = perturbing this stock strongly moves others; cool = weak coupling.
- Treat any window flagged `[BURN-IN OVERLAP]`, or any metric evaluated within the group-delay lag of "now", with reduced confidence.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ImportError: No module named...` | `pip install numpy pandas scipy scikit-learn statsmodels matplotlib yfinance` |
| Data not downloading | Check internet; first run takes a few minutes, then `data/` caches it |
| Appendix notebook: `FileNotFoundError` on the `.npz` | Its config block (`TICKER_SET`, `WINDOW_MONTHS`, `STEP_MONTHS`, `OU_METHOD_WINDOWS`, ...) must exactly match the main notebook's run — that's what determines the results folder name |
| OU estimation fails / NaNs | Try a longer window, a different `OU_METHOD_WINDOWS`, or `VAR_ORDER_WINDOWS=None` |
| Figures not saved | Set `SAVE_FIGS = True` (and `SAVE_ANIM`, `SAVE_RESULTS_npz`, `SAVE_RESULTS_md` as needed) in the config cell |
| Animation cell errors on `ffmpeg` | Install the `ffmpeg` system binary, not just the Python package |
| Most/all early windows flagged `[BURN-IN OVERLAP]` | Normal for a short series relative to `GLOBAL_BANDPASS`'s low cutoff — the causal filter needs ~756 days of history before its output is trustworthy; either accept those windows as unreliable or use a longer history |

---

## For Researchers

### Compare estimators
```python
ou_mod.compare_estimation_methods(data)  # runs all 5 methods, shows comparison
```

### Fine-tune gradient-descent refinement
```python
GD_PARAMS_WINDOWS = dict(
    tau_lag1=1, tau_lag2=2, max_iter=5000, loss_type='mse_norm',
    lambda_gamma=0.01,
)
```

### Use your own tickers / data
1. Data must be a `{name: pd.Series}` dict with a `DatetimeIndex`, or adapt `0_load_financial_data.py`'s loader signature.
2. `align_nodes()` in `1_ts_processing.py` aligns everything to the largest common window.
3. Everything downstream is domain-agnostic — it operates on a `(T, N)` array regardless of what the columns represent.

---

## File Organization

```
FDT_Markets_OU_Sliding-Windows_causal/
├── QUICKSTART.md                     ← You are here
├── README.md                         ← Detailed module documentation
├── MODULE_IMPORT_GUIDE.md            ← Module usage reference
├── 0_load_financial_data.py
├── 0_README_Financial_Data_TS.md
├── 1_ts_processing.py
├── 1_README_TS_Processing.md         ← Causal vs. non-causal discussion (start here)
├── 2_stationarity_checks.py
├── 2_README_Stationarity_Checks.md
├── 3_ou_parameters_fitting.py
├── 3_README_OU_Parameters_Fitting.md
├── 4_fitting_diagnostics.py
├── 4_README_Goodness_of_Fit.md
├── 5_ivfdt_core.py
├── 6_ivfdt_plotting.py
├── 7_results_writer.py
├── _Filter_Settings.md
├── _IVFDT_equations.md
├── plot_config.py
├── IVFDT_Markets_Standard_OU_windows_overlapping.ipynb
├── IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb
├── a_run_Notebook_Market_Overlapping_Main_parallel.py
├── a_run_Notebook_Market_Overlapping_Main_serie.py
├── b_run_Notebook_Market_Overlapping_Appendix.py
├── data/                                       ← Auto-created: cached downloaded price data
└── Results_notebook_overlapping_windows_causal/  ← Auto-created: figures, CSV/npz/markdown results
```

---

## Next Steps

1. **Run the main notebook** with default settings first.
2. **Run the Appendix notebook** against the same config to see crisis-period annotations.
3. **Explore**: vary `WINDOW_MONTHS`, `OU_METHOD_WINDOWS`, `WINDOW_PREPROCESS`.
4. **Read `1_README_TS_Processing.md`** for the full causal-vs-non-causal filtering discussion, then `README.md` for the rest of the modules.

---

**Questions?** Check `README.md`, the individual `N_README_*.md` files, or the docstrings in each module.
