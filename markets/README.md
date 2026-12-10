# IV-FDT Analysis Framework — Code Structure & Documentation

> ## Causal vs. non-causal preprocessing
>
> `1_ts_processing.py` provides **two** preprocessing paths: `preprocess()`
> (zero-phase, non-causal) and `preprocess_causal()` (one-way, causal), plus
> `group_delay_causal()` to quantify the causal path's phase lag. Every other
> module (`0`, `2`–`7`) is agnostic to which one fed it — none of that math
> cares how `X` was filtered upstream, only that it's a `(T, N)` array. See
> `1_README_TS_Processing.md` for the full discussion and when to use which.
>
> **Use `preprocess_causal()`** when the filtered series (or anything fit on
> it) needs to be valid for real-time / predictive use — i.e. output at time
> `t` must never depend on data from `t' > t`.
> **Use `preprocess()`** for purely descriptive / in-sample analysis of a full
> historical series, where the zero-phase filter's cleaner passband (no phase
> distortion) is worth the non-causality.
>
> Both notebooks in this project use the causal path by default:
> - `IVFDT_Markets_Standard_OU_windows_overlapping.ipynb` — its `'global'` and
>   `'local'` preprocessing modes both call `preprocess_causal()`. Window
>   construction is backward-anchored (`WINDOW_TIME='end'`, each window spans
>   `[end - WINDOW_MONTHS, end]`), so a window's OU fit never looks past its
>   own end date — see `1_README_TS_Processing.md` §9.
> - `IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb`
>   — standalone (reads the main notebook's saved `.npz` results, doesn't
>   filter anything itself).
>
> No cached data or generated results are copied (regenerate them here as
> needed).

## Overview

This is a clean, production-ready implementation of the **Integral Violation of the Fluctuation-Dissipation Theorem (IV-FDT)** framework for analyzing multivariate financial (US equities, S&P 500 constituents) time series with a fully causal preprocessing/window pipeline. The code is organized into modular, self-contained components with minimal dependencies and no dead code.

**Total codebase: ~6,750 lines of Python (11 core modules + 3 runner scripts)**

---

## Module Architecture

### **Core Processing Pipeline (Numbered Modules)**

These modules implement the numbered IV-FDT analysis pipeline (0–7), plus two
unnumbered companion modules (`4a_gof_primary_tier1.py`, `4e_window_validation.py`)
that plug into steps 3–4 of the sliding-window loop.

### **0. Data Loading**

#### **`0_load_financial_data.py`** (~44 KB)
**Data loading for US stock daily closing prices**

Provides data loader, ticker lists, and sector-mapping utilities:
- `load_financial_series(tickers, date_start, date_end, source, use_returns)` — Download from Yahoo Finance (yfinance) or read bundled CSV; returns log-returns by default
- `TICKERS_1985_2_GICS`, `TICKERS_1995_2_GICS`, `TICKERS_2005_2_GICS`, `TICKERS_2015_2_GICS` — Curated 22-stock cross-sector selections (2 per GICS sector) for different study periods
- `TICKERS_1985_1_GICS`, `TICKERS_1995_1_GICS`, `TICKERS_2005_1_GICS`, `TICKERS_2015_1_GICS` — Reduced 11-stock panels (1 per GICS sector, market-cap leader); well-conditioned for short rolling windows
- `DEFAULT_TICKERS` — Alias for `TICKERS_1985_2_GICS` (oldest set with most history)
- `ALL_TICKERS` — All 503 S&P 500 constituents (current index membership)
- `SECTOR_MAP` — Dict: ticker → GICS sector
- `get_sector_order(node_names)` — Reorder nodes by sector (for grouped heatmaps)
- `get_sector_colors(node_names)` — Consistent sector-colour mapping for plots

**Data sources:**
- `source='yfinance'` (default): Downloads adjusted closing prices via `pip install yfinance`

**Used by:** Financial / econophysics notebooks

**See also:** `1_README_Financial_Data_TS.md` for full technical details

---

#### **1. `1_ts_processing.py`**
**Time series preprocessing and visualization (causal + offline paths)**

- `preprocess()` — Demean, detrend, bandpass filter time series (zero-phase, **non-causal** — descriptive/in-sample use only)
- `preprocess_causal()` — Same transforms, **causal** one-way filter (`sosfilt`), safe for real-time/predictive use; returns a burn-in sample count instead of trimming
- `fit_validation_preprocessor()` / `transform_validation_test()` — Fit demean/detrend/filter state on a chronological train split and apply it (causally, no leakage) to the held-out test split; used by `4e_window_validation.py`
- `group_delay_causal()` — Quantifies the frequency-dependent phase lag introduced by the causal filter, across the passband
- `plot_time_series()` / `plot_raw_vs_processed()` — Plot raw vs. processed time series
- `save_processed()` / `load_processed()` / `export_csv()` — Save/reload processed data (NPZ, CSV)
- `align_nodes()` — Align a dict of per-node series onto a common node ordering

**Used by:** Notebooks, data preparation workflows. See `1_README_TS_Processing.md` for which path to use when.

---

#### **2. `2_stationarity_checks.py`** (15 KB)
**Stationarity testing and diagnostics**

Implements three complementary unit-root tests:
- ADF (Augmented Dickey-Fuller)
- KPSS (Kwiatkowski-Phillips-Schmidt-Shin)
- ERS DF-GLS (Elliott-Rothenberg-Stock)

Functions:
- `test_multivariate_stationarity()` — Run all three tests, apply consensus rule
- `plot_stationarity_summary()` — Heatmap of stationarity results
- `create_stationarity_summary_table()` — Summary table for export
- `save_stationarity_csv()` — Export to CSV

**Used by:** Data validation, both notebooks

---

#### **3. `3_ou_parameters_fitting.py`** (52 KB)
**OU/VAR parameter estimation**

Implements 5 estimators for the Ornstein-Uhlenbeck (OU) model:
- `yule-walker` — Method of moments (default for long series)
- `mle` — Maximum likelihood (standard)
- `lse` — MLE with finite-sample correction (short windows)
- `em` — EM with Kalman filter (ill-conditioned data)
- `robust` — Self-weighted OLS (outlier-robust)

Core functions:
- `estimate_ou_parameters()` — Main OU fitting function
- `estimate_var_parameters()` — VAR(p) fitting via companion embedding
- `refine_ou_gamma_gradient_descent()` — L-BFGS-B refinement (single start)
- `refine_ou_gamma_multistart()` — L-BFGS-B with multiple random starts
- `select_var_order()` — AIC/BIC model selection
- `compare_estimation_methods()` — Compare all 5 methods

**Used by:** Both notebooks for parameter estimation

---

#### **4. `4_fitting_diagnostics.py`** (~24 KB)
**Auxiliary residual diagnostics**

R², residual-whiteness, and numerical-consistency checks — none of these are
part of the scored GoF (see `4a_gof_primary_tier1.py` below); they are useful
context reported alongside it. Full detail in `4_README_Goodness_of_Fit.md`.

Core functions:
- `compute_model_diagnostics()` — R², Ljung-Box, Hosking, Jarque-Bera, ADF, Q/V relative errors, Lyapunov residual
- `compute_phi_standard_errors()` — SE for transition matrix Φ
- `compute_effective_sample_size()` — Account for autocorrelation in sample size
- `plot_phi_significance()` — Plot Φ with a t-stat significance mask (optional; not called by the notebook by default)

**Used by:** Main notebook, section 4.1 (auxiliary diagnostics)

---

#### **`4a_gof_primary_tier1.py`** (~7 KB) — Primary GoF module

**Harmonized Tier-1 structural GoF: FC & COVτ pattern/amplitude match**

The scored goodness-of-fit metric used in the manuscript, computed
independently of `4_fitting_diagnostics.py`. Full off-diagonal Pearson-r
pattern match and $1-\text{NRMSE}$ amplitude match between the fitted OU
model and the data, per window, with an explicit fit-lag vs.
independent-lag distinction. Same methodology as the neuro application;
cross-checked by the read-only audit in `4c_gof_tier1_markets.py`
(shared metric helpers in `4b_gof_metrics.py`). Full detail in
`4_README_Goodness_of_Fit.md`, Section 13.

Core functions:
- `compute_gof_window()` — Metrics for one already-fitted window
- `compute_gof_evolution()` — Loop across all sliding windows
- `plot_gof_evolution()` / `plot_gof_amplitude_evolution()` — The two companion time-evolution figures

**Used by:** Main notebook, section 4.3 (primary GoF)

---

#### **`4e_window_validation.py`** (~11 KB) — Out-of-sample validation

**Chronological held-out forecast validation, per window**

Complements the in-sample GoF metrics above: fits on the first
`train_fraction` of each window's rows and scores forecast skill (multiple
horizons, multiple covariance lags) on the held-out remainder, using the
causal, leakage-free `fit_validation_preprocessor()` / `transform_validation_test()`
pair from `1_ts_processing.py`.

Core function:
- `validate_ou_window()` — Fit/score one window's chronological train/test split

**Used by:** Main notebook, section 2.3 (alongside the main per-window OU fit)

---

#### **5. `5_ivfdt_core.py`** (9.7 KB)
**Core IV-FDT mathematics**

Implements the central IV-FDT equations:
$$I_\infty = V_\infty - \frac{1}{2}\Gamma^{-1}Q$$

Core functions:
- `compute_ivfdt()` — Raw IV-FDT matrix
- `compute_variance_normalized_ivfdt()` — Z-scored version (scale-invariant)
- `decompose_symmetric_antisymmetric()` — Separate symmetric (magnitude) and antisymmetric (directional) components
- `compute_global_metrics()` — Global RMS metrics (I_self, I_cross, I_tot, I_skew)
- `compute_node_metrics()` — Per-node metrics
- `compute_perturbability_map()` — Susceptibility χ∞ (describes response to perturbations)

**Used by:** Both notebooks for IV-FDT analysis

---

#### **6. `6_ivfdt_plotting.py`** (~17 KB)
**Sector-grouped flow animations**

Two animated, publication-quality figures over the sliding-window sequence:
- `plot_financial_ianti_flows_anim()` — Sector-grouped heatmap + net-outflow bar animation for $I_{\mathrm{anti}}$ (antisymmetric FDT-violation flow)
- `plot_financial_jss_flows_anim()` — Sector-grouped heatmap + net-current bar animation for probability current $J_{ss}$

Both group nodes by GICS sector (via `0_load_financial_data.py`'s `get_sector_order`/`get_sector_colors`) and render one frame per window, saved as `.mp4`/`.gif`.

**Used by:** Main notebook, Section 6.2–6.3 (animations)

---

#### **7. `7_results_writer.py`** (~32 KB)
**Results export and tabulation**

Exports sliding-window analysis results to CSV and markdown:
- `write_window_validation_summary()` — Markdown summary of out-of-sample forecast-validation results (from `4e_window_validation.py`)
- `write_window_analysis_summary()` — Markdown summary across all windows (stationarity, GoF, IV-FDT metrics)
- `write_window_by_window_details()` — Detailed per-window results table

**Used by:** Main notebook, closing cells (Appendix 2)

---

## Notebook Architecture

### **Active Notebooks**

#### **1. `IVFDT_Markets_Standard_OU_windows_overlapping.ipynb`**
**Overlapping sliding-window analysis (main notebook)**

Runs the full causal pipeline over a densely stepped sequence of sliding windows. Sections (see the notebook's own Table of Contents):
0. Setup — module loading, configuration
1. Data loading and causal preprocessing
2. Sliding-window loop: split time series → per-window stationarity checks → OU fitting → GoF diagnostics → IV-FDT computation → assemble 3-D result arrays
3. Stationarity evolution across windows
4. Goodness-of-fit evolution — R²/scalar diagnostics (4.1) and the primary Tier-1 GoF metrics from `4a_gof_primary_tier1.py` (4.3)
5. IV-FDT evolution — global scalar metrics, node-level metrics, matrix-element trajectories, Γ/Q diagonals
6. Animations — IV-FDT matrix animation and sector-grouped flow animations ($I_{\mathrm{anti}}$, $J_{ss}$)
- Appendix 1: save all arrays to `.npz`
- Appendix 2: save results to markdown (via `7_results_writer.py`, including the out-of-sample validation summary from `4e_window_validation.py`)

Window construction is backward-anchored (`WINDOW_TIME='end'`): each window's OU fit never looks past its own end date (see `1_README_TS_Processing.md` §9).

---

#### **2. `IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb`**
**Financial-crisis annotation appendix (standalone)**

Does not rerun the sliding-window analysis. Loads the main notebook's saved `.npz` results and re-plots the IV-FDT evolution (global metrics, node-level metrics, matrix trajectories, Γ/Q diagonals) with bull/bear market phases and financial-crisis date spans (Black Monday, dot-com, GFC, COVID-19) overlaid for interpretation.

---

## Data & Configuration

### **Data Sources**

- **NYSE/NASDAQ Stocks (financial):** S&P 500 constituents. Curated ticker panels of 11 or 22 cross-sector stocks across four historical start dates (`TICKERS_1985_*`, `TICKERS_1995_*`, `TICKERS_2005_*`, `TICKERS_2015_*`) are provided by `0_load_financial_data.py`, plus the full 503-ticker `ALL_TICKERS` universe.
  - Data: downloaded from Yahoo Finance via `yfinance` (requires `pip install yfinance`) by `0_load_financial_data.py`, cached locally in `data/`. Adjusted prices are revised by the provider over time, so a fresh download may differ slightly from the cached copy used in the paper; the derived sliding-window results used for the figures are on Zenodo (DOI: [10.5281/zenodo.24835553](https://doi.org/10.5281/zenodo.24835553), see the top-level README).
  - Sector classification: GICS sectors, embedded in `SECTOR_MAP`

### **Raw $\mathbf{I}_\infty$, not variance-normalised**

The market results in the paper use the **raw** integral violation $\mathbf{I}_\infty$
(`VARIANCE_NORMALIZATION = False` in the main notebook), deliberately **not** the
variance-normalised $\mathbf{I}_\infty^{(\mathrm{var})}$ used for the brain data. Setting
`VARIANCE_NORMALIZATION = True` computes the metrics on $\mathbf{I}_\infty^{(\mathrm{var})}$
instead; this is not the configuration reported in the paper.

### **Configuration (Edit in Main Notebook, Section 0b)**

```python
TICKER_SET              = 'TICKERS_2015_1_GICS'  # Ticker panel to load
WINDOW_MONTHS           = 24        # Sliding-window width, months
STEP_MONTHS             = 1         # Step between windows, months
WINDOW_TIME             = 'end'     # Window anchoring: 'start' | 'center' | 'end'
WINDOW_PREPROCESS       = 'global'  # 'global' (shared filtered series) | 'local' (per-window causal filter)
VARIANCE_NORMALIZATION  = False     # paper setting: raw I_inf. True -> I_var (z-scored)
GRADIENT_DESCENT_WINDOWS = True     # Refine OU estimates via multistart L-BFGS-B
N_STARTS                = 20        # Number of GD random starts
SAVE_ALL                = True      # Master switch for SAVE_FIGS / SAVE_ANIM / SAVE_RESULTS_npz / SAVE_RESULTS_md
```

---

## Usage Examples

### **Quick Start: Run a Notebook**

```bash
cd /path/to/code
jupyter notebook IVFDT_Markets_Standard_OU_windows_overlapping.ipynb
```

The notebook handles all imports, data loading, and analysis. No manual function calls needed.

### **Programmatic Use (Legacy)**

If you want to use the analysis functions from Python:

```python
import numpy as np
import pandas as pd
import importlib, sys, os

# Register numbered modules
_HERE = os.path.dirname(__file__)
def _load(filename, plain_name):
    spec = importlib.util.spec_from_file_location(
        plain_name, os.path.join(_HERE, f'{filename}.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[plain_name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load modules
stat_mod = _load('2_stationarity_checks', 'stationarity_checks')
ou_mod   = _load('3_ou_parameters_fitting', 'ou_parameters_fitting')
core_mod = _load('5_ivfdt_core', 'ivfdt_core')

# Example: Fit OU to window data
data = df.loc[mask].values  # (T, d) array
Gamma, Q, V_inf, Phi = ou_mod.estimate_ou_parameters(
    data, method='yule-walker', dt=1.0)

# Compute IV-FDT
I_var, I_inf = core_mod.compute_variance_normalized_ivfdt(V_inf, Gamma, Q)
metrics = core_mod.compute_global_metrics(I_var)
print(f"I_skew_rms = {metrics['I_skew_rms']:.5f}")
```

---

## Mathematical Foundations

### **Core Equations**

**Ornstein-Uhlenbeck process:**
$$\dot{\mathbf{x}}(t) = -\Gamma\,\mathbf{x}(t) + \boldsymbol{\eta}(t)$$

**Stationary covariance (Lyapunov equation):**
$$\Gamma V_\infty + V_\infty \Gamma^\top = Q$$

**Integral Violation of FDT (thermodynamic limit):**
$$I_\infty = V_\infty - \frac{1}{2}\Gamma^{-1}Q$$

**At equilibrium:** $I_\infty = 0$ (detailed balance)  
**Out of equilibrium:** $I_\infty \neq 0$ (distance from equilibrium)

**Variance-normalized (z-scored):**
$$I_\infty^{(\mathrm{var})} = \mathbf{S}^{-1} I_\infty \mathbf{S}^{-1}, \quad \mathbf{S} = \sqrt{\mathrm{Diag}(V_\infty)}$$

This removes dependence on signal amplitude and units.

---

## Directory Organization

```
markets/
├── 0_load_financial_data.py                          # Data loader — US (S&P 500) stocks
├── 0_README_Financial_Data_TS.md                     # Technical docs — financial data
├── 1_ts_processing.py                                # Time series preprocessing (causal + non-causal paths)
├── 1_README_TS_Processing.md                         # Causal-vs-offline discussion (start here)
├── 2_stationarity_checks.py                          # Unit-root tests
├── 2_README_Stationarity_Checks.md
├── 3_ou_parameters_fitting.py                         # OU/VAR estimation (5 methods)
├── 3_README_OU_Parameters_Fitting.md
├── 4_fitting_diagnostics.py                            # Auxiliary GoF diagnostics & visualization
├── 4_README_Goodness_of_Fit.md
├── 4a_gof_primary_tier1.py                                # Primary Tier-1 GoF metric (FC & COVτ)
├── 4b_gof_metrics.py                                      # Shared mask/metric helpers for Tier-1 GoF
├── 4c_gof_tier1_markets.py                                # Read-only audit: independent cross-check
├── 4d_plot_gof_tier1_markets_evolution.py                 # Evolution figure for the audit above
├── 4e_window_validation.py                                # Out-of-sample (80/20 held-out) forecast validation
├── app_holdout_validation_appendix.py                      # Summary stats + markdown report, held-out validation
├── app_plot_holdout_validation_evolution.py                # Evolution figures for held-out validation
├── 5_ivfdt_core.py                                     # IV-FDT core algorithms
├── 6_ivfdt_plotting.py                                 # Sector-grouped flow animations
├── 7_results_writer.py                                 # Results export (CSV, markdown)
├── IVFDT_Markets_Standard_OU_windows_overlapping.ipynb              # Main sliding-window notebook — uses preprocess_causal()
├── IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb  # Appendix — standalone, reads main notebook's .npz output
├── IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Holdout_Validation.ipynb  # Appendix — standalone, reads main notebook's .npz output
├── App_README_Appendix_Holdout_Validation.md
├── run_Notebook_Market_Overlapping_Main_parallel.py    # Runner (parallel) for the main notebook
├── run_Notebook_Market_Overlapping_Main_serie.py       # Runner (serial) for the main notebook
├── run_Notebook_Market_Overlapping_Appendix.py         # Runner for the appendix notebook
├── plot_config.py                                      # Shared matplotlib style config
├── tests/                                              # pytest unit tests — see tests/README.md
├── _Filter_Settings.md                                 # Filter settings & rationale
├── _IVFDT_equations.md
├── MODULE_IMPORT_GUIDE.md
├── QUICKSTART.md
├── README.md                                           # This file
├── data/                                               # Auto-created on first run (downloaded/cached price data)
└── Results_notebook_overlapping_windows_causal/         # Auto-created when the main notebook runs (figures, CSV/npz/markdown results)
```

---

## For Reviewers & Reproducibility

### **How to Verify Results**

1. **Install dependencies:**
   ```bash
   pip install numpy pandas scipy matplotlib statsmodels
   ```

2. **Run the notebook:**
   ```bash
   jupyter notebook IVFDT_Markets_Standard_OU_windows_overlapping.ipynb
   ```

3. **Check figures and results:**
   - Figures save to `Results_notebook_overlapping_windows_causal/<TICKER_SET>/Windows_[...]/` by default
   - CSV/NPZ exports contain numeric results
   - Markdown summaries provide interpretability

### **Reproducibility Notes**

- All random operations use explicit seeds (see notebook config cells; GD multistart refinement seeds each start)
- Price data is downloaded fresh via `yfinance` on first run, then cached locally
- Results are deterministic given the same input data and random seed
- Code is platform-independent (Linux, macOS, Windows)

### **Test Suite**

```bash
python3 -m pytest tests/ -q
```

38 tests across 7 files, each loading exactly one project-root module via
`importlib.util` (no test file is imported by anything outside `tests/`,
and `tests/` is otherwise self-contained — see `tests/README.md` for full
per-test detail):

| Test file | Tests | Module under test | Covers |
|---|---|---|---|
| `test_gof_metrics.py` | 4 | `4b_gof_metrics.py` | Full-off-diagonal vs. upper-triangle masking, masked MSE/RMSE, NaN-on-constant-input |
| `test_gof_primary_tier1.py` | 4 | `4a_gof_primary_tier1.py` | Golden-value reproduction of `r_FC`/`r_COVtau`/NRMSE against a real saved fit; evolution-figure legend labels |
| `test_gof_tier1_markets.py` | 5 | `4c_gof_tier1_markets.py` | Independent audit reproduces `4a`'s golden values; window date-slicing; per-window/whole-run shape and ordering |
| `test_notebook_validation_causal_preprocessing.py` | 3 | Main notebook (cells 19, 63) + `1_ts_processing.py` + `4e_window_validation.py` | Extracted notebook cell source, exec'd against a synthetic namespace: confirms train-fitted (not offline) causal preprocessing, no leakage, correct saved protocol label |
| `test_results_writer.py` | 1 | `7_results_writer.py` | Preprocessing-availability count in the written summary |
| `test_validation_preprocessing.py` | 8 | `1_ts_processing.py` | Train/test-fit invariance, causal filter continuation matches one-pass filtering, detrend uses only train data, edge cases (non-finite input, empty test split) |
| `test_window_validation.py` | 12 | `4e_window_validation.py` | Chronological 80/20 split correctness, callback preprocessing carries filter state, baseline skill metrics, every failure mode's `status` string, covariance validity/symmetrization rules |

---

## Support & Maintenance

### **Code Organization Principles**

1. **Modularity** — Each `.py` file solves one problem
2. **Transparency** — Notebooks show explicit loops, not hidden function calls
3. **Clarity** — Mathematical symbols match code variable names
4. **Minimalism** — No unused code, imports, or dependencies
5. **Documentation** — Every public function has a docstring

### **If You Need to Extend**

- **Add a new estimator?** Modify `3_ou_parameters_fitting.py`
- **Add a new metric?** Modify `5_ivfdt_core.py` and `6_ivfdt_plotting.py`
- **Add a new data source?** Create a new data-loading module like `0_load_financial_data.py`
- **Change window strategy?** Edit the notebook's Section 0b config (`WINDOW_MONTHS`, `STEP_MONTHS`, `WINDOW_TIME`)
- **Change the GoF metric?** Modify `4a_gof_primary_tier1.py`; keep `4c_gof_tier1_markets.py` in sync as an independent cross-check

---

## Publication Metadata

**Codebase version:** Final (cleaned for publication)  
**Lines of code:** ~6,350 (10 active modules)  
**Dependencies (core):** numpy, pandas, scipy, statsmodels, matplotlib  
**Dependencies (financial):** yfinance (required; `pip install yfinance`)  
**Python version:** 3.8+  
**License:** MIT (see `../LICENSE`)  

---

*Last updated: August 2026*
*For questions or issues, contact: monti@ifir-conicet.gov.ar*
