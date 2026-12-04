# Module Import Guide

Quick reference for importing and using the IV-FDT analysis modules.

## Module Loading Pattern (Notebooks)

All notebooks use this pattern to load numbered modules with clean names:

```python
import importlib.util
import sys
import os

_HERE = os.path.abspath('')

def _load(filename, plain_name):
    """Load a numbered module with a clean import name."""
    path = os.path.join(_HERE, f'{filename}.py')
    spec = importlib.util.spec_from_file_location(plain_name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[plain_name] = mod
    spec.loader.exec_module(mod)
    return mod
```

## Module Import Reference

| Module File | Import As | Common Usage |
|-------------|-----------|--------------|
| `0_load_financial_data.py` | `load_financial_data` | `fin_mod = _load('0_load_financial_data', 'load_financial_data')` |
| `1_ts_processing.py` | `ts_processing` | `ts_proc = _load('1_ts_processing', 'ts_processing')` |
| `2_stationarity_checks.py` | `stationarity_checks` | `stat_mod = _load('2_stationarity_checks', 'stationarity_checks')` |
| `3_ou_parameters_fitting.py` | `ou_parameters_fitting` | `ou_mod = _load('3_ou_parameters_fitting', 'ou_parameters_fitting')` |
| `4_fitting_diagnostics.py` | `fitting_diagnostics` | `diag_mod = _load('4_fitting_diagnostics', 'fitting_diagnostics')` |
| `5_ivfdt_core.py` | `ivfdt_core` | `core_mod = _load('5_ivfdt_core', 'ivfdt_core')` |
| `6_ivfdt_plotting.py` | `ivfdt_plotting` | `plot_mod = _load('6_ivfdt_plotting', 'ivfdt_plotting')` |
| `7_results_writer.py` | `results_writer` | `results_mod = _load('7_results_writer', 'results_writer')` |

Modules 1–7 are domain-agnostic.

## Complete Example (Financial Notebook Cell)

```python
print('Loading custom modules...')
fin_mod     = _load('0_load_financial_data',   'load_financial_data')  # ← swapped
ts_proc     = _load('1_ts_processing',         'ts_processing')
stat_mod    = _load('2_stationarity_checks',   'stationarity_checks')
ou_mod      = _load('3_ou_parameters_fitting', 'ou_parameters_fitting')
diag_mod    = _load('4_fitting_diagnostics',   'fitting_diagnostics')
core_mod    = _load('5_ivfdt_core',            'ivfdt_core')
plot_mod    = _load('6_ivfdt_plotting',        'ivfdt_plotting')
results_mod = _load('7_results_writer',        'results_writer')

print('✓ All modules loaded successfully')
```

## Common Function Calls

### 0. Load Financial Data (Stocks)
```python
# Download updated data for curated 16-stock set (yfinance required)
df = fin_mod.load_financial_series()

# Use the bundled 2000-2021 CSV (no internet)
df = fin_mod.load_financial_series(source='local')

# Custom tickers, custom date range
df = fin_mod.load_financial_series(
    tickers    = ['AIG', 'BA', 'CVX', 'DIS'],
    date_start = '2010-01-01',
    date_end   = '2023-12-31',
)

# Raw prices instead of log-returns
df = fin_mod.load_financial_series(use_returns=False)

# Get sector mapping
sectors = fin_mod.SECTOR_MAP   # {ticker: sector_name}

# Sort nodes by sector for grouped heatmaps
idx, names, sectors_list, bounds = fin_mod.get_sector_order(
    node_names, sector_map=fin_mod.SECTOR_MAP)
```

### 1. Preprocess Time Series
```python
# Apply preprocessing
X_proc = ts_proc.preprocess(
    X_raw,
    demean=True,
    detrend=True,
    bandpass=(1/120, 1/6),  # 10-year to 6-month
    dt=1.0
)

# Plot time series
ts_proc.plot_time_series(df, save_path='fig_timeseries.png')
```

### 2. Test Stationarity
```python
# Test all nodes
stationarity = stat_mod.test_multivariate_stationarity(
    X, node_names, significance_level=0.05
)

# Plot results
stat_mod.plot_stationarity_summary(
    stationarity, node_names,
    save_path='fig_stationarity.png'
)
```

### 3. Fit OU Parameters
```python
# Estimate Γ, Q, V∞, Φ
Gamma, Q, V_inf, Phi = ou_mod.estimate_ou_parameters(
    X, dt=1.0, method='yule-walker'
)

# Optional: refine with gradient descent
Gamma, Q, V_inf, Phi, gd_info = ou_mod.refine_ou_gamma_gradient_descent(
    X, Gamma, Q, dt=1.0,
    tau_lag1=1, tau_lag2=2,
    max_iter=5000
)
```

### 4. Compute GOF Diagnostics
```python
# Full diagnostics
diag = diag_mod.compute_model_diagnostics(
    X, Phi, Gamma, Q, V_inf, node_names, dt=1.0
)

# GOF score
gof = diag_mod.compute_gof_score(
    X, Phi, Gamma, Q, V_inf,
    dt=1.0, tau_lag1=1, tau_lag2=2
)
```

### 5. Compute IV-FDT
```python
# Variance-normalized IV-FDT
I_var, I_inf = core_mod.compute_variance_normalized_ivfdt(V_inf, Gamma, Q)

# Decompose into symmetric and antisymmetric parts
I_sym, I_anti = core_mod.decompose_symmetric_antisymmetric(I_var)

# Global metrics
metrics = core_mod.compute_global_metrics(I_var)

# Node metrics
node_metrics = core_mod.compute_node_metrics(
    I_var, I_anti, perturbability, node_names
)
```

### 6. Visualize Results
```python
# IV-FDT matrices
plot_mod.plot_ivfdt_matrices_grid(
    ou_results, node_names,
    save_path='fig_matrices.png'
)

# Financial: sector-grouped I_anti heatmap + net-outflow bars (section 6.2)
plot_mod.plot_financial_ianti_flows(
    win_ivfdt_results, node_names,
    sector_map = fin_mod.SECTOR_MAP,
    save_path  = 'fig_financial_ianti.png',
)

# Financial: sector-grouped J_ss heatmap + net-current bars (section 6.3)
plot_mod.plot_financial_jss_flows(
    win_ivfdt_results, node_names,
    sector_map = fin_mod.SECTOR_MAP,
    use_norm   = True,
    save_path  = 'fig_financial_jss.png',
)
```

### 7. Export Results
```python
# Write Markdown report
results_mod.write_markdown_report(
    results_dict, 'report.md'
)

# Save to CSV
results_mod.save_results_csv(
    results_dict, 'results.csv'
)
```

## Notes

- **Module naming:** File names use numbers (`0_`, `1_`, etc.), but imports use plain names
- **Why this pattern?** Makes numbered files sortable while keeping imports readable
- **Module order:** Follows the logical analysis pipeline from data loading to results export

---

