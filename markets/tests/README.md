# Test Suite

Pytest regression tests for this project's Python modules. Each test file
loads exactly one module from the project root via `importlib.util`
(modules can't be `import`ed normally since most filenames start with a
digit) and is otherwise self-contained — nothing outside `tests/` imports
from `tests/`; this directory is a leaf in the dependency graph.

Run the full suite from the project root:

```bash
python3 -m pytest tests/ -q
```

38 tests, all green as of 2026-08-27 (verified after the `4a`-`4g`/`app_`
rename described in `README.md` and `4_README_Goodness_of_Fit.md`).

## What each file covers

### `test_gof_metrics.py` — tests `4b_gof_metrics.py`
Unit tests for the shared mask/metric helpers used by both the primary
Tier-1 GoF (`4a`) and its independent audit (`4c`): full-off-diagonal vs.
upper-triangle masking agree on symmetric matrices but differ on
asymmetric ones (confirms the project's deliberate full-off-diagonal
choice actually changes the result for directed structure); masked
MSE/RMSE only see the masked entries; Pearson r on a constant matrix
returns NaN rather than raising.

### `test_gof_primary_tier1.py` — tests `4a_gof_primary_tier1.py`
- `test_compute_gof_window_reproduces_known_values` / `..._evolution_...` —
  golden-value regression tests: given the real, already-fitted
  `Γ`/`Q`/`X` from a saved run (`Results_notebook_overlapping_windows_causal/
  TICKERS_2015_2_GICS/...`), `compute_gof_window()`/`compute_gof_evolution()`
  must reproduce the documented `r_FC`, `r_COVtau` (τ=1,2,3), and NRMSE
  values to `rtol=1e-4` (loosened from `1e-6` — the source `Γ`/`Q` come
  from multistart gradient descent, which isn't bit-reproducible across
  runs at 6-digit precision).
- `test_plot_gof_evolution_...` / `test_plot_gof_amplitude_evolution_...` —
  the two companion evolution figures carry the correct fit-lag vs.
  independent-lag legend labels (e.g. `"r_COVtau (tau=3, independent)"`).

### `test_gof_tier1_markets.py` — tests `4c_gof_tier1_markets.py`
The independent, read-only audit script's own reimplementation of the
Tier-1 GoF math, cross-checked against the same golden values as `4a`
(same `r_FC`/`r_COVtau` numbers, same `rtol=1e-4` rationale). Also checks
`empirical_window_slice()` recovers the exact documented date range for a
known window, and that `compute_tier1_markets()` returns one finite-`r_FC`
row per window with `window_ends` sorted and spanning the full run.

### `test_notebook_validation_causal_preprocessing.py` — tests the main
notebook (`IVFDT_Markets_Standard_OU_windows_overlapping.ipynb`) directly,
plus `1_ts_processing.py` and `4e_window_validation.py`
Extracts real notebook cell source by index (cell 19 = the sliding-window
fit loop, cell 63 = the results-save cell) via `ast`/`exec()` and runs it
against a hand-built synthetic namespace (fake tiny series, fake OU fit,
real preprocessing/validation modules) — checking without needing real
market data or a real GD fit that: the validation cell uses
`fit_validation_preprocessor`/`transform_validation_test` (train-fitted,
not offline/acausal) preprocessing; the saved `.npz` records
`'causal_train_fitted_v1'` as the preprocessing protocol; and the
extracted cell's actual runtime behavior (train/test split boundary,
preprocessing state carried from train fit into test transform, no
leakage) matches that label. This synthetic namespace must be kept in
sync by hand whenever the real notebook cells gain a new free variable —
see the 2026-08-27 fix that added `TICKER_SET`, `EXCLUDE_TICKERS`,
`VARIANCE_NORMALIZATION`, `GD_MULTISTART_WINDOWS`, `N_STARTS`, and
`gof_primary_result` after the notebook grew references to them.

### `test_results_writer.py` — tests `7_results_writer.py`
One test: `write_window_validation_summary()` correctly reports "0
unavailable" when every window's `preprocessing_status` is the causal
protocol label.

### `test_validation_preprocessing.py` — tests `1_ts_processing.py`
`fit_validation_preprocessor()`/`transform_validation_test()`, the
train-only-fitted preprocessing pair used by both the held-out validation
(`4e`) and the notebook cell above: fitting on the same train prefix twice
gives identical state and identical transformed output regardless of what
follows in the test split (no leakage from test into train); the causal
(stateful, `sosfilt` with `zi=`) bandpass filter continuation on the test
split exactly matches filtering the train+test concatenation in one pass
and slicing (i.e. the "resume the filter's own state" trick is correct,
not just close); detrend intercept/slope are fit only from train data and
don't change when the test split changes; demean-only and lowpass-only
configurations both work; non-finite train/test data raises
`ValueError` with a clear message; transforming an empty test split
returns a correctly-shaped empty array rather than erroring.

### `test_window_validation.py` — tests `4e_window_validation.py`
The largest file (12 tests) — the chronological 80/20 held-out validation
used by the secondary GoF appendix
(`App_README_Appendix_Holdout_Validation.md`). Covers: the train/test split
boundary and train-mean-centering are used correctly for the one-step
target/prediction and NLL; an injected `preprocess_callback` receives only
the train/test raw split (not the full data) and its fitted filter state
correctly carries over into the test transform (stateful, not cold-start —
checked by comparing against both); insufficient test observations for a
requested horizon produce an explicit `"insufficient_test_observations"`
status and NaN rather than a crash or silent wrong number; a `Sigma_eps`
returned by the fit callback is validated (rejected if singular,
indefinite, non-array, or overflow-raising) but never silently overrides
the OU-derived innovation covariance; default horizons (1,3,6,12) and
covariance lags (3,6,12) are always present in the result even when the
requested config is invalid, with per-field `*_status` fields explaining
why; invalid input data, invalid `train_fraction`, a failing fit callback,
and malformed fit-returned matrices each produce a distinct, documented
`status` string with covariance/residual diagnostics correctly marked
`"unavailable"` rather than computed on garbage; a materially asymmetric
derived `V_inf` is rejected as `"nonsymmetric_innovation_covariance"`
*before* symmetrizing (only float-noise-level asymmetry, ~1e-14, gets
silently symmetrized and proceeds).
