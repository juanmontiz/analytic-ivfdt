# Stationarity Checks

This document describes the stationarity tests and diagnostics implemented in
`2_stationarity_checks.py`, which is Step 2 of the pipeline.  The tests are run
on each univariate component of the processed multivariate time series before any
OU parameter fitting is performed.

---

## 1. Why Test for Stationarity?

The multivariate OU model assumes a stationary process with a well-defined
stationary covariance $V_\infty$.  If any component has a unit root (stochastic
trend), the Lyapunov-based recovery of $\Gamma$ and $Q$ is invalid.  The tests in
Step 2 flag such components before model fitting so that the analyst can choose an
appropriate remedy (differencing, detrending, or removing the node).

---

## 2. Tests

Three complementary tests are applied to each series.  They are complementary
because they test *opposite* null hypotheses: ADF and ERS test for a unit root,
while KPSS tests for stationarity.  Agreement between all three provides high
confidence; disagreement (typical in practice) calls for a moderately cautious
conclusion.

### 2.1 Augmented Dickey-Fuller (ADF)

| Property | Value |
|----------|-------|
| $H_0$ | Unit root (non-stationary) |
| $H_1$ | Stationary |
| Decision | Reject $H_0$ when $p < \alpha$ → evidence for stationarity |
| Regression | Intercept only (`regression='c'`) |
| Lag selection | AIC via `statsmodels.tsa.stattools.adfuller(autolag='AIC')` |

**Score:** $s_\text{ADF} = 1 - p_\text{ADF} \in [0, 1]$.  A score near 1
means strong evidence for stationarity; near 0 means strong evidence for a
unit root.

### 2.2 Kwiatkowski-Phillips-Schmidt-Shin (KPSS)

| Property | Value |
|----------|-------|
| $H_0$ | Stationary (level stationarity) |
| $H_1$ | Unit root |
| Decision | Fail to reject $H_0$ when $p > \alpha$ → evidence for stationarity |
| Regression | Level (`regression='c'`) |
| Lag selection | `nlags='auto'` (Newey-West bandwidth) |

**Score:** statsmodels clips KPSS $p$-values to $[0.01, 0.10]$.  The score is
rescaled linearly to $[0, 1]$:

$$
s_\text{KPSS} = \frac{p_\text{KPSS} - 0.01}{0.10 - 0.01},
\qquad \text{clipped to } [0, 1].
$$

A score near 1 means the series is comfortably stationary under KPSS; near 0
means the $H_0$ of stationarity is strongly rejected.  The coarser resolution of
KPSS scores (compared to ADF/ERS) is an inherent property of the clipped
$p$-value range.

### 2.3 Elliott-Rothenberg-Stock DF-GLS (ERS)

| Property | Value |
|----------|-------|
| $H_0$ | Unit root |
| $H_1$ | Stationary |
| Decision | Reject $H_0$ when $p < \alpha$ → evidence for stationarity |
| Reference | Elliott, Rothenberg & Stock (1996), *Econometrica* |

The ERS DF-GLS test has greater power than the standard ADF against local-to-unity
alternatives.  It first removes a GLS-estimated deterministic component before
applying an ADF-type regression with no intercept or trend.

**Implementation** (statsmodels removed `dfgls()` in version 0.14; the test is
therefore implemented manually following ERS Table 1):

1. **GLS quasi-differencing.** Let $T$ be the sample size.  Set
   $\bar{c} = -7$ (constant-only model, ERS Table 1) and
   $\bar{a} = 1 + \bar{c}/T$.  Quasi-difference both the series and the
   intercept regressor:

   $$
   \tilde{x}_t = \begin{cases} x_1 & t = 1 \\ x_t - \bar{a}\,x_{t-1} & t > 1 \end{cases},
   \qquad
   \tilde{z}_t = \begin{cases} 1 & t = 1 \\ 1 - \bar{a} & t > 1 \end{cases}.
   $$

2. **GLS mean estimate.**

   $$
   \hat{\beta}_\text{GLS} = \frac{\tilde{z}^\top \tilde{x}}{\tilde{z}^\top \tilde{z}}.
   $$

3. **Detrended series.**  $x_\text{GLS} = x - \hat{\beta}_\text{GLS}$.

4. **ADF on $x_\text{GLS}$** with `regression='n'` (no intercept — already
   removed) and BIC lag selection.  The upper bound on lags follows Schwert (1989):

   $$
   p_\text{max} = \left\lfloor 12 \left(\frac{T}{100}\right)^{1/4} \right\rfloor.
   $$

   BIC is used (not AIC) because AIC over-selects lags on a no-intercept regression
   and destroys test power.  The $p$-values come from MacKinnon's no-intercept tables,
   which are asymptotically appropriate for the pre-demeaned series.

**Score:** $s_\text{ERS} = 1 - p_\text{ERS} \in [0, 1]$ (same convention as ADF).

### 2.4 Variance Ratio (supplementary)

When `statsmodels.tsa.stattools.variance_ratio` is available (statsmodels ≥ 0.13),
variance-ratio statistics are computed at lags 2, 4, and 8.  The variance ratio
tests the null hypothesis that the series is a random walk (unit root with i.i.d.
increments).  Results are stored in the `'variance_ratio'` key of the result dict but
are **not** included in the consensus score.

---

## 3. Scoring and Consensus

### 3.1 Per-test scores

Each of the three main tests produces a scalar score in $[0, 1]$, where 1 means
strong evidence for stationarity and 0 means strong evidence against it.  The
convention differs by null hypothesis:

| Test | Score formula | Score = 1 means |
|------|---------------|-----------------|
| ADF  | $1 - p$ | Strong rejection of unit-root $H_0$ |
| KPSS | $(p - 0.01)/(0.10 - 0.01)$ | $H_0$ of stationarity strongly supported |
| ERS  | $1 - p$ | Strong rejection of unit-root $H_0$ |

### 3.2 Consensus decision

A series is declared **stationary** by consensus when at least half of the available
tests individually declare it stationary:

$$
\text{consensus} = \mathbf{1}\!\left[\frac{\text{tests\_passed}}{\text{tests\_total}} \geq 0.5\right].
$$

If fewer than the full three tests are available (e.g., statsmodels missing), the
fraction is computed over the available tests.

### 3.3 Overall stationarity score

The scalar stationarity score for a node is the arithmetic mean of the available
per-test scores:

$$
\bar{s} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} s_t,
\qquad \mathcal{T} \subseteq \{\text{ADF, KPSS, ERS}\}.
$$

### 3.4 Confidence

| `confidence` | Condition |
|-------------|-----------|
| `'high'` | All tests agree (all pass or all fail) |
| `'moderate'` | Tests disagree (mixed result) |

---

## 4. Functions

### `run_stationarity_tests`

```python
results = run_stationarity_tests(series, significance_level=0.05, verbose=False)
```

Run ADF, KPSS, and ERS on a single univariate series.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `series` | 1-D array-like | — | Univariate time series (NaNs are dropped) |
| `significance_level` | float | 0.05 | $\alpha$ for all three tests |
| `verbose` | bool | False | Print a formatted result table |

**Returns:** `dict` with keys:

| Key | Description |
|-----|-------------|
| `'n_obs'` | Number of non-NaN observations used |
| `'significance_level'` | $\alpha$ passed in |
| `'adf'` | Dict with `statistic`, `p_value`, `lags_used`, `critical_values`, `stationary`, `score`, `interpretation` |
| `'kpss'` | Same structure as `'adf'` |
| `'ers'` | Same structure as `'adf'` |
| `'variance_ratio'` | Dict with `vr_2`, `vr_2_p`, `vr_4`, `vr_4_p`, `vr_8`, `vr_8_p` (or `error` key if unavailable) |
| `'overall'` | Dict with `tests_passed`, `tests_total`, `consensus_stationary`, `stationarity_score`, `confidence` |

Returns `{'error': 'Insufficient data points'}` if the series has fewer than 20
observations.

### `test_multivariate_stationarity`

```python
all_results = test_multivariate_stationarity(
    data, node_names, significance_level=0.05, verbose=False)
```

Apply `run_stationarity_tests` to every column of a `(T, N)` array.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | (T, N) ndarray | — | Multivariate time series |
| `node_names` | list of str | — | Name for each column |
| `significance_level` | float | 0.05 | Forwarded to `run_stationarity_tests` |
| `verbose` | bool | False | Print per-node results |

**Returns:** `dict` mapping each node name to its `run_stationarity_tests` result dict.

### `create_stationarity_summary_table`

```python
df = create_stationarity_summary_table(all_results, window_name="")
```

Convert the result dict from `test_multivariate_stationarity` into a flat
`pandas.DataFrame` (one row per node).

**Columns produced:**

`Region`, `Window`, `N`,
`adf_stat`, `adf_p`, `adf_score`, `adf_stationary`,
`kpss_stat`, `kpss_p`, `kpss_score`, `kpss_stationary`,
`ers_stat`, `ers_p`, `ers_score`, `ers_stationary`,
`tests_passed`, `tests_total`, `stationarity_score`, `consensus_stationary`,
`confidence`

### `plot_stationarity_summary`

```python
plot_stationarity_summary(
    stationarity_per_window, node_names, window_labels,
    title="", save_path=None)
```

Produce a 4-panel colour-coded heatmap: one panel each for ADF, KPSS, ERS, and
the consensus score.  Rows are nodes, columns are analysis windows.  Cells are
coloured on a red-yellow-green scale from 0 (non-stationary) to 1 (stationary);
missing data appears in light gray.  Numeric scores are annotated in each cell.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `stationarity_per_window` | dict `{window_label: all_results}` | Results from `test_multivariate_stationarity`, keyed by window label |
| `node_names` | list of str | Row labels |
| `window_labels` | list of str | Column labels (must match keys in `stationarity_per_window`) |
| `title` | str | Figure super-title |
| `save_path` | str or None | If given, save the figure to this path at 200 dpi |

### `save_stationarity_csv`

```python
save_stationarity_csv(stationarity_per_window, window_labels, save_path)
```

Concatenate summary tables across all windows and write a single CSV file.

---

## 5. Interpretation Guide

| ADF | KPSS | ERS | Interpretation |
|-----|------|-----|----------------|
| Reject (stat.) | Fail-to-reject (stat.) | Reject (stat.) | Strong evidence for stationarity |
| Reject (stat.) | Fail-to-reject (stat.) | Fail-to-reject (non-stat.) | Probably stationary; lag structure borderline |
| Reject (stat.) | Reject (non-stat.) | Reject (stat.) | Conflicting; possible structural break or heteroskedasticity |
| Fail-to-reject (non-stat.) | Reject (non-stat.) | Fail-to-reject (non-stat.) | Strong evidence for unit root; consider differencing |
| Fail-to-reject (non-stat.) | Fail-to-reject (stat.) | Fail-to-reject (non-stat.) | Long memory or near-unit-root; low-frequency variance dominant |

When ADF and KPSS disagree, the ERS test is the tiebreaker.  Its higher power
against local alternatives makes it more reliable in short windows
($T \lesssim 300$).

---

## 6. Dependencies

| Package | Required | Purpose |
|---------|----------|---------|
| `statsmodels` | Strongly recommended | `adfuller`, `kpss`; `variance_ratio` (≥ 0.13) |
| `numpy` | Yes | Numerical operations |
| `pandas` | Yes | Summary table |
| `matplotlib` | Yes | Heatmap visualisation |

If `statsmodels` is not installed, all three tests return `{'error': 'statsmodels not
available'}` and the consensus defaults to `None`.  Install with:

```
pip install statsmodels
```
