# Stationarity Checks

This document describes the stationarity tests and diagnostics implemented in
`stationarity_checks.py`, Tier 0 (model validity) of the narrative pipeline.  The tests are run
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

Four complementary tests are applied to each series.  ADF, ERS, and PP test for
a unit root (non-stationarity) while KPSS tests for stationarity.  ADF and ERS
use parametric lag augmentation; PP uses a non-parametric kernel correction.
Agreement between tests provides high confidence; disagreement (typical in
practice) calls for a moderately cautious conclusion.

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

> **⚠️ Limitation for fMRI data — KPSS excluded from consensus.**
> The KPSS test assumes weakly autocorrelated innovations under $H_0$.  fMRI
> BOLD signals plausibly violate this assumption: they exhibit strong
> low-frequency autocorrelation (hemodynamic response, 1/f spectral structure)
> that can inflate the KPSS statistic independently of genuine
> non-stationarity.  ADF and ERS handle autocorrelation explicitly through
> augmented-lag regression and are therefore preferred for fMRI.
>
> How large this effect is on the Wake/Sleep data is in the generated report
> (`Results_Stationarity/01_stationarity_checks_report.md`, KPSS column, per
> condition), not in this file.
>
> **KPSS results are stored in the output for reference but are excluded from
> the consensus score and the overall stationarity score.**  For non-fMRI data
> with weak autocorrelation (climate indices, financial returns), KPSS can be
> re-included by adding `'kpss'` back to `test_keys` in `run_stationarity_tests`
> — though that "weak autocorrelation" premise should itself be checked
> empirically for climate before relying on it, rather than assumed.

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

### 2.4 Phillips-Perron (PP)

| Property | Value |
|----------|-------|
| $H_0$ | Unit root (non-stationary) |
| $H_1$ | Stationary |
| Decision | Reject $H_0$ when $p < \alpha$ → evidence for stationarity |
| Reference | Phillips & Perron (1988), *Biometrika* 75, 335-346 |

The PP test is similar to ADF in spirit but uses a **non-parametric** correction
for autocorrelation: instead of adding lagged difference terms (ADF's augmentation),
it adjusts the OLS $t$-statistic using a Newey-West estimate of the long-run
variance.  This makes PP genuinely independent from ADF/ERS in how it handles
autocorrelation structure.

**Implementation** (since statsmodels does not expose a standalone PP, implemented
manually following Phillips & Perron 1988):

1. **OLS regression.**  Estimate $\Delta y_t = \mu + \rho y_{t-1} + \varepsilon_t$
   (0 augmentation lags).  Let $t_0$ be the OLS $t$-statistic for $\rho=0$ and
   $\sigma^2$ the biased OLS error variance.

2. **Long-run variance.**  Compute the Newey-West estimator with Bartlett kernel
   and bandwidth $b = \lfloor 4 (n/100)^{1/4} \rfloor$:

   $$
   \lambda^2 = \gamma_0 + 2 \sum_{j=1}^{b} \left(1 - \frac{j}{b+1}\right) \gamma_j,
   \qquad \gamma_j = \frac{1}{n}\sum_{t=j+1}^{n} \varepsilon_t \varepsilon_{t-j}.
   $$

3. **Corrected statistic.**  The Phillips $Z_t$ statistic follows the same
   asymptotic distribution as the ADF $t$-statistic (MacKinnon 1994):

   $$
   Z_t = \frac{\sigma}{\lambda} t_0
         - \frac{\lambda^2 - \sigma^2}{2 \lambda \sigma}
           \frac{n}{\sqrt{\sum (y_{t-1} - \bar{y})^2}}.
   $$

   When there is no autocorrelation ($\lambda = \sigma$), $Z_t$ reduces to $t_0$.

4. **$p$-value.**  Obtained from MacKinnon's (1994) response-surface critical
   values for the constant-only model (`regression='c'`).

**Score:** $s_\text{PP} = 1 - p_\text{PP} \in [0, 1]$ (same convention as ADF
and ERS).  A score near 1 means strong evidence for stationarity.

### 2.5 Variance Ratio (supplementary)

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
| PP   | $1 - p$ | Strong rejection of unit-root $H_0$ |

### 3.2 Consensus decision

A series is declared **stationary** by consensus when at least half of the
contributing tests individually declare it stationary.  For fMRI data the
contributing set is $\mathcal{T} = \{\text{ADF, ERS, PP}\}$ (KPSS excluded; see §2.2):

$$
\text{consensus} = \mathbf{1}\!\left[\frac{\text{tests\_passed}}{\text{tests\_total}} \geq 0.5\right].
$$

`tests_total` reflects only the tests in $\mathcal{T}$ that ran without error.

### 3.3 Overall stationarity score

The scalar stationarity score for a node is the arithmetic mean of the
per-test scores over the contributing set:

$$
\bar{s} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} s_t,
\qquad \mathcal{T} = \{\text{ADF, ERS, PP}\}.
$$

KPSS scores are stored in the result dict (`result['kpss']['score']`) but not
included in $\bar{s}$.

### 3.4 Confidence

| `confidence` | Condition |
|-------------|-----------|
| `'high'` | All tests agree (all pass or all fail) |
| `'moderate'` | Tests disagree (mixed result) |

---

## 4. Functions

### `run_stationarity_tests`

```python
results = run_stationarity_tests(series, significance_level=0.05, verbose=False,
                                 include_kpss=False)
```

Run ADF, ERS, PP (and optionally KPSS) on a single univariate series.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `series` | 1-D array-like | — | Univariate time series (NaNs are dropped) |
| `significance_level` | float | 0.05 | $\alpha$ for all tests |
| `verbose` | bool | False | Print a formatted result table |
| `include_kpss` | bool | False | Also run KPSS (excluded by default for fMRI; see §2.2) |

**Returns:** `dict` with keys:

| Key | Description |
|-----|-------------|
| `'n_obs'` | Number of non-NaN observations used |
| `'significance_level'` | $\alpha$ passed in |
| `'adf'` | Dict with `statistic`, `p_value`, `lags_used`, `critical_values`, `stationary`, `score`, `interpretation` |
| `'kpss'` | Same structure as `'adf'` (only if `include_kpss=True`) |
| `'ers'` | Same structure as `'adf'` |
| `'pp'` | Same structure as `'adf'` but with `bandwidth` instead of `lags_used` |
| `'variance_ratio'` | Dict with `vr_2`, `vr_2_p`, `vr_4`, `vr_4_p`, `vr_8`, `vr_8_p` (or `error` key if unavailable) |
| `'overall'` | Dict with `tests_passed`, `tests_total`, `consensus_stationary`, `stationarity_score`, `confidence` |

Returns `{'error': 'Insufficient data points'}` if the series has fewer than 20
observations.

### `test_multivariate_stationarity`

```python
all_results = test_multivariate_stationarity(
    data, node_names, significance_level=0.05, verbose=False,
    include_kpss=False)
```

Apply `run_stationarity_tests` to every column of a `(T, N)` array.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | (T, N) ndarray | — | Multivariate time series |
| `node_names` | list of str | — | Name for each column |
| `significance_level` | float | 0.05 | Forwarded to `run_stationarity_tests` |
| `verbose` | bool | False | Print per-node results |
| `include_kpss` | bool | False | Forwarded to `run_stationarity_tests` |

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
`pp_stat`, `pp_p`, `pp_score`, `pp_stationary`,
`tests_passed`, `tests_total`, `stationarity_score`, `consensus_stationary`,
`confidence`

### `plot_stationarity_summary`

```python
plot_stationarity_summary(
    stationarity_per_window, node_names, window_labels,
    title="", save_path=None, dpi=300, include_kpss=False)
```

Produce a colour-coded heatmap: one panel each for ADF, ERS, PP, and the
consensus score (4 panels), or — with `include_kpss=True`, which is how the
notebook actually calls it (`KPSS_TEST=True`) — one panel each for ADF,
KPSS, PP, ERS, and consensus (5 panels). Every heatmap actually saved under
`Results_Stationarity/` (e.g. `stationarity_heatmap_W.png`,
`stationarity_heatmap_ALL_TASKS.png`) is therefore the 5-panel version, not
the 4-panel one. Rows are nodes, columns are analysis windows. Cells are
coloured on a red-yellow-green scale from 0 (non-stationary) to 1
(stationary); missing data appears in light gray. Numeric scores are
annotated in each cell.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `stationarity_per_window` | dict `{window_label: all_results}` | Results from `test_multivariate_stationarity`, keyed by window label |
| `node_names` | list of str | Row labels |
| `window_labels` | list of str | Column labels (must match keys in `stationarity_per_window`) |
| `title` | str | Figure super-title |
| `save_path` | str or None | If given, save the figure to this path at 300 dpi |
| `include_kpss` | bool | If `True` (the notebook's actual setting), add a KPSS panel — 5 panels total instead of 4 |

### `save_stationarity_csv`

> **Note:** This function is present in `stationarity_checks.py` and is
> imported by the notebook, but is never actually called there — not
> currently wired to any notebook or pipeline. (No `# UNUSED` marker exists
> in the source; this description is inferred from the code, not a comment
> in it.)

```python
save_stationarity_csv(stationarity_per_window, window_labels, save_path)
```

Concatenate summary tables across all windows and write a single CSV file.

---

## 5. Interpretation Guide

Consensus is based on ADF + ERS + PP (see §2.2 and §3.2).  KPSS is shown for
reference.

| ADF | ERS | PP | Consensus | KPSS (ref.) | Interpretation |
|-----|-----|----|-----------|-------------|----------------|
| Reject (stat.) | Reject (stat.) | Reject (stat.) | Stationary (3/3) | — | Strong evidence for stationarity |
| Reject (stat.) | Reject (stat.) | Fail-to-reject | Stationary (2/3) | — | Probably stationary; PP borderline |
| Reject (stat.) | Fail-to-reject | Reject (stat.) | Stationary (2/3) | — | Probably stationary; ERS borderline |
| Fail-to-reject | Reject (stat.) | Reject (stat.) | Stationary (2/3) | — | Probably stationary; ADF borderline |
| Reject (stat.) | Fail-to-reject | Fail-to-reject | Non-stationary (1/3) | — | Mixed; unlikely stationary |
| Fail-to-reject | Reject (stat.) | Fail-to-reject | Non-stationary (1/3) | — | Mixed; unlikely stationary |
| Fail-to-reject | Fail-to-reject | Reject (stat.) | Non-stationary (1/3) | — | Mixed; unlikely stationary |
| Fail-to-reject | Fail-to-reject | Fail-to-reject | Non-stationary (0/3) | — | Strong evidence for unit root |

KPSS is not used in the consensus for fMRI because strong autocorrelation
systematically inflates its test statistic (see §2.2).  If KPSS also fails to
reject stationarity on a series where ADF and ERS both reject the unit root,
this provides additional (though unreliable) confirmation.  If KPSS agrees with a
unit-root conclusion from ADF+ERS, the signal likely has genuine non-stationarity.

---

## 6. Report

The last cell of `Stationarity_Checks.ipynb` writes
`Results_Stationarity/01_stationarity_checks_report.md` (per-task test scores,
consensus fractions, lowest-scoring parcels, figures) from the saved CSVs.
`make_report.py` rebuilds it without re-running the tests. The covariance-stability
checks in `secondary_tests/` have their own report (see its README).

---

## 7. Dependencies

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
