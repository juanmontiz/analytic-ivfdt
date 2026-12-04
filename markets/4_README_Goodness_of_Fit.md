# Goodness-of-Fit Diagnostics for the Multivariate OU Model

This document describes the goodness-of-fit machinery used in this project:
the auxiliary residual diagnostics implemented in `4_fitting_diagnostics.py`,
and the **primary** structural GoF metrics implemented in
`4a_gof_primary_tier1.py`. It covers what each test checks, how it is computed,
and how its outcome should be interpreted.

The overarching goal is to verify that the estimated parameters $(\Gamma, Q, V_\infty, \Phi)$
are a credible representation of the data before using them to compute IV-FDT.
If the model is misspecified, the IV-FDT matrix $I_\infty = V_\infty - \frac{1}{2}\Gamma^{-1}Q$
inherits the misspecification and any conclusions drawn from it become unreliable.

---

## Notation

| Symbol | Meaning |
|--------|---------|
| $T$ | Number of time steps |
| $d$ | State dimension (number of tickers/nodes) |
| $\mathbf{x}_t$ | De-meaned observation at time $t$ |
| $\hat{\boldsymbol{\varepsilon}}_t = \mathbf{x}_{t+1} - \Phi\mathbf{x}_t$ | One-step prediction residual |
| $\hat{C}_0^{\text{emp}} = \frac{1}{T}\sum_t \mathbf{x}_t \mathbf{x}_t^\top$ | Empirical zero-lag covariance |
| $\hat{\Sigma}_\varepsilon^{\text{emp}} = \frac{1}{T-1}\sum_t \hat{\boldsymbol{\varepsilon}}_t \hat{\boldsymbol{\varepsilon}}_t^\top$ | Empirical innovation covariance |
| $\hat{\Sigma}_\varepsilon^{\text{model}} = V_\infty - \Phi V_\infty \Phi^\top$ | Model-implied innovation covariance |
| $\text{FC}^{\text{emp}} = \text{corr}(\hat{C}_0^{\text{emp}})$ | Empirical zero-lag correlation (functional connectivity) |
| $\text{FC}^{\text{model}} = \text{corr}(V_\infty)$ | Model-implied zero-lag correlation |
| $C_\tau^{\text{emp}} = \frac{1}{T-\tau}\sum_{t=\tau}^{T-1} \mathbf{x}_t\mathbf{x}_{t-\tau}^\top$ | Empirical lag-$\tau$ covariance |
| $C_\tau^{\text{model}} = e^{-\Gamma \tau \Delta t} V_\infty$ | Model-implied lag-$\tau$ covariance |

---

## 1. Residuals

All tests operate on the **one-step prediction residuals**

$$
\hat{\boldsymbol{\varepsilon}}_t = \mathbf{x}_{t+1} - \Phi\,\mathbf{x}_t, \qquad t = 0, 1, \ldots, T-2.
$$

Under a correctly specified OU model these residuals should be:

1. **Uncorrelated** across time (white noise),
2. **Uncorrelated across nodes** at every lag,
3. **Gaussian** with covariance $\Sigma_\varepsilon$.

Tests 2–5 below check each of these properties.

### Fit-suitability summary for this project

For the **daily log-return sliding windows** used in the notebooks, the diagnostics
split into two groups:

- **Primary structural GoF (Section 13):** full off-diagonal Pearson-r pattern
  match ($r_{\text{FC}}$, $r_{\text{COV}\tau}$ at $\tau=1,2,3$) and amplitude match
  ($1-\text{NRMSE}_{\text{FC}}$, $1-\text{NRMSE}_{\text{COV}\tau}$) between the
  fitted OU model and the data, with an explicit fit-lag vs. independent-lag
  distinction. This is the GoF evidence used in the manuscript, computed by
  `4a_gof_primary_tier1.py`.
- **Auxiliary residual diagnostics:** Ljung-Box, Hosking, Jarque-Bera, and ADF
  are useful diagnostics of residual structure, but in these long,
  higher-frequency financial return series they are overly sensitive and tend
  to reject for tiny deviations — they are not part of the scored GoF.
- **Not GoF tests at all:** Lyapunov residual, Q/V relative errors, SE($\Phi$),
  and $T_{\text{eff}}$ quantify numerical consistency or parameter reliability.
  They are important to report, but they do **not** directly measure
  goodness-of-fit. The out-of-sample check in `4e_window_validation.py` (chronological
  train/test forecast validation) is complementary to all of the above: it scores
  predictive skill on held-out data rather than in-sample structural match.

---

## 2. Coefficient of Determination (R²)

### What it tests
How well does $\Phi\mathbf{x}_t$ predict $\mathbf{x}_{t+1}$?  A high $R^2$ means most
of the next-step variance is explained by the linear OU drift.

### Formula
For each node $i$:

$$
R^2_i = 1 - \frac{\text{Var}(\hat{\varepsilon}_{t,i})}{\text{Var}(x_{t+1,i})}
$$

### Interpretation

| Value           | Meaning |
|-----------------|---------|
| $R^2 \geq 0.5$  | Acceptable one-step predictability |
| $R^2 < 0.5$ | Poor fit; check stationarity and whether a VAR(1) is appropriate |
| $R^2 < 0$ | Model is **worse** than a constant (zero-mean) predictor — serious misspecification |

**Caveat:** For slow-moving or strongly autocorrelated series (e.g., low-beta
defensive stocks, momentum-driven sectors), the persistence model
$\hat{\mathbf{x}}_{t+1} = \mathbf{x}_t$ can already achieve a fairly high $R^2$
on log-returns. A high $R^2$ therefore does **not** by itself imply the OU
structure is correct — it only confirms that the process is predictable at
lag 1. Always pair $R^2$ with the residual structure tests (Ljung-Box,
Hosking) and, more importantly, with the primary GoF metrics (Section 13).

---

## 3. Ljung-Box Test (Univariate Residual Autocorrelation)

### What it tests
Whether the residuals of **each individual node** are autocorrelated.  Detects
cases where the fitted $\Phi$ has not captured all the linear memory in a single time series.

### Formula
For node $i$, compute the sample autocorrelation at lag $k$:

$$
\hat{\rho}_{i,k} = \frac{\sum_{t=k}^{T-2} \hat{\varepsilon}_{t,i}\,\hat{\varepsilon}_{t-k,i}}{(T-1)\,\widehat{\text{Var}}(\hat{\varepsilon}_{\cdot,i})}
$$

The Ljung-Box statistic for $m$ lags is:

$$
Q_{\text{LB},i}(m) = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_{i,k}^2}{T - k}
$$

Under the null hypothesis that $\hat{\varepsilon}_{\cdot,i}$ is white noise,
$Q_{\text{LB},i}(m) \sim \chi^2(m)$ asymptotically.

### Interpretation

| p-value         | Meaning |
|-----------------|---------|
| $p~>~0.05$      | Residuals of node $i$ are consistent with white noise ✓ |
| $p \leq 0.05$   | Significant residual autocorrelation in node $i$ — the OU model misses some dynamics |

**Limitation:** The Ljung-Box test is applied marginally to each node and ignores
cross-correlations between different nodes.  A multivariate model can produce white
noise in every marginal series but still have non-trivial cross-correlations in the
residuals.  The Hosking test (Section 4) addresses this.

**Degrees of freedom note:** When applied to residuals from a fitted VAR(1) model,
the correct df is approximately $m - d^2 / d = m - d$, not $m$.  For typical
financial return datasets ($T \gg d$) the difference is negligible, and the
conservative value $m$ is used.

---

## 4. Hosking Multivariate Portmanteau Test

### What it tests
Whether the **full residual vector** $\hat{\boldsymbol{\varepsilon}}_t \in \mathbb{R}^d$ is
jointly white noise — i.e., whether all cross-covariance matrices
$\mathbb{E}[\hat{\boldsymbol{\varepsilon}}_{t}\hat{\boldsymbol{\varepsilon}}_{t-k}^\top] = 0$ for $k \geq 1$.

This is the correct multivariate generalisation of the Ljung-Box test and is the
primary residual-whiteness check for a multivariate OU fit.  It detects
cross-correlations between different nodes that the univariate Ljung-Box misses entirely.

### Formula
Define the sample cross-covariance matrix at lag $k$:

$$
\hat{C}_k = \frac{1}{T} \sum_{t=k}^{T-2} \hat{\boldsymbol{\varepsilon}}_{t}\,\hat{\boldsymbol{\varepsilon}}_{t-k}^\top
$$

and the contemporaneous covariance $\hat{C}_0$.  The Hosking (1980) statistic is:

$$
Q_H(m) = T^2 \sum_{k=1}^{m} \frac{1}{T-k}
\operatorname{tr}\!\Bigl[\hat{C}_k^\top\,\hat{C}_0^{-1}\,\hat{C}_k\,\hat{C}_0^{-1}\Bigr]
$$

Under the null hypothesis that the residuals are i.i.d.,
$Q_H(m) \sim \chi^2(m\,d^2)$ asymptotically.

### Degrees-of-freedom correction
Because $\Phi$ was estimated from the same data (consuming $d^2$ parameters), the
effective degrees of freedom are reduced.  A conservative correction uses
$df_{\text{corr}} = (m-1)d^2$.  Both p-values are reported.

### Interpretation

| p-value | Meaning |
|---------|---------|
| $p > 0.05$ (uncorrected) | No evidence of residual cross-correlation ✓ |
| $p > 0.05$ (corrected) | Stronger evidence; recommended threshold for publication |
| $p \leq 0.05$ | Significant cross-correlation remains in the residuals — the OU model has not captured all pairwise dynamics |

**Note on the corrected vs uncorrected p-value:** The corrected p-value is more
conservative (harder to pass) and accounts for the fact that $\Phi$ was fitted from
the data.  Use the corrected value when asserting that the model is adequate.

---

## 5. Jarque-Bera Normality Test

### What it tests
Whether the residuals of each node are **Gaussian**.  The OU model assumes
$\hat{\boldsymbol{\varepsilon}}_t \sim \mathcal{N}(\mathbf{0}, \Sigma_\varepsilon)$;
non-Gaussian innovations invalidate the MLE interpretation of $\Phi$ and make
$Q$ and IV-FDT less reliable.

### Formula
For node $i$:

$$
\text{JB}_i = \frac{T}{6}\left[S_i^2 + \frac{(K_i - 3)^2}{4}\right]
$$

where $S_i$ is the sample skewness and $K_i$ is the sample excess kurtosis of
$\hat{\varepsilon}_{\cdot,i}$.  Under normality, $\text{JB}_i \sim \chi^2(2)$.

### Interpretation

| p-value | Meaning |
|---------|---------|
| $p > 0.05$ | Residuals consistent with Gaussian ✓ |
| $p \leq 0.05$ | Significant non-normality (heavy tails or skewness) — consider robust estimation |

**Financial-markets context:** Daily log-returns routinely exhibit non-Gaussian
tails driven by volatility clustering, earnings surprises, and crash days (e.g.
2008, March 2020). When the Jarque-Bera test rejects Gaussianity, the `robust`
estimator is preferred over `mle`, and IV-FDT results should be treated with
additional caution.

**Caveat for small samples:** The $\chi^2(2)$ approximation requires $T \gtrsim 30$.
For short windows ($T \sim 120$, $d \sim 8$), the asymptotic p-value is approximate.

---

## 6. Augmented Dickey-Fuller Test on Residuals

### What it tests
Whether the model **residuals themselves** contain a unit root, i.e., are
non-stationary.  Under a correctly fitted OU model the residuals should be
stationary (strongly so, since they approximate white noise).  Residual
non-stationarity indicates a structural misspecification, such as a non-stationary
trend in the data that $\Phi$ has not removed.

### Formula
The ADF test fits the auxiliary regression

$$
\Delta\hat{\varepsilon}_{t,i} = \alpha_i\,\hat{\varepsilon}_{t-1,i}
+ \sum_{j=1}^{p} \beta_{ij}\,\Delta\hat{\varepsilon}_{t-j,i} + u_t
$$

and tests $H_0\colon \alpha_i = 0$ (unit root) against $H_1\colon \alpha_i < 0$
(stationary).  The lag order $p$ is selected by AIC.

### Interpretation

| p-value    | Meaning |
|------------|---------|
| $p~<~0.05$ | Residuals are stationary ✓ (unit root rejected) |
| $p \geq 0.05$ | Residuals may contain a unit root — raw data trend has not been removed by the OU fit |

**Requires `statsmodels`.**  If not installed, NaN is reported.

**Implementation note:** ADF is run on the **residuals**, not on the raw data
(which is already checked for stationarity independently in module 2), so
that it verifies the OU fit has absorbed any persistent dynamics.

---

## 7. Innovation Covariance Error (Q\_rel\_error)

### What it tests
How closely the **model-implied innovation covariance** matches the **empirical
innovation covariance** estimated from the residuals.

### Formula
The model-implied innovation covariance is derived from the discrete Lyapunov equation:

$$
\hat{\Sigma}_\varepsilon^{\text{model}} = V_\infty - \Phi\,V_\infty\,\Phi^\top
$$

The empirical estimate from residuals is:

$$
\hat{\Sigma}_\varepsilon^{\text{emp}} = \frac{1}{T-1}\sum_{t=0}^{T-2}
\hat{\boldsymbol{\varepsilon}}_t\,\hat{\boldsymbol{\varepsilon}}_t^\top
$$

The relative error is:

$$
\text{Q\_rel\_error} =
\frac{\|\hat{\Sigma}_\varepsilon^{\text{emp}} - \hat{\Sigma}_\varepsilon^{\text{model}}\|_F}
      {\|\hat{\Sigma}_\varepsilon^{\text{model}}\|_F}
$$

### Interpretation

| Value | Meaning |
|-------|---------|
| $< 0.05$ | Innovation covariance is self-consistent ✓ |
| $0.05$–$0.20$ | Moderate discrepancy; accept with caution |
| $> 0.20$ | Large discrepancy; model assumptions may be violated |

**Method-dependence:**

- **Yule-Walker**: $V_\infty \equiv \hat{C}_0$ by construction; Q\_rel\_error is the primary
  consistency check and can be non-zero.
- **MLE / EM / Robust**: $\hat{\Sigma}_\varepsilon^{\text{model}} \approx \hat{\Sigma}_\varepsilon^{\text{emp}}$
  by construction (same residual denominator $T-1$), so Q\_rel\_error $\approx 0$ and is
  uninformative.  Use V\_rel\_error (Section 8) instead.
- **LSE**: The LSE uses denominator $T-1-d$ for $\hat{\Sigma}_\varepsilon^{\text{LSE}}$,
  while the diagnostics estimate $\hat{\Sigma}_\varepsilon^{\text{emp}}$ with denominator
  $T_{\text{res}}$ (the number of residuals).  This produces a fixed offset
  $$\text{Q\_rel\_error} = \frac{d}{T-1}$$
  identically for every window — a mathematical artifact of the DOF correction, **not** a
  sign of model misspecification.  Example: a 24-month sliding window with $d=11$ tickers
  and $T\approx 504$ trading days gives Q\_rel\_error $= 11/503 \approx 0.022$.  Use
  V\_rel\_error to assess LSE fit quality.
- **VAR($p$)**: When using `estimate_var_parameters`, pass its `'Sigma_eps'` output via the
  `sigma_eps_ref` keyword of `compute_model_diagnostics` so that model-implied and empirical
  innovation covariances share the same denominator convention.

---

## 8. Stationary Covariance Error (V\_rel\_error)

### What it tests
How closely the **model-implied stationary covariance** $V_\infty$ matches the
**empirical zero-lag covariance** $\hat{C}_0^{\text{emp}}$.  For an ergodic OU
process the two should converge as $T \to \infty$.

### Formula

$$
\text{V\_rel\_error} =
\frac{\|V_\infty - \hat{C}_0^{\text{emp}}\|_F}{\|\hat{C}_0^{\text{emp}}\|_F}
$$

### Interpretation

| Value       | Meaning |
|-------------|---------|
| $< 0.05$    | Model stationary covariance is consistent with data ✓ |
| $0.05~–~0.20$ | Moderate discrepancy; check window length and stationarity |
| $> 0.20$ | Large discrepancy; the model may systematically over- or under-estimate variability |

**Method-dependence:** Complementary to Q\_rel\_error.
For **Yule-Walker**, $V_\infty \equiv \hat{C}_0^{\text{emp}}$ by construction, so
V\_rel\_error = 0 always — uninformative.
For **MLE, LSE, EM, Robust**, $V_\infty$ is obtained by solving the discrete Lyapunov
equation, so V\_rel\_error > 0 is a genuine test of whether the moment-matching and
Lyapunov-based estimates of the stationary covariance are consistent.
A large V\_rel\_error with these methods signals that the data is near the boundary
of stationarity or that the window is too short.

---

## 9. Lyapunov Residual

### What it tests
**Internal self-consistency** of the returned parameter set $(\Gamma, Q, V_\infty)$.
The continuous Lyapunov equation $\Gamma V_\infty + V_\infty \Gamma^\top = Q$ must
hold by construction; any deviation is purely numerical.

### Formula

$$
\text{Lyap\_res} =
\frac{\|\Gamma\,V_\infty + V_\infty\,\Gamma^\top - Q\|_F}{\|Q\|_F}
$$

### Interpretation

| Value | Meaning |
|-------|---------|
| $< 10^{-8}$ | Numerically exact ✓ |
| $10^{-8}$–$10^{-4}$ | Acceptable floating-point error |
| $> 10^{-4}$ | Numerical issue — check for ill-conditioned $\Phi$ or failed matrix logarithm |

This is a **code sanity check**, not a test of model quality.  It should always
pass unless there is a numerical problem (e.g., near-singular $\Phi$).

---

## 10. Lag-Covariance Errors ($\delta_k$) — Deprecated

> **Status: dropped from the pipeline.** This section is kept for historical
> reference only; the metric below is no longer computed or plotted anywhere
> in the notebook.

### What it tested
Whether the model's **autocorrelation structure** was correct at multiple lags,
via the Frobenius-norm ratio

$$
\delta_k =
\frac{\|\hat{C}_k^{\text{emp}} - \Phi^k V_\infty\|_F}{\|\hat{C}_k^{\text{emp}}\|_F},
\qquad
\hat{C}_k^{\text{emp}} = \frac{1}{T-k}\sum_{t=k}^{T-1} \mathbf{x}_t\,\mathbf{x}_{t-k}^\top
$$

### Why it was removed
The denominator $\|\hat{C}_k^{\text{emp}}\|_F \to 0$ as $k$ grows, regardless of
fit quality, because the true process decorrelates at long lags. The ratio
therefore blows up even for a well-fitted model — a mathematical artifact of
the metric, not evidence of model failure. It has been superseded by the
harmonized Tier-1 pattern/amplitude match of Section 13, whose normalisation
(division by the empirical variance, not by the empirical lag-$\tau$
covariance itself) stays well-behaved at every lag tested.

---

## 11. Asymptotic Standard Errors for Φ

### What it tests
Whether each element $\Phi_{ij}$ is **statistically distinguishable from zero**,
i.e., whether the coupling between nodes $j \to i$ is significant in the data.

### Formula
From multivariate OLS theory, the asymptotic variance of $\hat{\Phi}_{ij}$ is:

$$
\text{Var}(\hat{\Phi}_{ij}) =
\frac{[\hat{\Sigma}_\varepsilon]_{ii}\cdot[\hat{C}_0^{-1}]_{jj}}{T - 1}
$$

The standard error and t-statistic are:

$$
\text{SE}(\hat{\Phi}_{ij}) = \sqrt{\text{Var}(\hat{\Phi}_{ij})},
\qquad
t_{ij} = \frac{|\hat{\Phi}_{ij}|}{\text{SE}(\hat{\Phi}_{ij})}
$$

### Interpretation

| $t_{ij}$ | Meaning |
|----------|---------|
| $\geq~2$ | $\Phi_{ij}$ is significant at $\approx 95\%$ level |
| $<~2$ | Coupling is indistinguishable from zero; the corresponding $\Gamma_{ij}$ and $I_{\infty,ij}$ are unreliable |

**Propagation to IV-FDT:** Because $\Gamma = -\log(\Phi)/\Delta t$, the off-diagonal
elements of $\Gamma$ and consequently the off-diagonal structure of
$I_\infty = V_\infty - \frac{1}{2}\Gamma^{-1}Q$ are only interpretable where the
underlying $\Phi_{ij}$ entries are statistically significant. `compute_phi_standard_errors()`
and `plot_phi_significance()` in `4_fitting_diagnostics.py` compute and plot this
mask; they are available as an optional diagnostic but are not wired into the
main sliding-window notebook by default.

---

## 12. Effective Sample Size (T\_eff)

### What it tests
The actual **statistical information content** of the series, corrected for
autocorrelation.  A series with long memory contains far fewer independent
observations than its nominal length $T$ suggests.

### Formula
The integrated autocorrelation time for node $i$:

$$
\hat{\tau}_{\text{int},i} = \frac{1}{2} + \sum_{k=1}^{K} \hat{\rho}_i(k)
$$

where the ACF sum is truncated at the first lag $K$ where
$|\hat{\rho}_i(K)| < 2/\sqrt{T}$ (standard noise floor).  The effective sample
size is:

$$
T_{\text{eff},i} = \frac{T}{2\,\hat{\tau}_{\text{int},i}}
$$

### Interpretation

| $T / T_{\text{eff}}$ | Meaning |
|----------------------|---------|
| $\approx 1$ | Short memory; nominal $T$ is a good measure of information |
| $5$–$10$ | Moderate memory; coupling estimates have wider confidence intervals than $T$ suggests |
| $> 10$ | Long memory (e.g., realized-volatility persistence, slow-moving valuation factors); SE($\Phi$) computed with nominal $T$ is over-optimistic by a factor of $\sqrt{T/T_{\text{eff}}}$ |

$T_{\text{eff}}$ feeds directly into the reliability of SE($\Phi$) above.  When
$T_{\text{eff}} \ll T$, the computed t-statistics overstate significance.

---

## 13. Primary GoF — Harmonized Tier-1: FC & COVτ Pattern/Amplitude Match

### Motivation

The composite, weighted GOF score used earlier in this project (a single
0–1 number built from clipped, weighted sub-scores) has been **removed**.
It has been replaced by two companion evolution figures — Pearson-r pattern
match and $1-\text{NRMSE}$ amplitude match — computed per sliding window and
plotted against time, for the equal-time covariance (FC) and for lagged
covariance (COVτ) at several lags. This is the primary GoF evidence used in
the manuscript, and it is deliberately **not** collapsed into a single score:
seeing pattern match and amplitude match evolve separately, and seeing which
lags were actually optimisation targets, is more informative than one number.

This methodology is shared with the neuro application's
`GoF_HCP_LinHopf_fixed_lag2` / `GoF_HCP_LinHopf_independent_lag_test` folders,
and is cross-checked in this project by a harmonized, independent, read-only
audit in `4c_gof_tier1_markets.py` (using the same mask/metric helpers
in `4b_gof_metrics.py`). Neither audit script refits anything — both
score the already-fitted $(\Gamma, Q)$ pairs produced by the sliding-window
loop.

### Fit-lag vs. independent-lag distinction

A lag only counts as genuine evidence of GoF if the fit never targeted it:

- **GD-refined windows** (`GRADIENT_DESCENT_WINDOWS=True`): the gradient
  descent jointly targets lags $\tau=1,2$ during fitting, so $\tau=3$ is the
  independent, out-of-target lag.
- **MLE-only windows** (no GD refinement): only $\tau=1$ is targeted (via the
  Yule-Walker/MLE normal equations), so $\tau=2$ is the independent lag.

### Formula

For a window with de-meaned data $\mathbf{x}_t\in\mathbb{R}^d$, $t=0,\dots,T-1$:

$$
\hat{C}_0^{\text{emp}} = \frac{1}{T}\sum_t \mathbf{x}_t\mathbf{x}_t^\top,
\qquad
\sigma_i = \sqrt{[\hat{C}_0^{\text{emp}}]_{ii}},
\qquad
S = \sigma\sigma^\top
$$

Both the empirical and model-implied matrices are normalised by the **same**
empirical-variance reference $S$ (not by their own diagonal), so FC and every
COVτ share one normalisation:

$$
\text{FC}^{\text{emp}} = \hat{C}_0^{\text{emp}} / S,
\qquad
\text{FC}^{\text{model}} = V_\infty / S,
\qquad
\text{COV}\tau^{\text{emp}} = \hat{C}_\tau^{\text{emp}} / S,
\qquad
\text{COV}\tau^{\text{model}} = e^{-\Gamma\tau\Delta t}V_\infty / S
$$

Let $\mathcal{M} = \{(i,j): i\neq j\}$ be the **full off-diagonal** mask (all
$d(d-1)$ entries, not just the upper triangle — this project scores the
directed, asymmetric structure explicitly). Then, for each matrix pair:

$$
r = \operatorname{corr}\bigl(\{A_{ij}\}_{(i,j)\in\mathcal M},\{B_{ij}\}_{(i,j)\in\mathcal M}\bigr),
\qquad
\text{NRMSE} = \sqrt{\frac{\sum_{\mathcal M}(A_{ij}-B_{ij})^2}{\sum_{\mathcal M}A_{ij}^2}}
$$

giving $r_{\text{FC}}$, $r_{\text{COV}\tau}$ (one per $\tau$), and their
amplitude counterparts $\text{NRMSE}_{\text{FC}}$, $\text{NRMSE}_{\text{COV}\tau}$.
Implemented by `gof_metrics.full_offdiag_mask`, `pearson_r_masked`, and
`nrmse_masked` in `4b_gof_metrics.py`, called from
`gof_primary_tier1.compute_gof_window()`.

### Interpretation

| $r_{\text{FC}}$ / $r_{\text{COV}\tau}$ | Meaning |
|-----------------------------------------|---------|
| $\geq 0.95$ | Excellent pattern match ✓ |
| $0.85$–$0.95$ | Good; the model captures the directed dependency structure |
| $0.70$–$0.85$ | Acceptable; broad structure is correct |
| $< 0.70$ | Poor; the model's dependency topology is wrong |

| $1-\text{NRMSE}$ | Meaning |
|------------------|---------|
| $\geq 0.95$ | Excellent amplitude match ✓ |
| $0.85$–$0.95$ | Good; small amplitude errors |
| $0.70$–$0.85$ | Moderate; systematic amplitude bias |
| $< 0.70$ | Large amplitude mismatch |

**Complementarity:** $r$ is insensitive to systematic amplitude bias, and
$1-\text{NRMSE}$ is insensitive to sign/pattern errors that scale proportionally.
The two companion figures (`plot_gof_evolution`, `plot_gof_amplitude_evolution`)
must be read together.

**Reading the fit-lag/independent-lag split:** a fit-target lag scoring well is
expected (it was optimised for); an independent lag scoring well is the
genuine, non-trivial evidence of GoF. When only one lag is available per
fitting mode (Section 3, method-dependence notes throughout this document),
this is the metric that carries that role.

### Implementation

- `gof_primary_tier1.compute_gof_window(X_window, Gamma, Q, dt, tau_lags)` —
  metrics for one already-fitted window.
- `gof_primary_tier1.compute_gof_evolution(X_windows, Gamma_arr, Q_cov_arr, window_ends, dt, fit_lags, independent_lags)` —
  loops over all sliding windows.
- `gof_primary_tier1.plot_gof_evolution()` / `plot_gof_amplitude_evolution()` —
  the two companion time-evolution figures for the **primary** GoF, built in
  notebook section 4.3.
- `4d_plot_gof_tier1_markets_evolution.py`'s `make_figure()` — a separate,
  standalone evolution plot (`r_FC` and `r_COVτ` per lag vs. window end-date)
  for the **`4c` audit** specifically, reading only `reports/gof_tier1_markets.npz`
  (`4c`'s own saved output) and writing `reports/gof_tier1_markets_evolution.png`.
  Internal cross-check plot, not used by the notebook or the manuscript
  figures — run standalone (`python 4d_plot_gof_tier1_markets_evolution.py`)
  after `4c` to visually confirm the audit matches the primary figures.

---

## Practical checklist

| Diagnostic | Role in pipeline |
|------------|------------------|
| $r_{\text{FC}}$, $r_{\text{COV}\tau}$ ($\tau=1,2,3$) | Primary scored GoF — pattern match |
| $1-\text{NRMSE}_{\text{FC}}$, $1-\text{NRMSE}_{\text{COV}\tau}$ | Primary scored GoF — amplitude match |
| mean $R^2$ | Secondary predictive-adequacy diagnostic |
| Hosking / Ljung-Box / Jarque-Bera / ADF | Auxiliary residual diagnostics only |
| Q\_rel\_error / V\_rel\_error / Lyapunov residual | Auxiliary consistency diagnostics only |
| SE($\Phi$), $T_{\text{eff}}$ | Auxiliary reliability diagnostics only |
| Lag-covariance $\delta_k$ (Section 10) | Deprecated — removed, artifact-prone |
| `4e_window_validation.py`'s `validate_ou_window()` | Out-of-sample complement — chronological train/test forecast skill, not in-sample structural GoF. Computed per window by the main notebook, aggregated (`app_holdout_validation_appendix.py`) and plotted (`app_plot_holdout_validation_evolution.py`) in the standalone appendix notebook `IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Holdout_Validation.ipynb`. Reported as secondary GoF; see `App_README_Appendix_Holdout_Validation.md`. |
