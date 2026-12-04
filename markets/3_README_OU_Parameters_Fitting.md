# OU Parameter Fitting Methods

> **Note:** the OU estimators in this file don't care how `X` was filtered
> upstream — only that it's already available in full when fitting a given
> window. The causal/non-causal distinction lives entirely in
> `1_ts_processing.py` (`preprocess()` vs. `preprocess_causal()`), and it's
> already respected by the window construction used in this project's
> notebook: windows are backward-anchored (`[end - WINDOW_MONTHS, end]`,
> labeled at `end`), so a window's OU fit never looks past its own end date.
> See `1_README_TS_Processing.md` §9 for the full reasoning.

This document describes the five standard estimators and the VAR($p$) moment-matched recovery method
implemented in `3_ou_parameters_fitting.py` to estimate the parameters of a multivariate
Ornstein-Uhlenbeck (OU) process from discrete-time observations.

---

## 1. The Multivariate OU Model

### Continuous-time formulation

The multivariate OU process satisfies the linear stochastic differential equation

$$
\frac{d\mathbf{x}}{dt} = -\Gamma\,\mathbf{x}(t) + \boldsymbol{\eta}(t),
\qquad
\langle \boldsymbol{\eta}(t)\,\boldsymbol{\eta}(s)^\top \rangle = Q\,\delta(t-s),
$$

where

- $\mathbf{x}(t) \in \mathbb{R}^d$ — state vector (e.g., regional temperature anomalies),
- $\Gamma \in \mathbb{R}^{d \times d}$ — drift (damping/coupling) matrix, with $\text{Re}(\lambda_i(\Gamma)) > 0$ for stability,
- $Q \in \mathbb{R}^{d \times d}$ — diffusion (noise covariance) matrix, symmetric positive semi-definite.

The stationary covariance $V_\infty = \langle \mathbf{x}\mathbf{x}^\top \rangle_\text{st}$ satisfies the **continuous Lyapunov equation**

$$
\Gamma V_\infty + V_\infty \Gamma^\top = Q.
$$

### Discrete-time (Euler-Maruyama) discretisation

Observed at regular intervals $\Delta t$ (one month), the exact solution gives the
VAR(1) model

$$
\mathbf{x}_{t+1} = \Phi\,\mathbf{x}_t + \boldsymbol{\varepsilon}_t,
\qquad
\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0},\, \Sigma_\varepsilon),
$$

where the **transition matrix** $\Phi$ and the drift matrix $\Gamma$ are related by

$$
\Phi = e^{-\Gamma\Delta t}
\quad\Longleftrightarrow\quad
\Gamma = -\frac{\log \Phi}{\Delta t}.
$$

The discrete stationary covariance satisfies the **discrete Lyapunov equation**

$$
V_\infty = \Phi\,V_\infty\,\Phi^\top + \Sigma_\varepsilon.
$$

Once $\Phi$ and $\Sigma_\varepsilon$ are estimated, the full parameter set $(\Gamma, Q, V_\infty)$
is recovered as follows:

1. $\Gamma = -\log(\Phi)/\Delta t$ (matrix logarithm),
2. $V_\infty$ from the discrete Lyapunov equation with $\Sigma_\varepsilon$,
3. $Q = \Gamma V_\infty + V_\infty \Gamma^\top$ (continuous Lyapunov, evaluated explicitly).

All five methods below estimate $\Phi$ and differ only in how they estimate
$\Sigma_\varepsilon$ (and therefore $V_\infty$ and $Q$).

---

## 2. Method 1 — Yule-Walker (Method of Moments)

**Key idea:** match the empirical zero-lag and lag-1 covariances to their
theoretical counterparts.

### Estimator

Given the de-meaned observations $\mathbf{x}_0, \mathbf{x}_1, \ldots, \mathbf{x}_{T-1}$, compute

$$
\hat{C}_0 = \frac{1}{T-1}\sum_{t=0}^{T-2} \mathbf{x}_t\,\mathbf{x}_t^\top,
\qquad
\hat{C}_1 = \frac{1}{T-1}\sum_{t=0}^{T-2} \mathbf{x}_{t+1}\,\mathbf{x}_t^\top.
$$

For a stationary VAR(1) process, $\mathbb{E}[\mathbf{x}_{t+1}\mathbf{x}_t^\top] = \Phi\,\mathbb{E}[\mathbf{x}_t\mathbf{x}_t^\top]$, which gives

$$
\hat{\Phi}_\text{YW} = \hat{C}_1\,\hat{C}_0^{-1}.
$$

The stationary covariance is set directly to the empirical zero-lag covariance:

$$
\hat{V}_\infty = \hat{C}_0.
$$

$Q$ is then recovered from the continuous Lyapunov equation.

### Properties

- **Fast**: only two matrix products and one inversion.
- **Consistent**: unbiased in the large-$T$ limit for stationary processes.
- **Limitation**: $\hat{V}_\infty = \hat{C}_0$ is the empirical covariance, which
  deviates from the true stationary covariance in finite samples (especially for
  short windows or slowly-decaying processes).

---

## 3. Method 2 — Conditional Maximum Likelihood (MLE)

**Key idea:** maximise the Gaussian log-likelihood of the discrete observations
$\{\mathbf{x}_t\}$ conditioned on $\mathbf{x}_0$.

### Likelihood

The conditional log-likelihood is

$$
\ell(\Phi, \Sigma_\varepsilon) =
-\frac{T-1}{2}\log|\Sigma_\varepsilon|
- \frac{1}{2}\sum_{t=0}^{T-2}
  (\mathbf{x}_{t+1} - \Phi\,\mathbf{x}_t)^\top
  \Sigma_\varepsilon^{-1}
  (\mathbf{x}_{t+1} - \Phi\,\mathbf{x}_t).
$$

### Estimators

The MLE for $\Phi$ is identical to the Yule-Walker estimate:

$$
\hat{\Phi}_\text{MLE} = \hat{C}_1\,\hat{C}_0^{-1}.
$$

The MLE for the innovation covariance is the residual second moment:

$$
\hat{\Sigma}_\varepsilon^\text{MLE}
= \frac{1}{T-1}\sum_{t=0}^{T-2}
  (\mathbf{x}_{t+1} - \hat{\Phi}\,\mathbf{x}_t)
  (\mathbf{x}_{t+1} - \hat{\Phi}\,\mathbf{x}_t)^\top.
$$

The stationary covariance is recovered **consistently** via the discrete Lyapunov equation:

$$
\hat{V}_\infty - \hat{\Phi}\,\hat{V}_\infty\,\hat{\Phi}^\top = \hat{\Sigma}_\varepsilon^\text{MLE}.
$$

### Difference from Yule-Walker

MLE sets $\hat{V}_\infty$ by solving the Lyapunov equation with the residual noise
rather than equating it directly to $\hat{C}_0$.  This gives a more consistent
estimate of $V_\infty$ (and therefore $Q$) when the finite-sample $\hat{C}_0$
deviates from the true stationary covariance.

---

## 4. Method 3 — Least-Squares Estimator with Degrees-of-Freedom Correction (LSE)

**Key idea:** correct the noise estimate for the degrees of freedom consumed by
fitting $\Phi$.

### Estimator

$\hat{\Phi}_\text{LSE}$ is identical to Yule-Walker. The innovation covariance uses a
DOF-corrected denominator:

$$
\hat{\Sigma}_\varepsilon^\text{LSE}
= \frac{1}{T - 1 - d}\sum_{t=0}^{T-2}
  (\mathbf{x}_{t+1} - \hat{\Phi}\,\mathbf{x}_t)
  (\mathbf{x}_{t+1} - \hat{\Phi}\,\mathbf{x}_t)^\top,
$$

where $d$ is the state dimension and $T-1-d$ (rather than $T-1$) accounts for the
$d$ parameters estimated per row of $\Phi$ (i.e., $d^2$ parameters total, but the
correction is applied per equation). $\hat{V}_\infty$ is again solved from the
discrete Lyapunov equation.

### When LSE differs from MLE

The correction is negligible for $T \gg d$ but becomes important when the
observation window is short relative to the state dimension (e.g., $T \approx 3d$
in decadal blocks). In those cases, the MLE denominator $T-1$ under-estimates the
true noise variance, biasing $Q$ downward.

---

## 5. Method 4 — EM Algorithm (Kalman Filter + RTS Smoother)

**Key idea:** treat the OU state as latent and iterate between computing the
expected sufficient statistics (E-step) and maximising the likelihood with respect
to $(\Phi, \Sigma_w)$ (M-step).

### State-space model

$$
\mathbf{z}_{t+1} = \Phi\,\mathbf{z}_t + \mathbf{w}_t,
\qquad \mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \Sigma_w),
$$
$$
\mathbf{x}_t = \mathbf{z}_t + \mathbf{v}_t,
\qquad \mathbf{v}_t \sim \mathcal{N}(\mathbf{0}, R),
$$

where $R = \alpha \overline{\sigma^2} I$ with $\alpha = 10^{-3}$ (default) is a small
regularising observation noise.  As $\alpha \to 0$ the EM solution converges to the
conditional MLE.

### E-step: Kalman forward filter

Initialise $\hat{\mathbf{z}}_{0|0} = \mathbf{x}_0$, $P_{0|0} = R$.  For $t = 0, \ldots, T-2$:

$$
\hat{\mathbf{z}}_{t+1|t} = \Phi\,\hat{\mathbf{z}}_{t|t},
\qquad
P_{t+1|t} = \Phi\,P_{t|t}\,\Phi^\top + \Sigma_w,
$$
$$
K_{t+1} = P_{t+1|t}\,(P_{t+1|t} + R)^{-1},
$$
$$
\hat{\mathbf{z}}_{t+1|t+1} = \hat{\mathbf{z}}_{t+1|t} + K_{t+1}(\mathbf{x}_{t+1} - \hat{\mathbf{z}}_{t+1|t}),
\qquad
P_{t+1|t+1} = (I - K_{t+1})\,P_{t+1|t}.
$$

### E-step: Rauch-Tung-Striebel (RTS) backward smoother

Initialise $\hat{\mathbf{z}}_{T-1|T-1}$, $P_{T-1|T-1}$ from the filter.  For $t = T-2, \ldots, 0$:

$$
G_t = P_{t|t}\,\Phi^\top\,P_{t+1|t}^{-1},
$$
$$
\hat{\mathbf{z}}_{t|T-1} = \hat{\mathbf{z}}_{t|t} + G_t\bigl(\hat{\mathbf{z}}_{t+1|T-1} - \hat{\mathbf{z}}_{t+1|t}\bigr),
\qquad
P_{t|T-1} = P_{t|t} + G_t\bigl(P_{t+1|T-1} - P_{t+1|t}\bigr)G_t^\top.
$$

The cross-covariance $P_{t,t+1|T-1} = P_{t+1|T-1}\,G_t^\top + \hat{\mathbf{z}}_{t+1|T-1}\hat{\mathbf{z}}_{t|T-1}^\top$
is also stored.

### M-step: closed-form parameter updates

Define the sufficient statistics

$$
S_{t,t} = \sum_{t=0}^{T-2}\bigl(P_{t|T-1} + \hat{\mathbf{z}}_{t|T-1}\hat{\mathbf{z}}_{t|T-1}^\top\bigr),
$$
$$
S_{t+1,t} = \sum_{t=0}^{T-2} P_{t,t+1|T-1},
$$
$$
S_{t+1,t+1} = \sum_{t=0}^{T-2}\bigl(P_{t+1|T-1} + \hat{\mathbf{z}}_{t+1|T-1}\hat{\mathbf{z}}_{t+1|T-1}^\top\bigr).
$$

The M-step updates are

$$
\hat{\Phi}^{\text{new}} = S_{t+1,t}\,S_{t,t}^{-1},
\qquad
\hat{\Sigma}_w^{\text{new}} = \frac{1}{T-1}\bigl(S_{t+1,t+1} - \hat{\Phi}^{\text{new}}\,S_{t+1,t}^\top\bigr).
$$

### Convergence

The algorithm iterates until

$$
\frac{\|\hat{\Phi}^{\text{new}} - \hat{\Phi}^{\text{old}}\|_F}{\|\hat{\Phi}^{\text{old}}\|_F} < \text{tol}
\qquad (\text{default } 10^{-6}).
$$

### Properties

- Handles ill-conditioned windows gracefully through the regularisation $R$.
- More computationally expensive than YW/MLE/LSE ($O(T d^2)$ per iteration).
- Approaches conditional MLE as $R \to 0$.

---

## 6. Method 5 — Self-Weighted Robust Estimator

**Key idea:** down-weight large observations to reduce the influence of outliers
and heavy-tailed innovations.

### Weights

Each lag-1 pair $(\mathbf{x}_t, \mathbf{x}_{t+1})$ is assigned a weight

$$
w_t = \frac{1}{1 + \|\mathbf{x}_t\|^2 / h^2},
\qquad
h^2 = \text{median}_t\bigl(\|\mathbf{x}_t\|^2\bigr).
$$

The bandwidth $h$ is the root-median-squared norm of the observations, so
typical points receive $w_t \approx 0.5$ and extreme points are suppressed toward zero.

### Estimator

Define the weighted cross-moment matrices

$$
\mathbf{S}_{00} = \sum_{t=0}^{T-2} w_t\,\mathbf{x}_t\,\mathbf{x}_t^\top,
\qquad
\mathbf{S}_{10} = \sum_{t=0}^{T-2} w_t\,\mathbf{x}_{t+1}\,\mathbf{x}_t^\top.
$$

The robust transition estimate is

$$
\hat{\Phi}_\text{rob} = \mathbf{S}_{10}\,\mathbf{S}_{00}^{-1}.
$$

The weighted residual covariance is

$$
\hat{\Sigma}_\varepsilon^\text{rob}
= \frac{\sum_{t} w_t\,\boldsymbol{r}_t\,\boldsymbol{r}_t^\top}{\sum_t w_t},
\qquad
\boldsymbol{r}_t = \mathbf{x}_{t+1} - \hat{\Phi}_\text{rob}\,\mathbf{x}_t,
$$

and $\hat{V}_\infty$ is solved from the discrete Lyapunov equation as in MLE/LSE.

### Properties

- Inspired by self-weighting (Ling, 2005, JRSS B 67:381-393).
- Reduces sensitivity to occasional extreme events (El Niño episodes, volcanic
  eruptions, etc.) that would distort the moment estimates.
- Asymptotically consistent under mild moment conditions weaker than those
  required by MLE.

---

## 7. Method 6 — VAR($p$) Moment-Matched Recovery

**Key idea:** fit a Vector Autoregression of order $p > 1$ and recover a
valid $d$-dimensional OU parameter set $(\Gamma, Q, V_\infty)$ by matching
the VAR($p$)-implied lag-0 and lag-1 covariances via Yule-Walker.

### Motivation

The discrete-time OU is exactly a VAR(1).  When residual autocorrelation is detected
at lags $\geq 2$ (Ljung-Box or Hosking test fails after a VAR(1) fit), a VAR($p$)
provides a better description.  The **moment-matched recovery** extracts the
enriched covariance structure from the VAR($p$) while returning a mathematically
valid $d$-dimensional drift matrix suitable for the standard IV-FDT pipeline.

### VAR($p$) model

$$
\mathbf{x}_{t+1} = A_1\,\mathbf{x}_t + A_2\,\mathbf{x}_{t-1}
                 + \cdots + A_p\,\mathbf{x}_{t-p+1} + \boldsymbol{\varepsilon}_t,
\qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \Sigma_\varepsilon).
$$

The matrices $A_1, \ldots, A_p$ are estimated by OLS (equivalent to Gaussian MLE).

### Companion-form embedding

Define the extended state $\mathbf{z}_t = [\mathbf{x}_t^\top,\, \mathbf{x}_{t-1}^\top,\,
\ldots,\, \mathbf{x}_{t-p+1}^\top]^\top \in \mathbb{R}^{pd}$.  The VAR($p$) is
equivalent to the VAR(1)

$$
\mathbf{z}_{t+1} = \Phi_c\,\mathbf{z}_t + \tilde{\boldsymbol{\varepsilon}}_t,
$$

where the companion matrix is

$$
\Phi_c = \begin{pmatrix}
A_1 & A_2 & \cdots & A_{p-1} & A_p \\
I_d & 0   & \cdots & 0       & 0   \\
0   & I_d & \cdots & 0       & 0   \\
\vdots & & \ddots & \vdots  & \vdots \\
0   & 0   & \cdots & I_d     & 0
\end{pmatrix} \in \mathbb{R}^{pd \times pd}.
$$

The companion stationary covariance $V_c = \langle \mathbf{z}_t \mathbf{z}_t^\top \rangle$
is computed from the discrete Lyapunov equation:

$$
V_c = \Phi_c V_c \Phi_c^\top + \tilde{\Sigma}_\varepsilon.
$$

### Moment-matched recovery

The top-left $d \times d$ block of $V_c$ is the VAR($p$)-implied **lag-0 covariance**
$C_0 = V_c[:d, :d]$, and the block shifted by $d$ columns is the implied
**lag-1 covariance** $C_1 = V_c[:d, d:2d]$.  Because $V_c$ captures the full
multi-lag structure of the VAR($p$) through the companion Lyapunov equation,
$C_0$ and $C_1$ encode dynamics beyond lag-1.

A standard Yule-Walker step then recovers the best VAR(1) approximation to these
implied moments:

$$
\Phi = C_1 C_0^{-1}, \qquad
\Gamma = -\frac{\log \Phi}{\Delta t}, \qquad
V_\infty = C_0, \qquad
Q = \Gamma V_\infty + V_\infty \Gamma^\top.
$$

**Result:** the returned $\Gamma$ is guaranteed to have all Re$(\lambda_i) > 0$
(valid continuous-time drift matrix) and inherits the richer correlation structure
learned by the VAR($p$) fit.  The guarantee comes from the two numerical safeguards
described below.

### Numerical robustness for near-unit-root VAR fits

OLS-estimated VAR($p$) coefficients can place companion eigenvalues on or just
outside the unit circle, particularly in short windows or when the data contain
slowly-decaying modes.  Two automatic corrections are applied in
`estimate_var_parameters`:

**1. Companion eigenvalue deflation.**
Before the discrete Lyapunov solve, the spectral radius of $\Phi_c$ is checked.
If $\rho(\Phi_c) = \max_i|\lambda_i(\Phi_c)| \geq 1$, the entire matrix is scaled
down so the largest eigenvalue lands at 0.999:

$$
\Phi_c \leftarrow \frac{0.999}{\rho(\Phi_c)}\,\Phi_c.
$$

This is necessary because `scipy.linalg.solve_discrete_lyapunov` requires a
strictly contractive $\Phi_c$ ($\rho < 1$) to guarantee a unique, bounded
solution.  Without deflation, the Lyapunov solve is numerically unstable and
returns an inaccurate $V_c$, which corrupts the extracted $C_0$, $C_1$, and
therefore the moment-matched $\Phi$ and $\Gamma$.

A `UserWarning` is emitted with the original spectral radius and the shrinkage
factor applied, e.g.:

```
UserWarning: VAR(2) companion has |eigenvalue| ≥ 1 (max=1.002486) —
shrinking Phi_comp by 0.997516 to enforce stationarity before the Lyapunov solve.
```

Note: the `'Phi_comp'` entry in the returned result dict reflects the
*deflated* companion matrix, not the raw OLS one.

**2. Moment-matched $\Gamma$ stability projection.**
After the Yule-Walker step $\Gamma = -\log(\Phi)/\Delta t$, the matrix logarithm
can still produce small negative real eigenvalues due to floating-point noise in
$V_c$ (even after deflation).  A scalar diagonal shift is applied when needed:

$$
\Gamma \leftarrow \Gamma + \max(0,\; \varepsilon_\text{stab} - \min_i \text{Re}(\lambda_i(\Gamma)))\,I,
\qquad \varepsilon_\text{stab} = 10^{-6},
$$

ensuring all Re$(\lambda_i(\Gamma)) \geq \varepsilon_\text{stab}$ and that the
downstream gradient descent always starts from a physically valid OU drift matrix.

**Practical implication.**
When your window is near the feasibility boundary (small $T/k$), the VAR($p$)
fit is noisy and the companion may be near-unit-root.  The deflation and
stability projection keep the pipeline running and provide a valid seed for GD
refinement, but the eigenvalues of $\Gamma$ will be small (slow mean-reversion),
reflecting the genuine near-unit-root character of the data.  If the stationarity
tests in Step 2 already flag concerns, prefer a lower $p$ or a wider window over
relying on deflation alone.

### Lag-order selection

`select_var_order(data, p_max=12, criterion='bic', min_t_over_k=5)` minimises AIC or BIC
to choose $p$, subject to a $T/k \geq \text{min\_t\_over\_k}$ constraint that prevents
overfitting in the small-$T$ regime.  BIC is the default: it penalises extra parameters
more heavily than AIC.

The total parameter count is $k = p d^2 + d(d+1)/2$ (lag matrices plus a symmetric noise
covariance).  When `min_t_over_k > 0`, the routine displays a feasibility column (✅ / ✗)
alongside the information criterion and selects the feasible $p$ with the lowest IC.
If no $p$ meets the constraint, `best_p` is returned as `None` and the caller should fall
back to a lower `p_max` or wider window.  Pass `min_t_over_k=0` to disable the constraint
and fall back to unconstrained IC-based selection.

### API

```python
from 3_ou_parameters_fitting import estimate_var_parameters, select_var_order

p_opt, _ = select_var_order(data, p_max=6, criterion='bic', min_t_over_k=5)
result   = estimate_var_parameters(data, p=p_opt, dt=1.0, verbose=True)

Gamma = result['Gamma']   # d×d drift matrix (moment-matched)
Q     = result['Q']       # d×d diffusion matrix
V_inf = result['V_inf']   # d×d stationary covariance
Phi   = result['Phi']     # d×d transition matrix exp(-Γ Δt)
```

The `result` dictionary also contains:

| Key | Description |
|-----|-------------|
| `Phi_comp` | Companion transition matrix $\Phi_c \in \mathbb{R}^{pd \times pd}$ |
| `Gamma_comp`, `Q_comp`, `V_comp` | Full companion-space parameters |
| `Phi_list` | List $[A_1, \ldots, A_p]$ of fitted lag matrices |
| `Sigma_eps` | Fitted innovation covariance $\Sigma_\varepsilon \in \mathbb{R}^{d \times d}$ |
| `residuals` | Residual array of shape $(T-p,\, d)$ |
| `r_squared` | Per-node $R^2$ |
| `p`, `d_orig` | Lag order and original state dimension |

Pass `result['Sigma_eps']` as the `sigma_eps_ref` argument of
`compute_model_diagnostics` to get a meaningful Q\_rel\_error (see
`README_Goodness_of_Fit.md`, Section 7).

### Feasibility

The parameter count is $k = p d^2 + d(d+1)/2$ (lag matrices plus a symmetric noise
covariance); a practical guideline is $T/k \geq 5$.  For example, with $d = 7$ nodes and
monthly sampling:

| Window  | $T$ | $p$ | $k$ | $T/k$ | Feasible? |
|---------|-----|-----|-----|-------|-----------|
| 20 yr   | 240 | 1   |  77 |  3.1  | No        |
| 20 yr   | 240 | 2   | 126 |  1.9  | No        |
| 30 yr   | 360 | 1   |  77 |  4.7  | No        |
| 30 yr   | 360 | 2   | 126 |  2.9  | No        |
| 40 yr   | 480 | 1   |  77 |  6.2  | Yes       |
| 40 yr   | 480 | 2   | 126 |  3.8  | No        |
| 50 yr   | 600 | 1   |  77 |  7.8  | Yes       |
| 50 yr   | 600 | 2   | 126 |  4.8  | No        |
| Full    | 780 | 1   |  77 | 10.1  | Yes       |
| Full    | 780 | 2   | 126 |  6.2  | Yes       |

Only the full series (65 yr) supports VAR(2) with $T/k = 6.2 \geq 5$.
For sliding windows shorter than 40 yr only VAR(1) is feasible; windows
of 40–50 yr support VAR(1) comfortably but VAR(2) remains infeasible.

### Pipeline configuration

Set `VAR_ORDER` in the notebook configuration cell:

```python
VAR_ORDER = None   # standard OU / VAR(1) — default
VAR_ORDER = 2      # VAR(2) with moment-matched recovery (stable)
```

The seasonal analysis (`run_block_b`) does not support VAR($p > 1$) because it
uses non-contiguous time pairs.

---

## 8. Recovering $\Gamma$ from $\Phi$ via the Matrix Logarithm

All five methods share the step

$$
\hat{\Gamma} = -\frac{\log \hat{\Phi}}{\Delta t},
$$

where $\log$ denotes the **principal matrix logarithm**.  This is computed via
`scipy.linalg.logm`.  If the matrix logarithm fails (e.g., $\Phi$ has
negative real eigenvalues), the first-order fallback

$$
\hat{\Gamma} \approx \frac{I - \hat{\Phi}}{\Delta t}
$$

is used with a warning.  Stability requires $\text{Re}(\lambda_i(\Gamma)) > 0$ for all $i$,
which corresponds to $|\lambda_i(\Phi)| < 1$.

---

## 9. PSD Projection of $Q$

After computing $Q = \Gamma V_\infty + V_\infty \Gamma^\top$, numerical noise can
occasionally produce small negative eigenvalues.  The matrix is projected to the
positive semi-definite cone by

$$
Q \leftarrow \mathbf{V}\,\text{diag}\!\bigl(\max(\lambda_i,\, 10^{-10})\bigr)\,\mathbf{V}^\top,
$$

where $\mathbf{V}\,\text{diag}(\lambda_i)\,\mathbf{V}^\top$ is the eigendecomposition of the
symmetrised $Q$.  A warning is emitted whenever this projection is triggered.

---

## 10. Comparison Diagnostics

The function `compare_estimation_methods` runs all five methods on the same
dataset and reports the following for each:

| Metric | Definition |
|--------|-----------|
| $\|\Gamma\|_F$ | Frobenius norm of the drift matrix |
| $\|Q\|_F$ | Frobenius norm of the diffusion matrix |
| $\|V_\infty\|_F$ | Frobenius norm of the stationary covariance |
| `Q_rel_err` | $\|\hat{Q}_\text{res} - Q\|_F / \|Q\|_F$, where $\hat{Q}_\text{res} = \Gamma \hat{C}_\text{res} + \hat{C}_\text{res}\Gamma^\top$ |
| `Lyap_res` | $\|\Gamma V_\infty + V_\infty\Gamma^\top - Q\|_F / \|Q\|_F$ (should be $\approx 0$) |
| `R2_mean` | Mean one-step prediction $R^2$ across nodes: $1 - \text{Var}(\mathbf{r}_t)/\text{Var}(\mathbf{x}_t)$ |

A small `Lyap_res` confirms internal consistency (the returned $(\Gamma, Q, V_\infty)$
satisfy their own Lyapunov equation). `Q_rel_err` measures how closely the fitted
noise model matches the empirical residual variance.

---

## 11. Choosing a Method

| Situation         | Recommended method |
|-------------------|--------------------|
| Long series ($T \gg d^2$), no outliers | `yule-walker` (fast, reliable) |
| Moderate $T$, want consistent $V_\infty$ | `mle` |
| Short windows ($T \sim 3d$) | `lse` (DOF correction reduces bias in $Q$) |
| Ill-conditioned covariance, noisy data | `em` (Kalman regularisation) |
| Heavy tails or outlier events | `robust` |
| Residual autocorrelation at lag $\geq 2$ (Ljung-Box or Hosking fails) | VAR($p$) moment-matched recovery; set `VAR_ORDER = 2` and confirm $T/k \geq 5$ |

The default in the pipeline is `yule-walker` with `VAR_ORDER = None`.  For moderate
sample sizes (monthly, $T \gtrsim 120$, $d \leq 12$) all five standard methods give
very similar results; the choice matters mainly for short decadal windows.  VAR(2)
with moment-matched recovery is the natural next step when the Hosking portmanteau
test reports significant multi-lag residual cross-correlations.

---

## 12. Gamma-Only Refinement by Gradient Descent

**Key idea:** After obtaining an initial estimate $(\Gamma_\text{init}, Q_\text{init})$
from any of the standard estimators, refine **only $\Gamma$** by gradient descent,
keeping $Q$ fixed at $Q_\text{init}$.  This sharpens the lag-$\tau$ correlation structure
while preserving the overall signal amplitude.

### Why fix Q?

$Q$ (noise covariance) controls the overall variance of the process via the stationary
covariance $V_\infty = \text{Lyapunov}(\Gamma, Q)$.  If $Q$ were also optimised, the
loss can inadvertently inflate or deflate $V_\infty$, breaking the amplitude of simulated
trajectories and making the parameters inconsistent with the empirical zero-lag covariance.
Fixing $Q$ to the value returned by the chosen estimator (which already matches the
empirical variance) avoids this entirely.

### Optimisation approach

The function `refine_ou_gamma_gradient_descent` uses `scipy.optimize.minimize` with
the L-BFGS-B algorithm.  The parameter vector contains only:

- **$\Gamma$**: $d^2$ free parameters (no symmetry constraint).  A `support_mask`
  can freeze selected entries to their initial values (structural zeros).

At each optimiser step:

1. Apply the support mask to $\Gamma$ (freeze masked-out entries).
2. Project $\Gamma$ to stability (min Re(eigenvalue) $\geq \varepsilon_\text{stab}$).
3. Solve the continuous Lyapunov equation with fixed $Q$: $\Gamma V_\infty + V_\infty \Gamma^\top = Q_\text{init}$.
4. Compute $C_{\tau_1,\text{sim}} = \exp(-\Gamma \tau_1 \Delta t) \, V_\infty$ and
   $C_{\tau_2,\text{sim}} = \exp(-\Gamma \tau_2 \Delta t) \, V_\infty$,
   each normalised by the fixed empirical denominator $\hat{\sigma}_i \hat{\sigma}_j$.
5. Return the combined loss comparing both predictions to empirical targets.

### Loss function

$$
L = w_1 \, \|C_{\tau_1,\text{emp}}^\text{norm} - C_{\tau_1,\text{sim}}^\text{norm}\|^2
  + w_2 \, \|C_{\tau_2,\text{emp}}^\text{norm} - C_{\tau_2,\text{sim}}^\text{norm}\|^2
$$

where $\tau_1 < \tau_2$ are the two lag parameters (default: $\tau_1 = 1$, $\tau_2 = 2$).
The weights depend on `loss_type`:

| `loss_type` | $w_1$ (lag $\tau_1$) | $w_2$ (lag $\tau_2$) |
|-------------|----------------------|----------------------|
| `'mse'` | 1 | 1 |
| `'mse_norm'` (default) | $1/\|C_{\tau_1,\text{emp}}^\text{norm}\|^2$ | $1/\|C_{\tau_2,\text{emp}}^\text{norm}\|^2$ |
| `'pearson'` | $1 - r(\text{triu}(C_{\tau_1,\text{emp}}^\text{norm}), \text{triu}(C_{\tau_1,\text{sim}}^\text{norm}))$ | same for $\tau_2$ |

### Why two lag-tau terms instead of FC + one lag

The zero-lag FC comparison was removed from the loss because it provides no genuine
optimisation signal for standard OU estimators: Yule-Walker sets $V_\infty = \hat{C}_0$
exactly, and MLE/LSE/EM solve the discrete Lyapunov equation with residual noise giving
$V_\infty \approx \hat{C}_0$ to within a relative error of $\sim 0.4\%$.  The FC term
was therefore trivially near-zero for all starting points, contributing no gradient.

Using $C_{\tau_1}$ and $C_{\tau_2}$ (two non-zero lags) instead guarantees that at
least one term provides a meaningful gradient signal regardless of the estimation mode:

- **Standard estimation (no GD):** $C_{\tau_1}$ ($\tau=1$) is trivially reproduced by
  Yule-Walker by construction ($\Phi \hat{C}_0 = \hat{C}_1$ exactly); $C_{\tau_2}$
  ($\tau=2$) is the genuine constraint YW never directly optimises.
- **After GD refinement (tau_lag2=2):** $C_{\tau_2}$ is the optimisation target
  (near-perfect at convergence); $C_{\tau_1}$ then validates that lag-1 structure was
  preserved — a non-trivial check.

Either way, at least one of the two metrics is a genuinely independent validation.

### API

```python
from 3_ou_parameters_fitting import refine_ou_gamma_gradient_descent

# Initial estimate from any standard method
Gamma_init, Q_init, V_inf_init, Phi_init = estimate_ou_parameters(
    data, dt=1.0, method='yule-walker')

# Gamma-only refinement (Q stays fixed at Q_init)
Gamma, Q, V_inf, Phi, info = refine_ou_gamma_gradient_descent(
    data, Gamma_init, Q_init, dt=1.0,
    tau_lag1          = 1,           # first lag (lag-1; validates that YW lag-1 fit is preserved)
    tau_lag2          = 2,           # second lag (lag-2; independent constraint not directly optimised by YW)
    max_iter          = 500,         # L-BFGS-B max iterations
    iter_check        = 50,          # print progress every N iterations
    loss_type         = 'mse_norm',  # 'mse' | 'mse_norm' | 'pearson'
    lambda_gamma      = 0.0,         # L2 regularisation on Gamma (0 = off)
    use_analytical_grad = True,      # use analytical gradient (faster, recommended)
    verbose           = True,
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | (T, d) array | — | Raw (un-demeaned) observations |
| `Gamma_init` | (d, d) array | — | Initial drift matrix |
| `Q_init` | (d, d) array | — | Initial noise covariance (symmetric PSD) |
| `dt` | float | 1.0 | Sampling interval |
| `tau_lag1` | int | 1 | First lag in units of dt (used as lag-$\tau_1$ target in the loss) |
| `tau_lag2` | int | 2 | Second lag in units of dt (used as lag-$\tau_2$ target in the loss) |
| `max_iter` | int | 10000 | L-BFGS-B maximum iterations |
| `iter_check` | int | 50 | Print progress every N iterations |
| `loss_type` | str | 'mse_norm' | Loss function type: `'mse'`, `'mse_norm'`, or `'pearson'` |
| `support_mask` | (d, d) bool or None | None | True where Gamma may be updated (frozen elsewhere) |
| `eps_stab` | float | 1e-6 | Minimum Re(eigenvalue) of Gamma |
| `lambda_gamma` | float | 0.0 | L2 regularisation weight on $\Gamma$ (see below) |
| `use_analytical_grad` | bool | True | Use analytical gradient (recommended; falls back to finite differences if not available) |
| `verbose` | bool | False | Print progress |

### Returns

| Return | Shape | Description |
|--------|-------|-------------|
| `Gamma` | (d, d) | Refined drift matrix |
| `Q` | (d, d) | = `Q_init` (unchanged) |
| `V_inf` | (d, d) | Stationary covariance $\text{Lyapunov}(\Gamma, Q_\text{init})$ for refined $\Gamma$ |
| `Phi` | (d, d) | Discrete transition matrix $\exp(-\Gamma \Delta t)$ |
| `info` | dict | Convergence history: `'loss'`, `'error_tau1'`, `'error_tau2'` |

### Multi-start variant

```python
Gamma, Q, V_inf, Phi, info = refine_ou_gamma_multistart(
    data, Gamma_init, Q_init, dt=1.0,
    n_starts      = 5,           # number of random initialisations
    perturb_scale = 20.0,        # perturbation magnitude (20%)
    perturbation  = 'multiplicative',  # or 'additive'
    verbose       = True,
    **GD_PARAMS,
)
```

Runs the optimiser from multiple perturbed starting points and returns the
best result.  Start 0 always uses the unperturbed $(\Gamma_\text{init}, Q_\text{init})$;
subsequent starts perturb both matrices.

### When is refinement most useful?

| Scenario | Recommendation |
|----------|---------------|
| Seed from Yule-Walker, want better lag-2+ fit | `tau_lag1=1, tau_lag2=2` — tau_lag2 adds a constraint YW never directly optimises; tau_lag1 validates lag-1 was preserved |
| Structural zeros in Gamma (domain knowledge) | Provide `support_mask` to freeze unwanted entries |
| Seed from physical model / heuristic (not moment-matching) | `tau_lag1=1, tau_lag2=2` — both lags are unconstrained at the starting point, so the optimiser refines the full temporal structure |
| Concerned about local minima | Use `refine_ou_gamma_multistart` with `n_starts >= 5` |

### L2 Regularisation (`lambda_gamma`)

The full loss function with regularisation is:

$$
L_\text{total} = w_1 \|\ldots\|^2 + w_2 \|\ldots\|^2
  + \lambda_\Gamma \|\Gamma - \Gamma_\text{init}\|_F^2
$$

The penalty anchors the solution near the initial estimate, preventing the
optimiser from chasing noise in short windows.

**When to use regularisation:**

| Scenario | Recommendation |
|----------|----------------|
| Long window ($T \gg d$), good initial estimate | `lambda_gamma=0` (no anchor needed) |
| Short window ($T \sim 5d$ or less) | `lambda_gamma=0.01–0.1` |
| Trust initial estimate strongly (physical prior) | Higher values, e.g. `lambda_gamma=0.1` |
| Only want to improve lag-2 fit, not move Gamma much | `lambda_gamma=0.01` |

A typical safe default for monthly data with $d = 7$–$20$ nodes and $T \sim 100$
is `lambda_gamma=0.01`.  Set to 0 if you want the unconstrained best-fit solution.

### Analytical Gradient

When `use_analytical_grad=True` (the default), the gradient of the loss with respect
to $\Gamma$ is computed analytically rather than by finite differences.
This is **~5× faster** and numerically more accurate (verified by `scipy.optimize.check_grad`
to error $\approx 10^{-5}$, well below the $10^{-4}$ threshold).

The analytical gradient uses two results:

**1. Fréchet derivative of the matrix exponential** for the $C_\tau$ paths:

The transition matrix $\Phi_k = \exp(-\tau_k \Delta t \, \Gamma)$ enters the loss via
$C_{\tau_k} = \Phi_k V_\infty$.  Setting $A_k = -\tau_k \Delta t \, \Gamma$ and
$S_k = (dL/dC_{\tau_k}) \, V_\infty$:

$$
\frac{\partial L}{\partial \Gamma}\bigg|_{\Phi_k}
= -\tau_k \Delta t \cdot \mathcal{F}(A_k^\top,\, S_k)
$$

where $\mathcal{F}(A, E) = \text{expm\_frechet}(A, E)$ denotes the Fréchet derivative
of the matrix exponential at $A$ in direction $E$ (computed via `scipy.linalg.expm_frechet`).

**2. Adjoint Lyapunov equation** for the $V_\infty$ path ($Q$ fixed):

Since $Q$ is fixed, $V_\infty$ depends on $\Gamma$ only via
$\Gamma V_\infty + V_\infty \Gamma^\top = Q$.  The free gradient of the loss w.r.t.
$V_\infty$ is $dL/dV_\infty = \sum_k \Phi_k^\top H_k$ (where $H_k = dL/dC_{\tau_k}$).
Symmetrising: $P = \frac{1}{2}(dL/dV_\infty + (dL/dV_\infty)^\top)$.
The adjoint $\Lambda$ solves:

$$
\Gamma^\top \Lambda + \Lambda \Gamma = P
$$

(solved with `scipy.linalg.solve_continuous_lyapunov`).  The contribution to the
gradient is:

$$
\frac{\partial L}{\partial \Gamma}\bigg|_{V_\infty} = -2\,\Lambda V_\infty
$$

No Cholesky gradient is needed since $Q$ is not optimised.

Each step requires one Lyapunov solve and two `expm_frechet` evaluations — comparable
to the cost of a single objective function evaluation.

**Fallback:** if `use_analytical_grad=False`, the function falls back to L-BFGS-B's
built-in finite-difference gradient.  All three loss types (`'mse'`, `'mse_norm'`,
`'pearson'`) have analytical gradients implemented; a warning is printed only when an
unrecognised `loss_type` is passed with `use_analytical_grad=True`.

### Expected output

```
  GD    50/500  loss(mse_norm)=0.012345  [tau1=0.006123  tau2=0.006222]
  GD   100/500  loss(mse_norm)=0.004567  [tau1=0.002234  tau2=0.002333]
  GD   150/500  loss(mse_norm)=0.001890  [tau1=0.000945  tau2=0.000945]
  GD: converged after 187 iterations  final loss=0.001234
```

Both lag-$\tau_1$ and lag-$\tau_2$ component losses should decrease together.  L-BFGS-B typically converges
in 100–500 iterations, much faster than the old pseudo-gradient approach which
required 5000–10000 iterations and often failed to converge.

### Pipeline integration (notebooks + `7_pipeline.py`)

In the notebooks, set `GRADIENT_DESCENT = True` and configure `GD_PARAMS`.
To enable multi-start, set `GD_MULTISTART['enabled'] = True`:

```python
GRADIENT_DESCENT = True
GD_PARAMS = dict(
    tau_lag1          = 1,           # lag-1: validates that the YW/MLE lag-1 fit is preserved
    tau_lag2          = 2,           # lag-2: independent constraint not directly optimised by YW
    max_iter          = 1000,
    iter_check        = 50,
    loss_type         = 'mse_norm',
    lambda_gamma      = 0.0,         # L2 regularisation on Gamma (0 = off)
    use_analytical_grad = True,      # use analytical gradient (recommended)
    verbose           = True,
)

GD_MULTISTART = dict(
    enabled        = True,       # activate multi-start
    n_starts       = 5,
    perturb_scale  = 20.0,
    perturbation   = 'multiplicative',
    rng_seed       = 42,
)
```

The pipeline automatically merges `GD_MULTISTART` into `GD_PARAMS` when enabled.
In `7_pipeline.py`, the same is achieved by passing a `'multistart'` key:

```python
gradient_descent = {
    'tau_lag1': 1, 'tau_lag2': 2, 'max_iter': 1000, 'loss_type': 'mse_norm',
    'multistart': {
        'n_starts': 5, 'perturb_scale': 20.0,
        'perturbation': 'multiplicative', 'rng_seed': 42,
    },
}
```
