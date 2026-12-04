# 04_compute_metrics.ipynb

**Compute the IV–FDT metrics for every subject in wake (W) and N3 sleep — the foundation notebook everything else consumes.** Adapted from the HCP version of this stage (`../../neuro_HCP/04_compute_metrics/`).

| | |
|---|---|
| **Role** | Feeds [`05_IV-FDT_metrics`](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md) and [`09_classification`](../09_classification/README_09_classification.md) ([`08_influence_susceptibility`](../08_influence_susceptibility/README_08_influence_susceptibility.md) and `11_complementary_nonequilibrium_metrics/perturbability_vs_deco/` recompute the same quantities themselves and don't read this notebook's output) |
| **Input** | Subject-level Hopf parameters, `Hopf_params_subjects_WakeSleep/*.mat` |
| **Output** | One `.mat` file per condition, `FDT_Metrics_WakeSleep/Subjects/` |
| **Cost** | 15 subjects × 2 conditions = 30 Lyapunov solves (seconds) |

---

## Table of Contents

1. [Overview](#1-overview)
2. [The physical model](#2-the-physical-model)
   - 2.1 [Linearised Hopf network](#21-linearised-hopf-network)
   - 2.2 [Stationary covariance and the IV–FDT matrix](#22-stationary-covariance-and-the-ivfdt-matrix)
   - 2.3 [Variance normalisation](#23-variance-normalisation)
3. [Node and global metrics](#3-node-and-global-metrics)
   - 3.1 [Node-level metrics](#31-node-level-metrics)
   - 3.2 [Global (RMS) metrics](#32-global-rms-metrics)
   - 3.3 [The bounded order parameter $\rho_{\mathrm{brk}}$](#33-the-bounded-order-parameter-rho_mathrmbrk)
4. [Notebook walkthrough](#4-notebook-walkthrough)
5. [Configuration reference](#5-configuration-reference)
6. [Output schema](#6-output-schema)
7. [How to run](#7-how-to-run)
8. [Bibliography](#8-bibliography)

---

## 1. Overview

This notebook is the computational engine of the pipeline. For each of the two
conditions (`W`, wake, as baseline; `N3`, deep sleep) and for every subject, it:

1. Builds the linear drift matrix $\boldsymbol\Gamma$ of the linearised Hopf
   whole-brain model from that subject's fitted parameters.
2. Solves the Lyapunov equation for the stationary covariance
   $\mathbf V_\infty$.
3. Computes the closed-form **integral violation of the fluctuation–dissipation
   theorem** (IV–FDT), $\mathbf I_\infty$, and its variance-normalised form
   $\mathbf I_\infty^{(\mathrm{var})}$.
4. Reduces $\mathbf I_\infty^{(\mathrm{var})}$ to per-node and global scalar
   summaries, including the **symmetric RMS** $I_{\mathrm{sym}}^{\mathrm{RMS}}$
   that feeds the bounded irreversibility order parameter used throughout the
   rest of the paper.
5. Saves everything — and, optionally, the full $62\times62$ matrices — to disk.

Every other notebook in this set either reads these `.mat` files directly
(`05_IV-FDT_metrics` and `09_classification`) or recomputes the same
quantities in a fully self-contained way (`08_influence_susceptibility`;
`11_complementary_nonequilibrium_metrics/perturbability_vs_deco/`) using
the identical model described below.

---

## 2. The physical model

### 2.1 Linearised Hopf network

Each of the $N=62$ DK62 regions (the 62 cortical Desikan–Killiany regions of DBS80;
no subcortical regions) is modelled as a Stuart–Landau
(Hopf) oscillator linearised about its fixed point, coupled through an
effective connectivity matrix $\mathbf C$. Writing $\mathbf u=(x_1,\dots,x_N,y_1,\dots,y_N)^\top$
for the concatenated real/imaginary quadratures, the deterministic part of
the dynamics is $\dot{\mathbf u}=-\boldsymbol\Gamma\,\mathbf u$ with drift matrix

$$
\boldsymbol\Gamma = -\mathbf A,\qquad
\mathbf A =
\begin{pmatrix}
\mathbf A_{xx} & -\,\mathrm{diag}(\boldsymbol\omega)\\[2pt]
\mathrm{diag}(\boldsymbol\omega) & \mathbf A_{xx}
\end{pmatrix},\qquad
\mathbf A_{xx} = \mathrm{diag}(\mathbf a - g\,\mathbf S) + g\,\mathbf C,
$$

where $a_i$ is the per-node bifurcation parameter, $\omega_i = 2\pi f_i$ the
angular intrinsic frequency, $g$ the global coupling constant, $\mathbf C$ the
(subject-level) effective connectivity matrix and $S_i=\sum_j C_{ij}$ its row
sums (`construct_matrix_A` in `fdt.ivfdt_metrics`).
Stochastic input is additive Gaussian noise with diagonal covariance
$\mathbf Q=\mathrm{diag}(\sigma_1^2,\dots,\sigma_N^2,\sigma_1^2,\dots,\sigma_N^2)$
(same amplitude on the $x$ and $y$ quadratures).

> **Stability.** $\boldsymbol\Gamma$ must be Hurwitz in the paper's sign
> convention — all eigenvalues with **positive** real part — for the
> stationary covariance to exist. `check_Hurwitz_stability` verifies this for
> every subject and warns (rather than silently producing garbage) if it
> fails.

### 2.2 Stationary covariance and the IV–FDT matrix

The stationary covariance solves the continuous Lyapunov equation

$$
\boldsymbol\Gamma\,\mathbf V_\infty + \mathbf V_\infty\,\boldsymbol\Gamma^\top = \mathbf Q .
$$

The raw (non-normalised) IV–FDT matrix is then

$$
\mathbf I_\infty = \tfrac12\bigl(\mathbf V_\infty - \boldsymbol\Gamma^{-1}\mathbf V_\infty\boldsymbol\Gamma^\top\bigr)
\;\equiv\;
\mathbf V_\infty - \tfrac12\,\boldsymbol\Gamma^{-1}\mathbf Q ,
$$

a scalar measure of how far the fluctuation–dissipation relation is violated
at each parcel pair, integrated over all time lags. The two forms on the
right are algebraically identical — substitute
$\boldsymbol\Gamma^{-1}\mathbf Q=\mathbf V_\infty+\boldsymbol\Gamma^{-1}\mathbf V_\infty\boldsymbol\Gamma^\top$
from the Lyapunov equation to see it — and the notebook uses the first form
(`I_inf_var_matrix`) since it only needs $\mathbf V_\infty$, while
`08_influence_susceptibility` and `11_complementary_nonequilibrium_metrics/perturbability_vs_deco/`
use the second (`compute_I_inf`) since they also need $\mathbf Q$
explicitly for $\chi_\infty$. Both give bit-identical results.

Only the observable **x-block** (upper-left $62\times62$ submatrix of the full
$124\times124$ object) is retained for all downstream metrics (`block='x'`).
All 62 regions enter the node and global metrics below; all 62 are also assigned
to a YEO7 network (`dk62_labels_YEO7.csv`), so the YEO7 block summaries downstream
(05, 07, 08, 09) leave out no region.

### 2.3 Variance normalisation

To make entries comparable across parcels of very different intrinsic
variance, $\mathbf I_\infty$ is $z$-scored by the stationary standard
deviations:

$$
\mathbf I_\infty^{(\mathrm{var})} = \boldsymbol\Delta^{-1/2}\,\mathbf I_\infty\,\boldsymbol\Delta^{-1/2},
\qquad \boldsymbol\Delta = \mathrm{diag}(\mathbf V_\infty).
$$

---

## 3. Node and global metrics

Let $I_{ij}$ denote an entry of $\mathbf I_\infty^{(\mathrm{var})}$ (or the raw
$\mathbf I_\infty$, computed identically) restricted to the $N=62$ x-block, and
$A_{ij}=\tfrac12(I_{ij}-I_{ji})$, $S_{ij}=\tfrac12(I_{ij}+I_{ji})$ its
antisymmetric and symmetric parts.

### 3.1 Node-level metrics

| Metric | Definition |
|---|---|
| $I^{\mathrm{self}}_i$ | $I_{ii}$ |
| $I^{\mathrm{cross}}_i$ | $\sqrt{\dfrac{1}{N-1}\sum_{j\neq i} I_{ij}^2}$ |
| $I^{\mathrm{tot}}_i$ | $\sqrt{\dfrac{(I^{\mathrm{self}}_i)^2 + (N-1)(I^{\mathrm{cross}}_i)^2}{N}}$ |
| $I^{\mathrm{skew}}_i$ | $\sqrt{\dfrac{1}{N-1}\sum_{j\neq i} A_{ij}^2}$ |

### 3.2 Global (RMS) metrics

The same four quantities, computed over the **whole matrix** rather than
per-node, plus the new symmetric-RMS extension:

$$
I_{\mathrm{self}}^{\mathrm{RMS}} = \sqrt{\overline{\mathrm{diag}(I)^2}}
\;,\quad
I_{\mathrm{cross}}^{\mathrm{RMS}} = \sqrt{\overline{I_{ij}^2}}_{\,i\neq j}
\;,\quad
I_{\mathrm{tot}}^{\mathrm{RMS}} = \sqrt{\overline{I_{ij}^2}}_{\,\text{all }i,j}
$$

$$
I_{\mathrm{skew}}^{\mathrm{RMS}} = \sqrt{\overline{A_{ij}^2}}_{\,i\neq j}
\qquad\text{(new)}\qquad
I_{\mathrm{sym}}^{\mathrm{RMS}} = \sqrt{\overline{S_{ij}^2}}_{\,i\neq j}
$$

$I_{\mathrm{sym}}^{\mathrm{RMS}}$ is the extension added for this paper (see
`_compute_global_metrics_from_matrix`, mirroring the existing skew block).

### 3.3 The bounded order parameter $\rho_{\mathrm{brk}}$

$I_{\mathrm{skew}}^{\mathrm{RMS}}$ is exactly the Frobenius-type norm of the
antisymmetric (irreversible) part $\mathbf A$ and $I_{\mathrm{sym}}^{\mathrm{RMS}}$
of the symmetric (reversible/equilibrium-like) off-diagonal part $\mathbf S$.
Their ratio gives a **bounded**, dimensionless irreversibility fraction:

$$
\rho_{\mathrm{brk}} \;=\; \frac{\lVert\mathbf A\rVert}{\lVert\mathbf A\rVert+\lVert\mathbf S\rVert}
\;=\; \frac{I_{\mathrm{skew}}^{\mathrm{RMS}}}{I_{\mathrm{skew}}^{\mathrm{RMS}} + I_{\mathrm{sym}}^{\mathrm{RMS}}}
\;\in[0,1].
$$

$\rho_{\mathrm{brk}}=0$ means the FDT violation is entirely symmetric
(no net probability current, detailed balance survives at the level of
$\mathbf I_\infty$); $\rho_{\mathrm{brk}}=1$ means it is purely antisymmetric
(maximal directionality). It is computed here per subject/condition and is
the quantity plotted as the lead panel in
[`05_IV-FDT_metrics`](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md).

---

## 4. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | NumPy/SciPy + the metrics module (`construct_matrix_A`, `check_Hurwitz_stability`, `compute_all_nodes`, `global_iv_fdt_metrics`); BLAS threads pinned to 1 so the subject loop doesn't oversubscribe cores. |
| 2 | Configuration | Shared values from `fdt.config` (`PROJECT_ROOT`, `FIT_TAU`, `FIT_TAG`), then parcellation, `CEFF_NORMALIZATION`, `FREQS_TAG`, `GCONST`, `TASKS`, `SAVE_MATRIX` (§5). |
| 3 | Load subject parameters | One `.mat` per condition: `f_diff_sub`, `a_sub`, `sigma_sub`, `Ceff_sub`, `subject_id`. |
| 4 | Compute & save | The subject loop described in §2–3, stacked over all subjects and saved per condition. |
| 5 | Summary table | Mean ± SD across subjects of all five global RMS metrics and $\rho_{\mathrm{brk}}$, printed per condition. |

---

## 5. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `NPARCELS` / `PARCELLATION` | `62` / `'dk62'` | DK62 parcellation (62 cortical regions). |
| `CEFF_NORMALIZATION` | `True` (tag `[1]`) | Whether effective connectivity was normalised when the Hopf fit was performed. |
| `FREQS_TAG` | `'subject'` | Subject-level (vs. group-level) intrinsic frequencies. |
| `GCONST` | `1.0` | Global coupling constant $g$. |
| `TAU_LABEL` | `FIT_TAU` (1) | Filename tag selecting which fit is read (`fdt.config`) — no computational role in this notebook. |
| `FIT_TAG` | `nstarts_[10]_loss_[mse_norm]` | Fit generation in the filename (`fdt.config`). |
| `TASKS` | `['W', 'N3']` | Wake first, as the baseline; then N3 sleep. |
| `SAVE_MATRIX` | `True` | Save the full $(N_{\mathrm{sub}},62,62)$ matrices per condition in addition to node/global summaries. |
| `PARAM_DIR` / `RESULTS_DIR` | `Hopf_params_subjects_WakeSleep` / `FDT_Metrics_WakeSleep/Subjects` | Under `PROJECT_ROOT`. |

> **Every downstream notebook re-declares these same tags** in its own
> configuration cell so filenames line up — always check the notebook cell
> directly rather than assuming these defaults. `FIT_TAU` and `FIT_TAG` come from
> `src/fdt/config.py` (override with `FDT_FIT_TAU`, `FDT_FIT_NSTARTS`, `FDT_FIT_LOSS`).

---

## 6. Output schema

One file per condition:
`FDT_Metrics_WakeSleep/Subjects/Ivar_metrics_Subjects_{W,N3}_Ceffnorm_[{tag}]_Tau_[{TAU_LABEL}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_dk62.mat`

| Key | Shape | Contents |
|---|---|---|
| `I_inf_var_matrix_sub` *(if `SAVE_MATRIX`)* | $(N_{\mathrm{sub}}, 62, 62)$ | Variance-normalised IV–FDT matrix per subject |
| `I_inf_matrix_sub` *(if `SAVE_MATRIX`)* | $(N_{\mathrm{sub}}, 62, 62)$ | Raw IV–FDT matrix per subject |
| `I_inf_var_node_{self,cross,tot,skew}_sub` | $(N_{\mathrm{sub}}, 62)$ | Node metrics, variance-normalised |
| `I_inf_node_{self,cross,tot,skew}_sub` | $(N_{\mathrm{sub}}, 62)$ | Node metrics, raw |
| `I_inf_var_global_{self,cross,tot,skew,sym}_RMS_sub` | $(N_{\mathrm{sub}},)$ | Global RMS metrics, variance-normalised |
| `I_inf_global_{self,cross,tot,skew,sym}_RMS_sub` | $(N_{\mathrm{sub}},)$ | Global RMS metrics, raw |
| `subject_id` | $(N_{\mathrm{sub}},)$ | Subject identifiers (position in the time-series file, 0 … $N_{\mathrm{sub}}-1$) |

---

## 7. How to run

```bash
jupyter nbconvert --to notebook --execute 04_compute_metrics.ipynb
```

**Report.** The last cell writes `04_compute_metrics/output/Ceff1_Tau{FIT_TAU}_subject/04_compute_metrics_report.md` (completeness check and global-metric summaries per condition). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

- **Prerequisite:** `Hopf_params_subjects_WakeSleep/` must hold the merged fits for the
  current `FIT_TAU`/`FIT_TAG` (links into
  `00_TS_and_Hopf_parameters_WakeSleep_dk62/2_Ceff_fitting_Python_WakeSleep_dk62/`).
- **Runtime:** seconds (15 subjects × 2 conditions).
- **Consumers:** `05_IV-FDT_metrics`, `07_J_flux` (for its $\mathbf I_\infty^{\mathrm{skew}}$
  comparison) and `09_classification` read `FDT_Metrics_WakeSleep/Subjects/`.

---

## 8. Bibliography

- Ponce-Alvarez, A. & Deco, G. (2024). *The Hopf whole-brain model and its linear approximation.* **Scientific Reports** 14, 2615. https://doi.org/10.1038/s41598-024-53105-0
- Deco, G., Kringelbach, M. L., Jirsa, V. K. & Ritter, P. (2017). *The dynamics of resting fluctuations in the brain: metastability and a dynamical cortical core.* **Scientific Reports** 7, 3095. https://doi.org/10.1038/s41598-017-03073-5
- Monti, J. M., Sanz Perl, Y., Tagliazucchi, E., Kringelbach, M. L. & Deco, G. (2025). *Fluctuation-dissipation theorem and the discovery of distinctive off-equilibrium signatures of brain states.* **Physical Review Research** 7(1).
- **[TODO: Wake/Sleep (W, N3) fMRI dataset reference — authors (year). *Title.* Journal volume, pages. DOI.]**
- Tzourio-Mazoyer, N. et al. (2002). *Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain.* **NeuroImage** 15, 273–289. https://doi.org/10.1006/nimg.2001.0978

---

*Part of the IV–FDT Wake/Sleep notebook set. Next: [`05_IV-FDT_metrics` — Node, global and block IV–FDT metrics](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md).*
