# 09_classification.ipynb

**Confirmation panel: can wake (W) and N3 sleep be told apart from a single subject's IV–FDT matrix?** Adapted from the HCP version of this stage (`../../neuro_HCP/09_classification/`), which decodes 8 HCP conditions.

| | |
|---|---|
| **Input** | Per-condition subject metrics from [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) (`I_inf_var_matrix_sub`), `FDT_Metrics_WakeSleep/Subjects/` |
| **Output** | Two confusion-matrix figures (counts, % of true class), PNG + PDF, under `09_classification/output/Ceff{CEFF_NORM_TAG}_Tau{TAU_TAG}_{FREQS_TAG}_{var\|raw}/`; printed CV accuracy and permutation p-value |
| **Depends on** | `fdt.yeo7`, `fdt.block_features`, scikit-learn, `dk62_labels_YEO7.csv` |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Fixed configuration](#2-fixed-configuration)
3. [Feature construction](#3-feature-construction)
4. [Model and evaluation](#4-model-and-evaluation)
5. [Results](#5-results)
6. [Notebook walkthrough](#6-notebook-walkthrough)
7. [Configuration reference](#7-configuration-reference)
8. [How to run](#8-how-to-run)
9. [Bibliography](#9-bibliography)

---

## 1. Overview

One question: does a fixed classifier, trained on IV–FDT block features, decode the
condition (W vs N3) of subjects it was not trained on? 15 subjects per condition,
62 dk62 regions, a $2\times2$ confusion matrix, a cross-validated accuracy and a
permutation p-value against chance (0.5).

---

## 2. Fixed configuration

| Choice | Value |
|---|---|
| **Feature mode** | `cmagdir_skew` |
| **Residualisation** | none (`RESIDUALIZE = 'none'`) |
| **Model** | `Pipeline([StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')])` |
| **Evaluation** | stratified 5-fold CV × 20 repeats + 1000-permutation test |

The configuration (feature mode and model) was selected on the HCP data, not on
W/N3, so the W/N3 accuracy carries no selection bias from choosing a model on the
same data it is evaluated on.

---

## 3. Feature construction

### 3.1 YEO7 block metrics

Each subject's $62\times62$ variance-normalised IV–FDT matrix
$\mathbf I_\infty^{(\mathrm{var})}$ is reduced to $K=7$ YEO-network blocks via
`compute_rsn_block_metrics_from_indices`, using the DK62 → YEO7 partition of
[`05_IV-FDT_metrics` §4.1](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md#41-dk62--yeo7-partition)
(all 62 cortical regions are assigned to a Yeo network):

$$
I^{\mathrm{within}}_k = \mathrm{RMS}\bigl(I_{ij}\bigr)_{i\neq j\,\in\,k}
\quad,\quad
I^{\mathrm{mag}}_{ab} = \mathrm{RMS}\bigl(I_{ij}\bigr)_{i\in a,\,j\in b}
\quad,\quad
I^{\mathrm{skew}}_{ab} = \frac{1}{2 n_a n_b}\Bigl(\!\!\sum_{i\in a,j\in b}\!\! I_{ij} - \!\!\sum_{i\in b,j\in a}\!\! I_{ij}\Bigr)
$$

### 3.2 Canonical feature modes

`fdt.block_features` reshapes these into fixed-length vectors.
Five canonical modes exist; this notebook fixes `cmagdir_skew`:

| Mode | Feature vector | Length |
|---|---|---|
| `cmag_dir` | $I^{\mathrm{within}}$ ($K$) + $I^{\mathrm{mag}}$ off-diagonal, both orderings | $K + K(K-1)$ |
| `cmag_sym` | $I^{\mathrm{within}}$ ($K$) + symmetrised $I^{\mathrm{mag}}$ upper-triangle | $K + \binom{K}{2}$ |
| `cskew` | $I^{\mathrm{skew}}$ strict upper-triangle *(== baseline "anti" feature)* | $\binom{K}{2}$ |
| **`cmagdir_skew`** *(used here)* | `cmag_dir` $\oplus$ `cskew` | $K + K(K-1) + \binom{K}{2}$ |
| `cmagsym_skew` | `cmag_sym` $\oplus$ `cskew` | $K + 2\binom{K}{2}$ |

With $K=7$: `cmagdir_skew` has $7 + 42 + 21 = 70$ features per subject/condition
— combining the **magnitude** of directed network interaction with the
**directional (antisymmetric) skew** in one vector.

### 3.3 Residualisation

None. The HCP version subtracts each subject's mean matrix over tasks, so the
classifier sees condition-specific deviations from that subject's own baseline.
That requires the same person in every condition. Here the W and N3 files excluded
different subjects (`removed_subjects`: W `[4 10 13]`, N3 `[3 8 11]`), so subject
$k$ in W need not be subject $k$ in N3: the subtraction would mix two people's
matrices, and it would also pass test-fold information into training. Feature
scaling is done by the `StandardScaler` inside the pipeline, fitted on each
training fold only.

---

## 4. Model and evaluation

With 15 + 15 samples a single held-out split is too small (an 80/20 split tests 6
samples, so accuracy moves in steps of 1/6). Instead:

- **Repeated stratified CV:** 5 folds (6 test samples each, 3 per class), repeated
  20 times with different shuffles — 100 fits. Reported: mean ± SD accuracy over
  the 100 folds, and the confusion matrix summed over all folds (each sample
  predicted 20 times).
- **Permutation test:** `permutation_test_score` refits the same pipeline under a
  stratified 5-fold CV on 1000 label permutations; the p-value is the fraction of
  permutations with accuracy at least the observed one (smallest possible
  $1/1001$).

Samples are treated as independent: the W and N3 subjects are not paired, so
there is no subject grouping to respect across conditions.

---

## 5. Results

Generated by code at the end of the notebook: results saved to
`output/Ceff1_Tau{N}_subject_var/classification_results.npz`, and `make_report.py`
writes `09_classification_report.md` next to it — CV accuracy (mean, SD, per-fold
range), the permutation test, the confusion matrix (counts summed over folds and
row-normalised), and the figures. This file describes the method only.

---

## 6. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1–2 | Imports / plot style | scikit-learn pipeline, CV and permutation pieces + YEO7/block-feature helpers. |
| 3 | Configuration | Filename tags matching `04_compute_metrics`; fixed `FEATURE_MODE`/`RESIDUALIZE`; `N_FOLDS`, `N_REPEATS`, `N_PERM_CLF`, `CV_SEED`. |
| 4 | Load metrics | `I_inf_var_matrix_sub` for W and N3. |
| 5 | YEO7 partition | Same numeric-code partition as `05_IV-FDT_metrics`; checks the blocks do not overlap (62 of 62 regions). |
| 6 | Feature construction | One row per (condition, subject) pair — §3. |
| 7 | CV, permutation test & model | §4: repeated stratified CV, summed confusion matrix, permutation p-value. |
| 8 | Confusion matrix | Counts and % of true class (colour scale fixed at 0–1). |

---

## 7. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORM_TAG` / `TAU_TAG` / `FREQS_TAG` | `1` / `FIT_TAU` (1) / `'subject'` | Must match `04_compute_metrics`'s filenames. |
| `NPARCELS` / `PARCELLATION` | `62` / `'dk62'` | Must match `04_compute_metrics`. |
| `TASKS` | `['W', 'N3']` | Conditions. |
| `VAR_NORM` | `True` | Uses $I_\infty^{(\mathrm{var})}$ rather than raw $I_\infty$. |
| `FEATURE_MODE` | `'cmagdir_skew'` | Fixed — see §3.2; asserted to be a member of `CANONICAL_MODES`. |
| `RESIDUALIZE` | `'none'` | Fixed — see §3.3. |
| `N_FOLDS` / `N_REPEATS` | `5` / `20` | Repeated stratified CV (§4). |
| `N_PERM_CLF` | `1000` | Label permutations for the p-value. |
| `CV_SEED` | `42` | Seed for the CV shuffles and the permutations. |
| `FDT_MAX_SUBJECTS` (env var) | unset (`None`, no-op) | Smoke-test knob: when set, redirects `METRICS_DIR` and `OUT_DIR` to `_smoke_{N}` subdirectories. |

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute 09_classification.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/09_classification_report.md`, after saving `classification_results.npz` (see §5). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) run first
with `SAVE_MATRIX=True` (needs `I_inf_var_matrix_sub` for W and N3). Runtime about
30 s, dominated by the 1000-permutation test.

---

## 9. Bibliography

- **[TODO: Wake/Sleep (W, N3) fMRI dataset reference — authors (year). *Title.* Journal volume, pages. DOI.]**
- Tzourio-Mazoyer, N. et al. (2002). *Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain.* **NeuroImage** 15, 273–289. https://doi.org/10.1006/nimg.2001.0978
- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Ojala, M. & Garriga, G. C. (2010). *Permutation tests for studying classifier performance.* **Journal of Machine Learning Research** 11, 1833–1863.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* **Journal of Machine Learning Research** 12, 2825–2830.

---

*Part of the IV–FDT Wake/Sleep notebook set. Previous: [`08_influence_susceptibility` — Influence & susceptibility](../08_influence_susceptibility/README_08_influence_susceptibility.md).*
