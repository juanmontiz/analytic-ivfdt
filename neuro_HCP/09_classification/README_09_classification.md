# 09_classification.ipynb 

**Confirmation panel: is HCP task identity decodable from a single subject's IV–FDT matrix?**

| | |
|---|---|
| **Input** | Per-condition subject metrics from [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) (`I_inf_var_matrix_sub` only — see §4's caveat on `subject_id`) |
| **Output** | Confusion-matrix PNG + PDF under `09_classification/output/Ceff{CEFF_NORM_TAG}_Tau{TAU_TAG}_{FREQS_TAG}_{var\|raw}/` |
| **Depends on** | `functions_FDT_YEO7_networks.py`, `functions_FDT_block_features.py`, scikit-learn |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Why a single fixed configuration](#2-why-a-single-fixed-configuration)
3. [Feature construction](#3-feature-construction)
   - 3.1 [YEO7 block metrics](#31-yeo7-block-metrics)
   - 3.2 [Canonical feature modes](#32-canonical-feature-modes)
   - 3.3 [Residualisation](#33-residualisation)
4. [Model and evaluation](#4-model-and-evaluation)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Configuration reference](#6-configuration-reference)
7. [How to run](#7-how-to-run)
8. [Bibliography](#8-bibliography)

---

## 1. Overview

This is the slimmed, single-configuration descendant of the much larger
`FDT_subjects_04_task_classification_yeo7_blocks.ipynb`, which originally swept
8 feature modes × 2 residualisation options × 6 models (96 configurations,
leave-one-subject-out cross-validated) purely to *select* a good
configuration. Here that search is done: the notebook fixes the winning
configuration up front and asks one question — does it decode task identity
on **held-out subjects**, rendered as a single $8\times8$ confusion matrix?

---

## 2. Why a single fixed configuration

| Choice | Value |
|---|---|
| **Feature mode** | `cmagdir_skew` |
| **Residualisation** | `subject_mean` |
| **Model** | `Pipeline([StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')])` |
| **Split** | Held-out 80/20 subjects, `random_state=42` |

The LOSO cross-validated grid search in the source notebook was
model-*selection* machinery; once the configuration is fixed there is no need
to re-run it here. The held-out 80/20 split matches the same split the source
notebook's own "inspect the best configuration" cell used for its confusion
matrix, so this notebook's accuracy number is directly comparable.

---

## 3. Feature construction

### 3.1 YEO7 block metrics

Each subject's $62\times62$ variance-normalised IV–FDT matrix
$\mathbf I_\infty^{(\mathrm{var})}$ is reduced to $K=7$ YEO-network blocks via
`compute_rsn_block_metrics_from_indices` (the same numeric-code DK62→YEO7
partition used throughout — see
[`05_IV-FDT_metrics` §4.1](README_05_IV-FDT_metrics.md#41-dk62--yeo7-partition)),
producing three canonical block quantities:

$$
I^{\mathrm{within}}_k = \mathrm{RMS}\bigl(I_{ij}\bigr)_{i\neq j\,\in\,k}
\quad,\quad
I^{\mathrm{mag}}_{ab} = \mathrm{RMS}\bigl(I_{ij}\bigr)_{i\in a,\,j\in b}
\quad,\quad
I^{\mathrm{skew}}_{ab} = \frac{1}{2 n_a n_b}\Bigl(\!\!\sum_{i\in a,j\in b}\!\! I_{ij} - \!\!\sum_{i\in b,j\in a}\!\! I_{ij}\Bigr)
$$

### 3.2 Canonical feature modes

`functions_FDT_block_features.py` reshapes these into fixed-length vectors.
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

`RESIDUALIZE='subject_mean'`: each subject's cross-task mean $62\times62$
matrix is subtracted before feature construction, so the classifier sees
*task-specific deviations from that subject's own baseline* rather than
between-subject differences that happen to correlate with which tasks a
subject was scanned in.

---

## 4. Model and evaluation

A single scikit-learn pipeline,
`StandardScaler → LogisticRegression(max_iter=5000, class_weight='balanced')`,
is fit once on 80% of subjects (all 8 tasks) and evaluated on the held-out
20% (`train_test_split`, `random_state=42`, split "by subject" so no subject
appears in both sets). Two confusion matrices are rendered: raw counts and
row-normalised percentages, both against chance level $1/8=12.5\%$.

**Correction (2026-09-03) — what "by subject" actually means.** The
notebook does not read the `subject_id` field `04_compute_metrics` saves;
the per-subject group ID used for the split is synthesized as
`subject_ids = np.arange(n_subjects)` — i.e. each task's row position within
its own array, not a real cross-task subject identifier. The
subject-disjoint split is therefore only correct if subject ordering is
identical across all 8 tasks' `.mat` files — nothing in the code asserts
this (only shape/YEO7-count asserts exist); it is an unverified assumption,
not a checked guarantee. This predates the 2026-09-03 reorg (already present
in the notebook's own intro markdown cell) — documented here rather than
silently fixed, since fixing it would mean adding a real cross-task ordering
check, out of scope for a documentation pass.

---

## 5. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1–2 | Imports / plot style | scikit-learn pipeline pieces + YEO7/block-feature helpers. |
| 3 | Configuration | Filename tags matching `04_compute_metrics`; fixed `FEATURE_MODE`/`RESIDUALIZE` (§2). |
| 4 | Load metrics | `I_inf_var_matrix_sub` for all 8 tasks. |
| 5 | YEO7 partition | Same numeric-code partition as `05_IV-FDT_metrics`/`08_influence_susceptibility`. |
| 6 | Feature construction | Builds one row per (task, subject) pair — §3. |
| 7 | Split & model | Held-out 80/20 fit + predict. |
| 8 | Confusion matrix | Raw + percentage figures, held-out accuracy printed. |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORM_TAG` / `TAU_TAG` / `FREQS_TAG` | `1` / `2` / `'subject'` | Must match `04_compute_metrics`'s filenames. |
| `VAR_NORM` | `True` | Uses $I_\infty^{(\mathrm{var})}$ rather than raw $I_\infty$. |
| `FEATURE_MODE` | `'cmagdir_skew'` | Fixed — see §3.2; asserted to be a member of `CANONICAL_MODES`. |
| `RESIDUALIZE` | `'subject_mean'` | Fixed — see §3.3. |
| `FDT_MAX_SUBJECTS` (env var) | unset (`None`, no-op) | Smoke-test knob, undocumented until this fix. When set, truncates the subject loop and redirects both `METRICS_DIR` and `OUT_DIR` to `_smoke_{N}` subdirectories — off by default, so it doesn't affect normal runs, but a reader wouldn't otherwise know it exists or that it changes output paths. |

---

## 7. How to run

```bash
jupyter nbconvert --to notebook --execute 09_classification.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/09_classification_report.md` (accuracy, per-class recall/precision, confusion matrix, figures), after saving `classification_results.npz`. `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) must have
been run first (needs `I_inf_var_matrix_sub` for all 8 tasks — set
`SAVE_MATRIX=True` there).

---

## 8. Bibliography

- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Barch, D. M. et al. (2013). *Function in the human connectome: task-fMRI and individual differences in behavior.* **NeuroImage** 80, 169–189.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* **Journal of Machine Learning Research** 12, 2825–2830.

---

*Part of the [IV–FDT HCP notebook set](../README.md). Previous: [`08_influence_susceptibility` — Influence & susceptibility](../08_influence_susceptibility/README_08_influence_susceptibility.md). Last of the curated numbered notebooks — the pipeline continues in `11_complementary_nonequilibrium_metrics/` (see the top-level `README.md`).*
