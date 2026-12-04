# 07_J_flux.ipynb

**Directed nonequilibrium flux between YEO7 networks using $\tilde{\mathbf{J}}_{ss}$, the z-scored stationary probability current — the manuscript's replacement for $\mathbf{I}_\infty^{\mathrm{skew}}$ as the directional observable.**

| | |
|---|---|
| **Role** | Main directional-flux figure source (replaces $\mathbf{I}_\infty^{\mathrm{skew}}$ in Fig. 3 and the archived `noneq_flux` notebook's chord diagrams) |
| **Input** | Subject-level Hopf parameters (`Hopf_params_subjects_dk62/`, recomputed here — $\tilde{\mathbf{J}}_{ss}$ is not in any saved metrics file); saved $\mathbf{I}_\infty^{(\mathrm{var})}$ metrics (`FDT_Metrics_HCP/Subjects/`) used only for the sign-flip comparison, no new fitting |
| **Output** | PNG + PDF under `07_J_flux/output/` |
| **Depends on** | `functions_FDT_IVFDT_analytic_asymptotic_metrics_v4.py` (`construct_matrix_A`, `check_Hurwitz_stability`, `solve_Vinf_from_Lyapunov`, `compute_rsn_block_metrics_from_indices`, `sign_flip_block_permutation_test`), `functions_FDT_YEO7_networks.py`, `functions_FDT_perturbability_plots_v1.py` (`plot_network_flux_chord`) |

**See also:** [`README_07a_J_flux_parcel_consistency.md`](../07a_J_flux_parcel_consistency/README_07a_J_flux_parcel_consistency.md)
— a one-off, self-contained robustness audit of this notebook's Yeo7
block-level significance, repeating the same sign-flip permutation test at
the raw 62-parcel level (1891 pairs, BH-FDR corrected). Split out of this
notebook on 2026-09-04 because it is slow (~1h) and run-once, not part of
the core figure pipeline.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Why $\tilde{\mathbf{J}}_{ss}$, not $\mathbf{I}_\infty^{\mathrm{skew}}$](#2-why-tildemathbfj_ss-not-mathbfi_inftymathrmskew)
3. [Computation](#3-computation)
4. [YEO7 reduction + significance](#4-yeo7-reduction--significance)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Configuration reference](#6-configuration-reference)
7. [Results (2026-09-02, full 968-subject run)](#7-results-2026-09-02-full-968-subject-run)
8. [Reading the figures](#8-reading-the-figures)
9. [How to run](#9-how-to-run)
10. [Self-contained by design](#10-self-contained-by-design)
11. [Bibliography](#11-bibliography)

---

## 1. Overview

The manuscript's Fig. 3 directional panel and the archived `noneq_flux`
notebook's chord diagrams used $\mathbf{I}_\infty^{\mathrm{skew}}$ (the antisymmetric
part of the IV-FDT integral) as a stand-in for the direction of net
nonequilibrium probability flux. It isn't one: $\mathbf{I}_\infty$ involves a
$\boldsymbol{\Gamma}^{-1}$ pre-multiplication (see `I_inf_var_matrix`), so its
antisymmetric part is a frame-distorted quantity, not a coordinate-covariant
flux. The physically correct object is the stationary probability current
$\mathbf{J}_{ss} = \tfrac12(\boldsymbol{\Gamma}\boldsymbol{\mathcal{V}}_\infty
- \boldsymbol{\mathcal{V}}_\infty\boldsymbol{\Gamma}^\top)$, and
$\tilde{\mathbf{J}}_{ss} = \mathbf{S}^{-1}\mathbf{J}_{ss}\mathbf{S}^{-1}$
($\mathbf{S}=\mathrm{Diag}(\mathbf{V}_{xx})^{1/2}$) is its z-scored analogue —
directly comparable in scale to $\mathbf{I}_\infty^{\mathrm{skew}}$ but
built from the correct object. The full derivation, the decision to replace
$\mathbf{I}_\infty^{\mathrm{skew}}$ in the main text, and a REST1-only
numerical prototype were worked out in internal notes (not included); this
notebook is that plan's implementation, extended from the REST1-only
prototype to all 8 HCP conditions with
publication-ready figures.

---

## 2. Why $\tilde{\mathbf{J}}_{ss}$, not $\mathbf{I}_\infty^{\mathrm{skew}}$

The two observables are not interchangeable approximations of the same
direction. The notebook measures how often they disagree in sign, at two
levels (§9 of the notebook, reported in the generated report):

- **Parcel level:** per subject, the fraction of off-diagonal entries where
  $\tilde{\mathbf{J}}_{ss}$ and $\mathbf{I}_\infty^{\mathrm{skew}}$ have
  opposite signs.
- **Block level (YEO7, per-subject-first median):** the number of network
  pairs whose cohort medians have opposite signs.

A systematic disagreement is expected from the geometric distortion from the
$\boldsymbol{\Gamma}^{-1}$ pre-multiplication in $\mathbf{I}_\infty$, not
estimation noise. $\mathbf{I}_\infty^{\mathrm{skew}}$
is retained as the *amplitude* of directional FDT violation (it is not being
deprecated, only replaced as the *direction* indicator).

---

## 3. Computation

Per subject, per condition:

1. Build the full $2N\times2N$ drift matrix
   $\boldsymbol{\Gamma}=-\mathbf{A}$ via `construct_matrix_A` (identical
   convention to `04_compute_metrics`: $g=1.0$, $\mathbf{A}_{xx}=\mathrm{Diag}(\mathbf{a}-g\mathbf{S})+g\mathbf{C}$,
   $S_i=\sum_j C_{ij}$) and noise covariance
   $\mathbf{Q}=\mathrm{Diag}(\sigma_1^2,\ldots,\sigma_N^2,\sigma_1^2,\ldots,\sigma_N^2)$.
2. Solve the Lyapunov equation for the full stationary covariance
   $\boldsymbol{\mathcal{V}}_\infty$ (`solve_Vinf_from_Lyapunov`); reject the
   subject if $\boldsymbol{\Gamma}$ is not Hurwitz-stable
   (`check_Hurwitz_stability`, same gate as `04_compute_metrics`'s `compute_all_nodes`).
3. Form the full antisymmetric current
   $\mathbf{J}_{ss}=\tfrac12(\boldsymbol{\Gamma}\boldsymbol{\mathcal{V}}_\infty-\boldsymbol{\mathcal{V}}_\infty\boldsymbol{\Gamma}^\top)$
   and extract its x-block $\mathbf{J}_{xx}$.
4. Normalize: $\mathbf{S}=\mathrm{Diag}(\mathbf{V}_{xx})^{1/2}$,
   $\tilde{\mathbf{J}}_{ss}=\mathbf{S}^{-1}\mathbf{J}_{xx}\mathbf{S}^{-1}$.

**Why the full $2N\times2N$ computation, not the x-block alone?** The
x-block of $\mathbf{J}_{ss}$ is *not* $\tfrac12(\boldsymbol{\Gamma}_{xx}\mathbf{V}_{xx}-\mathbf{V}_{xx}\boldsymbol{\Gamma}_{xx}^\top)$
— the y-quadratures couple into the x-block current through
$\boldsymbol{\Gamma}_{xy}$ and $\boldsymbol{\mathcal{V}}_{xy}$ cross-block
terms, so skipping the full solve would silently compute the wrong
quantity.

All 968/968 subjects were Hurwitz-stable in every one of the 8 conditions in
the run this README documents (§7) — the stability gate exists for
correctness, not because failures are expected at this operating point.

---

## 4. YEO7 reduction + significance

Same per-subject-first method as `05_IV-FDT_metrics` (formerly its Panel B, removed 2026-09-03) and the archived `noneq_flux`: the $7\times7$
block matrix is computed on each subject's own $62\times62$
$\tilde{\mathbf{J}}_{ss}$ (`compute_rsn_block_metrics_from_indices`, reusing
its `I_skew` field — for an antisymmetric input this reduces to the plain
block mean, since $\sum_{A\to B} - \sum_{B\to A} = 2\sum_{A\to B}$) *before*
any cross-subject aggregation. Aggregation across subjects uses the median,
with a sign-flip permutation test per edge
(`sign_flip_block_permutation_test`, $10^4$ permutations, same null as
the same pipeline: each subject's sign flipped independently with $p=0.5$,
two-sided $p$-value against the resulting null distribution of the median).
The $\mathbf{I}_\infty^{\mathrm{skew}}$ comparison side uses the same
reduction on the saved $0.5(\mathbf{I}_\infty^{(\mathrm{var})}-\mathbf{I}_\infty^{(\mathrm{var})\top})$
matrix — no new fitting needed for that half.

---

## 5. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | Analytic-metrics + YEO7 + chord-plot helpers only. |
| 2 | Plot style | `apply_plot_config('paper')`. |
| 3 | Configuration | File-name tags (must match `04_compute_metrics`); `VAR_NORM`/`_metric_prefix`/`_out_suffix`/`_I_label` (§6); `N_PERM`, `RANDOM_STATE`, `SIG_ALPHA`. |
| 4 | Load data | Hopf parameters (all 8 tasks) + saved $\mathbf{I}_\infty^{(\mathrm{var})}$ metrics (existence check only at this stage). |
| 5 | YEO7 setup | DK62 → YEO7 partition, identical to `05_IV-FDT_metrics`. |
| 6 | Compute | Per-subject $\tilde{\mathbf{J}}_{ss}$ (§3) + per-subject YEO7 block reduction for both $\tilde{\mathbf{J}}_{ss}$ and $\mathbf{I}_\infty^{\mathrm{skew}}$ (§4), median + permutation test. |
| 7 | Heatmaps | $7\times7$ shared-colour-scale grid, all 8 conditions, subject median $\tilde{\mathbf{J}}_{ss}$. |
| 8 | Chord/flow diagrams | One 8-panel grid + 8 per-task figures, edges masked by significance ($p<$ `SIG_ALPHA`). |
| 9 | Sign-flip comparison | Side-by-side $\tilde{\mathbf{J}}_{ss}$ vs $\mathbf{I}_\infty^{\mathrm{skew}}$ heatmap per task, green boxes on disagreeing cells; parcel- and block-level flip-fraction statistics printed per task. |
| 10 | Read-out | Top significant network pairs per task, ranked by $|$median$|$ (median, $p$-value, significant-pair count). |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORM_TAG` | `1` | Must match `04_compute_metrics`'s `.mat` filenames. |
| `TAU_TAG` | `2` | Must match `04_compute_metrics`. |
| `FREQS_TAG` | `'subject'` | Must match `04_compute_metrics`. |
| `GCONST` | `1.0` | Global coupling, matches `04_compute_metrics`'s `GCONST`. |
| `VAR_NORM` | `True` | Same criterion as `05_IV-FDT_metrics`: `True` → the $\mathbf{I}_\infty^{\mathrm{skew}}$ comparison side loads $\mathbf{I}_\infty^{(\mathrm{var})}$ (variance-normalized); `False` → raw $\mathbf{I}_\infty$. Does **not** affect $\tilde{\mathbf{J}}_{ss}$ itself, which is always z-scored by construction (§1). Drives `_metric_prefix`, `_out_suffix` (output-directory suffix), and the `_ISKEW_LABEL` figure caption. |
| `N_PERM` | `10_000` | Sign-flip permutations per edge. |
| `RANDOM_STATE` | `0` | Permutation-test seed (reproducible $p$-values). |
| `SIG_ALPHA` | `0.05` | Significance level for the read-out (Section 10); not used by the chord plots. |

Output directory: `07_J_flux/output/Ceff<CEFF_NORM_TAG>_Tau<TAU_TAG>_<FREQS_TAG>_<var|raw>/`.

---

## 7. Results

Generated by code at the end of the notebook: the results are saved to
`output/Ceff1_Tau{N}_subject_var/J_flux_results.npz`, and `make_report.py` writes
`07_J_flux_report.md` next to it — per task: stable subjects, significant pairs,
parcel- and block-level sign flips against $\mathbf{I}_\infty^{\mathrm{skew}}$,
the top significant pairs, every pair's median and $p$, and the figures. Each of
the 21 network pairs is counted once (the ordered pair $A\to B$ and its mirror
carry the same test). This file describes the method only.

---

## 8. Reading the figures

- **Heatmap grid** (`IVFDT_HCP_J_flux_heatmap_all_tasks.{png,pdf}`) — $7\times7$
  $\tilde{\mathbf{J}}_{ss}$, one panel per condition, shared symmetric colour
  scale; positive = row network is the net driver of the column network.
- **Chord grid / per-task** (`IVFDT_HCP_J_flux_chord_median_all_tasks.{png,pdf}`,
  `IVFDT_HCP_J_flux_chord_{TASK}.{png,pdf}`) — arrow direction = driver →
  driven; same matrices as the heatmaps, no significance mask; edges below
  `MIN_PERCENT` % of the panel max are hidden.
- **Sign-flip comparison** (`IVFDT_HCP_J_flux_vs_Iskew_signflip_{TASK}.{png,pdf}`)
  — $\tilde{\mathbf{J}}_{ss}$ (left) vs $\mathbf{I}_\infty^{\mathrm{skew}}$
  (right), grey hatching = sign disagreement.
- **Read-out** — printed top significant pairs per task; the same table is in
  the generated report (§7).

---

## 9. How to run

```bash
jupyter nbconvert --to notebook --execute --output 07_J_flux.ipynb 07_J_flux.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/07_J_flux_report.md`, after saving `J_flux_results.npz` (see §7). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** `Hopf_params_subjects_dk62/*.mat` for all 8 tasks (same
files `04_compute_metrics`/`08_influence_susceptibility` read), plus `04_compute_metrics`'s saved
`FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_*.mat` (only needed for the
$\mathbf{I}_\infty^{\mathrm{skew}}$ comparison, §4/§9 of the notebook). Full
968-subject run over 8 conditions takes a few minutes (per-subject Lyapunov
solve $\approx 0.1$ s; no smoke knob is included, unlike this notebook's
self-contained siblings, since a full run is already fast).

---

## 10. Self-contained by design

Unlike the archived `noneq_flux` notebook (which was rewritten 2026-07-31
specifically to recompute `05_IV-FDT_metrics`'s then-current Panel B method
in place and guarantee identical numbers — see
its retired README), this notebook does **not**
cross-reference another notebook's saved intermediate numbers or attempt to
keep its figures numerically pinned to another notebook's output. It reads
raw Hopf parameters and the same `Ivar_metrics_Subjects_*.mat` files
`05_IV-FDT_metrics`/`09_classification` read, but computes $\tilde{\mathbf{J}}_{ss}$ entirely on its
own and can be run, read, and understood in isolation. This is a deliberate
project convention as of 2026-09-02: each notebook stays self-contained,
with no cross-notebook consistency machinery.

---

## 11. Bibliography

- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Gilson, M. et al. (2016). *Estimation of Directed Effective Connectivity from fMRI Functional Connectivity Hints at Asymmetries of Cortical Connectome.* **PLOS Computational Biology** 12(3), e1004762.
- Gilson, M. et al. (2023). *Entropy production of a linear stochastic system, and its application to whole-brain analysis.* **Physical Review E** (Onsager matrix / $\mathbf{Q}^{\mathrm{irr}}$ construction).
- Cugliandolo, L. F. et al. (1997). *Off-equilibrium dynamics and aging in unfrustrated systems.* **Physical Review Letters** (FDT violation and irreversible probability currents).

---

*Part of the [IV–FDT HCP notebook set](../README.md). Previous: [`05_IV-FDT_metrics` — Node, global and block IV–FDT metrics](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md). Next: [`08_influence_susceptibility` — Influence & susceptibility](../08_influence_susceptibility/README_08_influence_susceptibility.md)
