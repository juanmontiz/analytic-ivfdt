# 07_J_flux.ipynb

**Directed nonequilibrium flux between YEO7 networks in wake (W) and N3 sleep, using $\tilde{\mathbf{J}}_{ss}$, the z-scored stationary probability current — the directional observable (in place of $\mathbf{I}_\infty^{\mathrm{skew}}$).** Adapted from the HCP version of this stage (`../../neuro_HCP/07_J_flux/`).

| | |
|---|---|
| **Role** | Directional-flux figures for W and N3 |
| **Input** | Subject-level Hopf parameters (`Hopf_params_subjects_WakeSleep/`, recomputed here — $\tilde{\mathbf{J}}_{ss}$ is not in any saved metrics file); saved $\mathbf{I}_\infty^{(\mathrm{var})}$ metrics (`FDT_Metrics_WakeSleep/Subjects/`) used only for the sign-flip comparison, no new fitting |
| **Output** | PNG + PDF under `07_J_flux/output/` |
		| **Depends on** | `fdt.ivfdt_metrics` (`construct_matrix_A`, `check_Hurwitz_stability`, `solve_Vinf_from_Lyapunov`, `compute_rsn_block_metrics_from_indices`, `sign_flip_block_permutation_test`), `fdt.yeo7`, `fdt.perturbability_plots` (`plot_network_flux_chord`), `dk62_labels_YEO7.csv` |

**See also:** [`README_07a_J_flux_parcel_consistency.md`](../07a_J_flux_parcel_consistency/README_07a_J_flux_parcel_consistency.md)
— a one-off, self-contained robustness audit of this notebook's Yeo7
block-level significance, repeating the same sign-flip permutation test at
the region level (all region pairs, BH-FDR corrected). Kept separate because
it is a run-once check, not part of the core figure pipeline.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Why $\tilde{\mathbf{J}}_{ss}$, not $\mathbf{I}_\infty^{\mathrm{skew}}$](#2-why-tildemathbfj_ss-not-mathbfi_inftymathrmskew)
3. [Computation](#3-computation)
4. [YEO7 reduction + significance](#4-yeo7-reduction--significance)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Configuration reference](#6-configuration-reference)
7. [Results](#7-results)
8. [Reading the figures](#8-reading-the-figures)
9. [How to run](#9-how-to-run)
10. [Self-contained by design](#10-self-contained-by-design)
11. [Bibliography](#11-bibliography)

---

## 1. Overview

$\mathbf{I}_\infty^{\mathrm{skew}}$ (the antisymmetric part of the IV-FDT
integral) is not the direction of net nonequilibrium probability flux:
$\mathbf{I}_\infty$ involves a $\boldsymbol{\Gamma}^{-1}$ pre-multiplication
(see `I_inf_var_matrix`), so its antisymmetric part is a frame-distorted
quantity, not a coordinate-covariant flux. The physically correct object is the
stationary probability current
$\mathbf{J}_{ss} = \tfrac12(\boldsymbol{\Gamma}\boldsymbol{\mathcal{V}}_\infty
- \boldsymbol{\mathcal{V}}_\infty\boldsymbol{\Gamma}^\top)$, and
$\tilde{\mathbf{J}}_{ss} = \mathbf{S}^{-1}\mathbf{J}_{ss}\mathbf{S}^{-1}$
($\mathbf{S}=\mathrm{Diag}(\mathbf{V}_{xx})^{1/2}$) is its z-scored analogue —
directly comparable in scale to $\mathbf{I}_\infty^{\mathrm{skew}}$ but built
from the correct object. This notebook computes it for every subject of W and N3
(15 subjects each, 62 dk62 regions), reduces it to the 7 YEO networks (all 62
cortical regions are assigned to a Yeo network), tests each
network-pair edge within each condition, and compares it with
$\mathbf{I}_\infty^{\mathrm{skew}}$.

---

## 2. Why $\tilde{\mathbf{J}}_{ss}$, not $\mathbf{I}_\infty^{\mathrm{skew}}$

The two observables are not interchangeable approximations of the same
direction. The notebook measures how often they disagree in sign, per subject
at parcel level and on the cohort medians at block level (§9 of the notebook;
numbers in the generated report, §7).

This is the systematic geometric distortion from the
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

The stability gate exists for correctness; the notebook reports how many
subjects pass it in each condition.

---

## 4. YEO7 reduction + significance

Same per-subject-first method as `05_IV-FDT_metrics`: the $7\times7$
block matrix is computed on each subject's own $62\times62$
$\tilde{\mathbf{J}}_{ss}$ (`compute_rsn_block_metrics_from_indices`, reusing
its `I_skew` field — for an antisymmetric input this reduces to the plain
block mean, since $\sum_{A\to B} - \sum_{B\to A} = 2\sum_{A\to B}$) *before*
any cross-subject aggregation. Aggregation across subjects uses the median,
with a sign-flip permutation test per edge
(`sign_flip_block_permutation_test`, $10^4$ permutations, same null as
the same pipeline: each subject's sign flipped independently with $p=0.5$,
two-sided $p$-value against the resulting null distribution of the median).
The test is *within* a condition (is this edge's median different from zero?),
not between conditions. Its $p$-values have a floor near $2/2^{8}\approx0.008$:
the statistic is the median of 15 sign-flipped values, which only reaches the
observed size when the ~8 values around the median flip together (exact
enumeration of the $2^{15}$ sign patterns); the Monte Carlo estimates scatter
around it. The W and N3 files do not hold the same
subjects in the same order (see `05_IV-FDT_metrics`), so no subject-paired
W-vs-N3 test is made.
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
| 4 | Load data | Hopf parameters (W, N3) + saved $\mathbf{I}_\infty^{(\mathrm{var})}$ metrics (existence check only at this stage). |
| 5 | YEO7 setup | dk62 → YEO7 partition (62 of 62 regions), identical to `05_IV-FDT_metrics`. |
| 6 | Compute | Per-subject $\tilde{\mathbf{J}}_{ss}$ (§3) + per-subject YEO7 block reduction for both $\tilde{\mathbf{J}}_{ss}$ and $\mathbf{I}_\infty^{\mathrm{skew}}$ (§4), median + permutation test. |
| 7 | Heatmaps | $7\times7$ shared-colour-scale grid, W and N3, subject median $\tilde{\mathbf{J}}_{ss}$. |
| 8 | Chord/flow diagrams | One grid with both conditions + one figure per condition, edges masked by significance ($p<$ `SIG_ALPHA`). |
| 9 | Sign-flip comparison | Side-by-side $\tilde{\mathbf{J}}_{ss}$ vs $\mathbf{I}_\infty^{\mathrm{skew}}$ heatmap per condition, gray hatching on disagreeing cells; parcel- and block-level flip-fraction statistics printed per condition. |
| 10 | Read-out | Top-5 significant network pairs per condition, ranked by $|$median$|$ (median, $p$-value, significant-pair count; each of the 21 pairs counted once). |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORM_TAG` | `1` | Must match `04_compute_metrics`'s `.mat` filenames. |
| `TAU_TAG` | `FIT_TAU` (1) | From `fdt.config`; must match `04_compute_metrics`. |
| `FREQS_TAG` | `'subject'` | Must match `04_compute_metrics`. |
| `GCONST` | `1.0` | Global coupling, matches `04_compute_metrics`'s `GCONST`. |
| `TASKS` | `['W', 'N3']` | Conditions, W first. |
| `NPARCELS` / `PARCELLATION` | `62` / `'dk62'` | Must match `04_compute_metrics`. |
| `VAR_NORM` | `True` | Same criterion as `05_IV-FDT_metrics`: `True` → the $\mathbf{I}_\infty^{\mathrm{skew}}$ comparison side loads $\mathbf{I}_\infty^{(\mathrm{var})}$ (variance-normalized); `False` → raw $\mathbf{I}_\infty$. Does **not** affect $\tilde{\mathbf{J}}_{ss}$ itself, which is always z-scored by construction (§1). Drives `_metric_prefix`, `_out_suffix` (output-directory suffix), and the `_ISKEW_LABEL` figure caption. |
| `N_PERM` | `10_000` | Sign-flip permutations per edge. |
| `RANDOM_STATE` | `0` | Permutation-test seed (reproducible $p$-values). |
| `SIG_ALPHA` | `0.05` | Significance level for the read-out (Section 10); not used by the chord plots. |

Output directory: `07_J_flux/output/Ceff<CEFF_NORM_TAG>_Tau<TAU_TAG>_<FREQS_TAG>_<var|raw>/`.

---

## 7. Results

Generated by code at the end of the notebook: the results are saved to
`output/Ceff1_Tau{N}_subject_var/J_flux_results.npz`, and `make_report.py` writes
`07_J_flux_report.md` next to it — per condition: stable subjects, significant
pairs, parcel- and block-level sign flips against $\mathbf{I}_\infty^{\mathrm{skew}}$,
the top significant pairs, every pair's median and $p$, and the figures. Each of
the 21 network pairs is counted once. This file describes the method only.

---

## 8. Reading the figures

- **Heatmap grid** (`IVFDT_WakeSleep_J_flux_heatmap_all_tasks.{png,pdf}`; `…_ownscale` with one scale per panel) — $7\times7$
  $\tilde{\mathbf{J}}_{ss}$, one panel per condition, shared symmetric colour
  scale; positive = row network is the net driver of the column network.
- **Chord grid / per condition** (`IVFDT_WakeSleep_J_flux_chord_median_all_tasks.{png,pdf}`,
  `IVFDT_WakeSleep_J_flux_chord_{COND}.{png,pdf}`) — arrow direction = driver →
  driven; same matrices as the heatmaps, no significance mask; edges below
  `MIN_PERCENT` % of the panel max are hidden.
- **Sign-flip comparison** (`IVFDT_WakeSleep_J_flux_vs_Iskew_signflip_{COND}.{png,pdf}`)
  — $\tilde{\mathbf{J}}_{ss}$ (left) vs $\mathbf{I}_\infty^{\mathrm{skew}}$
  (right), gray hatching = sign disagreement.
- **Read-out** — printed top-5 significant edges + median + $p$-value per
  condition (§7 table).

---

## 9. How to run

```bash
jupyter nbconvert --to notebook --execute --output 07_J_flux.ipynb 07_J_flux.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/07_J_flux_report.md`, after saving `J_flux_results.npz` (see §7). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** `Hopf_params_subjects_WakeSleep/*.mat` for W and N3 (same
files `04_compute_metrics`/`08_influence_susceptibility` read), plus `04_compute_metrics`'s saved
`FDT_Metrics_WakeSleep/Subjects/Ivar_metrics_Subjects_*.mat` (only needed for the
$\mathbf{I}_\infty^{\mathrm{skew}}$ comparison, §4/§9 of the notebook). With 15
subjects per condition the run is dominated by the sign-flip permutation tests
(10 000 permutations per edge), not the Lyapunov solves.

---

## 10. Self-contained by design

This notebook does **not** cross-reference another notebook's saved intermediate numbers or attempt to
keep its figures numerically pinned to another notebook's output. It reads
raw Hopf parameters and the same `Ivar_metrics_Subjects_*.mat` files
`05_IV-FDT_metrics`/`09_classification` read, but computes $\tilde{\mathbf{J}}_{ss}$ entirely on its
own and can be run, read, and understood in isolation: each notebook stays
self-contained, with no cross-notebook consistency machinery.

---

## 11. Bibliography

- **[TODO: Wake/Sleep (W, N3) fMRI dataset reference — authors (year). *Title.* Journal volume, pages. DOI.]**
- Tzourio-Mazoyer, N. et al. (2002). *Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain.* **NeuroImage** 15, 273–289. https://doi.org/10.1006/nimg.2001.0978
- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Gilson, M. et al. (2016). *Estimation of Directed Effective Connectivity from fMRI Functional Connectivity Hints at Asymmetries of Cortical Connectome.* **PLOS Computational Biology** 12(3), e1004762.
- Gilson, M. et al. (2023). *Entropy production of a linear stochastic system, and its application to whole-brain analysis.* **Physical Review E** (Onsager matrix / $\mathbf{Q}^{\mathrm{irr}}$ construction).
- Cugliandolo, L. F. et al. (1997). *Off-equilibrium dynamics and aging in unfrustrated systems.* **Physical Review Letters** (FDT violation and irreversible probability currents).

---

*Part of the IV–FDT Wake/Sleep notebook set. Previous: [`05_IV-FDT_metrics` — Node, global and block IV–FDT metrics](../05_IV-FDT_metrics/README_05_IV-FDT_metrics.md). Next: [`08_influence_susceptibility` — Influence & susceptibility](../08_influence_susceptibility/README_08_influence_susceptibility.md)
