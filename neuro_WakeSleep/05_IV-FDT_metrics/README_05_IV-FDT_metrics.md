# 05_IV-FDT_metrics.ipynb

**Node-wise, block-wise (YEO7) and global IV–FDT metrics for wake (W) and N3 sleep — global metrics/order parameter plus node- and block-level companions.** Adapted from the HCP version of this stage (`../../neuro_HCP/05_IV-FDT_metrics/`).

| | |
|---|---|
| **Input** | Per-condition subject metrics from [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) (`FDT_Metrics_WakeSleep/Subjects/`) |
| **Output** | PNG + PDF under `05_IV-FDT_metrics/output/` |
| **Depends on** | `fdt.boxswarm`, `fdt.yeo7`, `fdt.ivfdt_metrics` (`compute_rsn_block_metrics_from_indices`), `dk62_labels_YEO7.csv` |

---

## Table of Contents

1. [Overview](#1-overview)
2. [§5 — Node metrics](#2-5--node-metrics)
3. [§6 — Global metrics](#3-6--global-metrics)
4. [§7 — Block parameters](#4-7--block-parameters)
   - 4.1 [DK62 → YEO7 partition](#41-dk62--yeo7-partition)
   - 4.2 [Block-reduced quantities](#42-block-reduced-quantities)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Configuration reference](#6-configuration-reference)
7. [Reading the figures](#7-reading-the-figures)
8. [How to run](#8-how-to-run)
9. [Bibliography](#9-bibliography)

---

## 1. Overview

This notebook renders the paper's **node-wise, global and block-wise (YEO7)
IV–FDT metrics**, matching the notation of the manuscript's "Node-wise,
block-wise and global IV–FDT metrics" subsection
(`Analytical_FDT_NaturePhys_v02.tex`). Three sections, in narrative order:

- **§5 Node metrics** — the full $\mathbf{I}_\infty^{(\mathrm{var})}$ matrix
  alongside its four node-wise summaries, for one example subject and for
  the subject-averaged matrix/metrics.
- **§6 Global metrics** — the paper's **lead figure**: between-subject
  rainclouds of the five global RMS metrics plus the bounded order parameter
  $\rho_{\mathrm{brk}}$, with an unpaired Mann–Whitney U test of N3 against W
  (see §3 for why unpaired).
- **§7 Block parameters** — the 62 cortical DK62 regions reduced to the 7
  canonical YEO functional networks (every region is assigned to a network), and the three block-reduced quantities
  the manuscript defines there, for one example subject and subject-averaged.

All three sections consume only the subject-level metrics already computed
by [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) (including the full
per-subject $62\times62$ matrix, `I_inf_var_matrix_sub`) — no model refitting
happens here.

**2026-09-05:** this notebook supersedes `05_order_parameter.ipynb`
(retired; not included), reordering its content (§6, §7
above) and adding the new node-metrics section (§5) plus a new
block-level $I_{A,B}^{\mathrm{skew}}$ heatmap in §7 that the old notebook
did not plot. $I_{A,B}^{\mathrm{skew}}$ was removed from `05_order_parameter`
on 2026-09-03 over a directional-reading concern (it looked too much like a
flux); the manuscript has since formalised it as a legitimate, explicitly
non-flux block quantity (comma notation, "Notation for block quantities"
paragraph), distinct from `07_J_flux.ipynb`'s $\tilde J_{A\to B}$, so it is
reinstated here under that notation and caveat.

---

## 2. §5 — Node metrics

For each node (parcel) $i$, the manuscript defines four summaries of
$\mathbf{I}_\infty^{(\mathrm{var})}$:

$$
I_{\mathrm{self}}(i) := \mathbf{I}_\infty^{(\mathrm{var})}(i,i), \qquad
I_{\mathrm{cross}}(i) := \Big[\tfrac{1}{N-1}\textstyle\sum_{j\neq i}\mathbf{I}_\infty^{(\mathrm{var})}(i,j)^2\Big]^{1/2},
$$
$$
I_{\mathrm{tot}}(i) := \Big[\tfrac{1}{N}\textstyle\sum_j \mathbf{I}_\infty^{(\mathrm{var})}(i,j)^2\Big]^{1/2}, \qquad
I_{\mathrm{skew}}(i) := \Big[\tfrac{1}{N-1}\textstyle\sum_{j\neq i}\big(\tfrac{\mathbf{I}_\infty^{(\mathrm{var})}(i,j)-\mathbf{I}_\infty^{(\mathrm{var})}(j,i)}{2}\big)^2\Big]^{1/2}.
$$

$I_{\mathrm{self}}$ is a signed diagonal entry (plotted with a diverging
`RdBu_r` colormap centred at 0); $I_{\mathrm{cross}}$, $I_{\mathrm{tot}}$ and
$I_{\mathrm{skew}}$ are all non-negative RMS quantities (sequential
`viridis`, from 0). All four were already computed and saved per-node by
`04_compute_metrics.ipynb` (`node_iv_fdt_metrics`) — this section only loads
and plots them.

- **5.1 Example subject** — for one subject (index `SUBJECT_IDX`, §6
  below), one figure per condition: the $62\times62$ matrix beside its four
  node metrics, each as a single-column ($62\times1$) heatmap. All 62 regions.
- **5.2 Subject-averaged** — same layout, using the plain across-subject
  mean of both the raw matrix and each node metric array (no
  sign-cancellation risk here: $I_{\mathrm{cross}}$/$I_{\mathrm{tot}}$/$I_{\mathrm{skew}}$
  are RMS quantities and $I_{\mathrm{self}}$ is averaged the same way as
  the matrix it comes from).

---

## 3. §6 — Global metrics

$$
\rho_{\mathrm{brk}} \;=\; \frac{\lVert\mathbf A\rVert}{\lVert\mathbf A\rVert + \lVert\mathbf S\rVert}
\;=\; \frac{I_{\mathrm{skew}}^{\mathrm{RMS}}}{I_{\mathrm{skew}}^{\mathrm{RMS}} + I_{\mathrm{sym}}^{\mathrm{RMS}}}\in[0,1],
$$

computed **per subject and condition** from the
`I_inf_var_global_{self,cross,tot,skew,sym}_RMS_sub` arrays saved by
`04_compute_metrics`. Shown as a $3\times2$ grid of between-subject
rainclouds (box + swarm + half-violin) for the two conditions (W first, as
the reference): $I_{\mathrm{self}}^{\mathrm{RMS}}$, $I_{\mathrm{cross}}^{\mathrm{RMS}}$,
$I_{\mathrm{tot}}^{\mathrm{RMS}}$, $\rho_{\mathrm{brk}}$,
$I_{\mathrm{sym}}^{\mathrm{RMS}}$, $I_{\mathrm{skew}}^{\mathrm{RMS}}$. N3 is
compared against W with an unpaired **Mann–Whitney U test**
(`test_type='mannwhitney'`; `correction='fdr_bh'` is applied but, with a single
comparison, changes nothing) and annotated with effect sizes
(`show_effect_size=True`), via the notebook's own `_plot_bsviol` helper. Only
the combined `IVFDT_WakeSleep_global_metrics_panel.{png,pdf}` grid is
saved — the individual per-panel `filename_stem` values passed to
`_plot_bsviol` are inert whenever an `ax` is supplied (a quirk inherited
unchanged from the HCP version).

> **Why unpaired (Wake/Sleep):** the W and N3 files do not hold the same subjects in
> the same order — each excluded different subjects (`removed_subjects`: W `[4 10 13]`,
> N3 `[3 8 11]`) — so subject *k* need not be the same person in both conditions and a
> paired test (e.g. Wilcoxon signed-rank) would pair different people. The Mann–Whitney
> U test compares the two groups of 15 subject values without pairing.

---

## 4. §7 — Block parameters

### 4.1 DK62 → YEO7 partition

The DK62 regions are grouped into the 7 canonical Yeo resting-state networks
(`load_yeo7_mapping` on `dk62_labels_YEO7.csv` in the project root; a copy sits in
`01_stationarity_checks/dk62_labels_YEO7.csv`), keyed by the numeric
`yeo7_network` code and zipped against the canonical Yeo-2011 ordering
(`get_yeo7_network_names`). DK62 is cortex-only, so every region has a network
code: the blocks cover all 62 regions
(Vis 12, SomMot 10, DorsAttn 2, SalVentAttn 10, Limbic 8, Cont 4, Default 16).
The notebook checks that the blocks do not overlap and prints how many regions
were left out (none). Dorsal attention has only 2 regions, so its block values are noisy.

### 4.2 Block-reduced quantities

Let $\{B_1,\dots,B_7\}$ be the YEO7 partition. Three quantities are computed
(`compute_rsn_block_metrics_from_indices`, per subject first, aggregated
after):

$$
I_{\mathrm{within}}(B), \qquad I^{\mathrm{mag}}_{A,B}, \qquad I_{A,B}^{\mathrm{skew}}.
$$

Per the manuscript's "Notation for block quantities" paragraph:
$I^{\mathrm{mag}}_{A,B}$ is unsigned but ordered ($K(K-1)$ independent
entries, sequential `viridis`); $I_{A,B}^{\mathrm{skew}}$ is signed and
exactly antisymmetric under block exchange ($K(K-1)/2$ independent entries,
diverging `RdBu_r`), but is a transformed observable whose sign is **not** a
probability flux. Neither carries a directional arrow — that notation (and
the physical driver/receiver claim) is reserved for $\tilde J_{A\to B}$ in
[`07_J_flux.ipynb`](../07_J_flux/README_07_J_flux.md).

Aggregation across subjects happens **after** the per-subject $7\times7$
block reduction, not before (averaging the raw $62\times62$ matrix first
would cancel $I_{A,B}^{\mathrm{skew}}$ whenever subjects disagree on sign —
the same pitfall the global $I_{\mathrm{skew}}^{\mathrm{RMS}}$/$I_{\mathrm{sym}}^{\mathrm{RMS}}$
ratio already avoids). $I_{\mathrm{within}}$/$I^{\mathrm{mag}}$ are
non-negative, so the cross-subject **mean** is safe; $I_{A,B}^{\mathrm{skew}}$
is signed, so the cross-subject **median** is used as the robust cohort
point estimate (plus a per-edge sign-consistency fraction,
`block_skew_sign_consistency`, computed but not currently plotted).

- **7.1 Example subject** — one figure per condition: $I_{\mathrm{within}}(B)$
  ($7\times1$ column) + $I^{\mathrm{mag}}_{A,B}$ ($7\times7$) +
  $I_{A,B}^{\mathrm{skew}}$ ($7\times7$) side by side, subject `SUBJECT_IDX`.
- **7.2 Subject-averaged** — same triplet, mean (within/mag) / median (skew)
  aggregated across all `N_SUB` subjects.

---

## 5. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | Plotting + YEO7 + metrics helper functions. |
| 2 | Plot style | `apply_plot_config('paper')` — consistent DPI/font scale across all figures. |
| 3 | Configuration | Shared values from `fdt.config`; file-name tags that must match `04_compute_metrics`; `VAR_NORM` switch; `SUBJECT_IDX`. |
| 4 | Load metrics | Loads the W and N3 `.mat` files; builds the 5 global RMS arrays + $\rho_{\mathrm{brk}}$ per subject/condition. |
| 5 | Node metrics | Matrix + 4 node-metric column heatmaps, per condition, for `SUBJECT_IDX` (§5.1) and the subject mean (§5.2). |
| 6 | Global metrics | $3\times2$ raincloud grid: self/cross/tot/skew/sym RMS + $\rho_{\mathrm{brk}}$, with a Mann–Whitney U test N3 vs. W. |
| 7 | Block parameters | YEO7 partition; per-subject block reduction; $I_{\mathrm{within}}$/$I^{\mathrm{mag}}$/$I^{\mathrm{skew}}$ triplet per condition for `SUBJECT_IDX` (§7.1) and subject mean/median (§7.2). |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORM_TAG` | `1` | Must match the `.mat` filenames written by `04_compute_metrics`. |
| `TAU_TAG` | `FIT_TAU` (1) | From `fdt.config`; must match `04_compute_metrics`. |
| `FREQS_TAG` | `'subject'` | Must match `04_compute_metrics`. |
| `VAR_NORM` | `True` | Plot $I_\infty^{(\mathrm{var})}$ (variance-normalised) vs. raw $I_\infty$. |
| `SUBJECT_IDX` | `1` | Index (not `subject_id` value) of the example subject shown in §5.1/§7.1. |
| `SIGNIFICANCE_SCALE` | `'pval'` | How significance brackets are scaled in the raincloud plots (`'pval'` or `'effect_size'`). |
| `TASKS` | `['W', 'N3']`, W first | Must match `04_compute_metrics`. |
| `NPARCELS` / `PARCELLATION` | `62` / `'dk62'` | Must match `04_compute_metrics`. |

> These tags are **filename contracts** with `04_compute_metrics`'s output — if you
> change `CEFF_NORMALIZATION`/`FREQS_TAG`/`TAU_LABEL` upstream, update them
> here too, or the loader will raise `FileNotFoundError`.

---

## 7. Reading the figures

- **`IVFDT_WakeSleep_node_metrics_{COND}_subj{SUBJECT_IDX}.{png,pdf}`** — $62\times62$
  $\mathbf{I}_\infty^{(\mathrm{var})}$ matrix (diverging, centred at 0)
  beside its 4 node metrics as single-column heatmaps, for `SUBJECT_IDX`.
- **`IVFDT_WakeSleep_node_metrics_{COND}_mean.{png,pdf}`** — same layout,
  subject-averaged.
- **`IVFDT_WakeSleep_global_metrics_panel.{png,pdf}`** — $3\times2$ raincloud
  grid, W vs. N3 with one Mann–Whitney significance bracket per panel.
- **`IVFDT_WakeSleep_block_matrices_{COND}_subj{SUBJECT_IDX}.{png,pdf}`** — $I_{\mathrm{within}}(B)$
  column + $I^{\mathrm{mag}}_{A,B}$ + $I_{A,B}^{\mathrm{skew}}$ $7\times7$
  heatmaps, `SUBJECT_IDX`.
- **`IVFDT_WakeSleep_block_matrices_{COND}_mean.{png,pdf}`** — same triplet,
  subject mean (within/mag) / median (skew).

For the directed probability-flux figure ($\tilde{\mathbf{J}}_{ss}$), see [`07_J_flux.ipynb`](../07_J_flux/README_07_J_flux.md).

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute 05_IV-FDT_metrics.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/05_IV-FDT_metrics_report.md` (per-condition global RMS metrics and ρ_brk, the N3-vs-W Mann–Whitney test, figures). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** [`04_compute_metrics`](../04_compute_metrics/README_04_compute_metrics.md) must have
been run first with matching configuration tags (§6) so that
`FDT_Metrics_WakeSleep/Subjects/` is populated for W and N3 (including
`I_inf_var_matrix_sub`, i.e. `SAVE_MATRIX=True` in `04_compute_metrics`).

---

## 9. Bibliography

- **[TODO: Wake/Sleep (W, N3) fMRI dataset reference — authors (year). *Title.* Journal volume, pages. DOI.]**
- Tzourio-Mazoyer, N. et al. (2002). *Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain.* **NeuroImage** 15, 273–289. https://doi.org/10.1006/nimg.2001.0978
- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Mann, H. B. & Whitney, D. R. (1947). *On a test of whether one of two random variables is stochastically larger than the other.* **Annals of Mathematical Statistics** 18(1), 50–60.
- Benjamini, Y. & Hochberg, Y. (1995). *Controlling the false discovery rate: a practical and powerful approach to multiple testing.* **Journal of the Royal Statistical Society: Series B** 57(1), 289–300.

---

*Part of the IV–FDT Wake/Sleep notebook set. Previous: [`04_compute_metrics` — Compute metrics](../04_compute_metrics/README_04_compute_metrics.md). Next: [`07_J_flux` — J flux](../07_J_flux/README_07_J_flux.md).*
