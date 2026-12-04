# 07a_J_flux_parcel_consistency_check.ipynb

**Does `07_J_flux.ipynb`'s Yeo7 block-level significance reflect widespread region-level agreement, or a handful of strong region pairs? — a one-off robustness audit of the block-level sign-flip permutation test, repeated at the region level, for wake (W) and N3 sleep.** Adapted from the HCP version of this stage (`../../neuro_HCP/07a_J_flux_parcel_consistency/`).

| | |
|---|---|
| **Role** | QC/robustness audit of `07_J_flux.ipynb`'s directional claim. Not a narrative step, not a manuscript figure source. |
| **Input** | Subject-level Hopf parameters (`Hopf_params_subjects_WakeSleep/`, W and N3) — same files `04_compute_metrics`/`07_J_flux` read. Nothing else; $\tilde{\mathbf{J}}_{ss}$ is recomputed here (§10). |
| **Output** | `IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.csv`, `IVFDT_WakeSleep_J_flux_parcel_consistency.npz`, and one PNG + PDF figure, all under `07a_J_flux_parcel_consistency/output/Ceff<CEFF_NORM_TAG>_Tau<TAU_TAG>_<FREQS_TAG>_var/` (§7) |
	| **Depends on** | `fdt.ivfdt_metrics` (`construct_matrix_A`, `check_Hurwitz_stability`, `solve_Vinf_from_Lyapunov`, `compute_rsn_block_metrics_from_indices`, `sign_flip_block_permutation_test`), `fdt.yeo7`, `fdt.plot_config`, `dk62_labels_YEO7.csv`, `statsmodels` (`multipletests`), `pandas` |

**See also:** [`README_07_J_flux.md`](../07_J_flux/README_07_J_flux.md) — the notebook this
one audits. Kept separate because the check needs running once, whereas
`07_J_flux.ipynb` is re-executed on every figure edit.

---

## Table of Contents

1. [The question this notebook answers](#1-the-question-this-notebook-answers)
2. [Method](#2-method)
3. [Multiplicity handling](#3-multiplicity-handling)
4. [The homogeneity statistic](#4-the-homogeneity-statistic)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Configuration reference](#6-configuration-reference)
7. [Outputs](#7-outputs)
8. [How to run](#8-how-to-run)
9. [Relationship to `07_J_flux.ipynb`](#9-relationship-to-07_j_fluxipynb)
10. [Self-contained by design](#10-self-contained-by-design)

---

## 1. The question this notebook answers

`07_J_flux.ipynb` establishes cross-subject sign consistency of
$\tilde{\mathbf{J}}_{ss}$ only at the Yeo7 block level — a $7\times7$ matrix,
42 directed edges, each tested against a sign-flip permutation null. A
significant block edge is consistent with two very different underlying
pictures:

- a spatially homogeneous current, shared by essentially every parcel pair
  inside that block; or
- a handful of strong parcel pairs dominating the block median, while most
  parcel pairs inside the block disagree in sign or sit at the noise floor.

The block-level test cannot distinguish them, because block reduction happens
before the test. This notebook repeats the identical test one level down — at
the resolution of the 62 dk62 regions — so the two pictures can be told apart
empirically rather than assumed. The YEO7 blocks cover all 62
cortical regions (every dk62 region has a Yeo network), so the region-level test
and the blocks use the same set of regions.

---

## 2. Method

$\tilde{\mathbf{J}}_{ss}$ is recomputed per subject exactly as in
`07_J_flux.ipynb` §6 — build the
full $2N\times2N$ $\boldsymbol{\Gamma}$ from the Hopf parameters via
`construct_matrix_A` ($g=1.0$), solve the Lyapunov equation for
$\boldsymbol{\mathcal{V}}_\infty$, form
$\mathbf{J}_{ss}=\tfrac12(\boldsymbol{\Gamma}\boldsymbol{\mathcal{V}}_\infty-\boldsymbol{\mathcal{V}}_\infty\boldsymbol{\Gamma}^\top)$,
take its $x$-block and normalize by the $x$-block variance diagonal.
Non-Hurwitz-stable subjects are dropped, same convention as
`04_compute_metrics`.

The difference from `07_J_flux.ipynb` is what is **kept**: the full
$62\times62$ per-subject matrix, not only its Yeo7 block reduction. Two tests
then run on the same per-subject stack:

| Level | Array tested | Edges | Correction |
|---|---|---|---|
| Yeo7 block ($7\times7$) | per-subject block reduction (`compute_rsn_block_metrics_from_indices`, `I_skew` field) | 42 directed | none (as in `07_J_flux`) |
| Region ($62\times62$) | per-subject region matrix | 1891 unique off-diagonal pairs | Benjamini–Hochberg FDR |

Both use the same `sign_flip_block_permutation_test` with the same `N_PERM`
and `RANDOM_STATE` as `07_J_flux.ipynb` — per subject, each subject's whole
matrix is multiplied by a random $\pm1$, the median across subjects is
recomputed, and each edge gets a two-sided $p$-value against the resulting
null distribution of the median.

**Power at 15 subjects.** The sign-flip $p$-value of a median of 15 values has a
floor near $2/2^{8}\approx0.008$: the null median only reaches the observed size
when the ~8 values around it flip together (exact enumeration of the $2^{15}$
sign patterns); the Monte Carlo estimates scatter around it. BH-FDR over 1891 pairs requires the $k$-th smallest $p$ to be below
$0.05\,k/1891$, so no pair can pass unless roughly 200–300 pairs sit at or near the
floor: the correction acts as a cliff, passing hundreds of pairs together or
none. A zero FDR homogeneity fraction can therefore reflect this cliff rather
than an absence of region-level agreement, which is why the raw columns are
reported alongside (§4).

---

## 3. Multiplicity handling

Only the upper triangle (`np.triu_indices(62, k=1)`, 1891 pairs) is tested and
FDR-corrected. The null is antisymmetric, so $(j,i)$ carries the same
$p$-value as $(i,j)$ by construction; testing both would double-count the
multiplicity and make the BH correction needlessly conservative. The corrected
$p$-values are mirrored back into the lower triangle afterwards, so the saved
matrices stay full $62\times62$ and can be indexed with `np.ix_` per block in
§4 without special-casing the triangle.

BH-FDR is applied across region pairs within each condition; no correction is
applied across W and N3, which are treated as separate analyses.

---

## 4. The homogeneity statistic

For every Yeo7 network pair whose block edge is significant, the notebook takes
the submatrix of region pairs spanning it (`RSN_INDICES[A]` $\times$
`RSN_INDICES[B]`, oriented so the block median points $A\to B$) and reports:

| Column | Definition | Chance level |
|---|---|---|
| `sign_agree` | fraction of region pairs whose median has the block's sign | 0.5 |
| `raw_sig_same` | fraction with raw $p<\alpha$ **and** the block's sign | $\alpha/2 = 0.025$ |
| `raw_sig_opp` | fraction with raw $p<\alpha$ and the **opposite** sign | $\alpha/2 = 0.025$ |
| `fdr_sig_same` | fraction BH-FDR-significant and same-signed (reference only) | — |

`raw_sig_same` well above 0.025 across a block's pairs is the widespread-current
picture; values near 0.025 with a few large pairs is the few-strong-pairs
picture; `raw_sig_opp` above 0.025 flags pairs significantly *against* the block.
The test is antisymmetric, so each network pair appears once (not as both
$A\to B$ and $B\to A$).

**Why raw $p$ and not FDR:** with 15 subjects the median sign-flip $p$-value has a
floor near 0.008, which makes BH over 1891 pairs a cliff (§2, "Power at 15
subjects"). The raw fractions are descriptive (they are not corrected for multiplicity); they
are read against their chance levels, not as tests.

Note when reading the CSV that block sizes are very uneven (Yeo7 network sizes
under dk62 range from 2 regions, Dorsal attention, to 20, Default), so the
denominator varies by up to two orders of magnitude across edges (from 2×6 = 12
region pairs to 20×16 = 320), and the smallest blocks are the noisiest.

---

## 5. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | Analytic-metrics + YEO7 helpers, `multipletests`, `pandas`, `matplotlib`. Thread-limit env vars set before `numpy`/`scipy` import. |
| 2 | Plot style | `apply_plot_config('paper')` — `'paper'`, not `07_J_flux`'s `'nature'`, since the one figure here is a QC panel, not a manuscript figure. |
| 3 | Configuration | Parcellation, file-name tags (must match `04_compute_metrics`), tasks, `N_PERM`/`RANDOM_STATE`/`SIG_ALPHA`, output directory, `SAVE_PLOTS`. |
| — | | `save_fig` helper (PNG + PDF at `PLOT_DPI`), same as `07_J_flux`. |
| 4 | Load Hopf parameters | Existence check only, W and N3, before the slow loop starts. |
| 5 | YEO7 setup | dk62 → YEO7 partition, keyed by numeric network code. |
| 6 | Per-subject $\tilde{\mathbf{J}}_{ss}$ + block reduction | One Lyapunov solve per subject per condition. Keeps both the parcel-level array and its Yeo7 block reduction from the same solve. |
| 7 | Block-level permutation test | $7\times7$ sign-flip test; prints significant-edge counts per condition. |
| 8 | Region-level permutation test | $62\times62$ sign-flip test, BH-FDR over the 1891 unique pairs; prints raw and corrected counts per condition. The slow part. |
| 9 | Homogeneity read-out | §4's fractions per significant network pair (one row each), printed with chance levels and saved to CSV. |
| 10 | Saved arrays | Region-level median/$p$-value matrices + the block-level pair written to `.npz`. |
| 11 | Plot | Two panels (`sign_agree`, `raw_sig_same`), one violin per condition over its significant network pairs, dashed line at the chance level. Reads the saved CSV, not the in-kernel DataFrame. |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `NPARCELS` | `62` | dk62 size; also sets the 1891 = $\binom{62}{2}$ unique pair count. |
| `PARCELLATION` | `'dk62'` | Used in the Hopf `.mat` filename and the YEO7 label CSV name (`dk62_labels_YEO7.csv`). |
| `TASKS` | `['W', 'N3']` | Conditions. |
| `GCONST` | `1.0` | Global coupling, matches `04_compute_metrics`/`07_J_flux`. |
| `CEFF_NORM_TAG` | `1` | Must match `04_compute_metrics`'s `.mat` filenames. |
| `TAU_TAG` | `FIT_TAU` (1) | From `fdt.config`; must match `04_compute_metrics`. |
| `FREQS_TAG` | `'subject'` | Must match `04_compute_metrics`. |
| `N_PERM` | `10_000` | Sign-flip permutations per edge/pair. Same value as `07_J_flux`, required for the §7 cross-check to be meaningful. |
| `RANDOM_STATE` | `0` | Permutation seed. Same value as `07_J_flux`, same reason. |
| `SIG_ALPHA` | `0.05` | Block-level significance threshold **and** the BH-FDR level for the parcel pairs. |
| `SAVE_PLOTS` | `True` | Set `False` to run without writing the figure. |

There is no `VAR_NORM` switch here (unlike `07_J_flux`): that flag only ever
affected the $\mathbf{I}_\infty^{\mathrm{skew}}$ comparison side, which this
notebook does not compute. $\tilde{\mathbf{J}}_{ss}$ is z-scored by
construction. The output directory keeps the `_var` suffix for consistency
with `07_J_flux`'s naming.

---

## 7. Outputs

Written to `07a_J_flux_parcel_consistency/output/Ceff1_Tau1_subject_var/` (with the current `fdt.config`):

| File | Contents |
|---|---|
| `IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.csv` | One row per (condition, significant network pair): `task` (W/N3), `edge` (`A->B`, along the block median), `n_parcel_pairs` (region pairs in the block), `sign_agree`, `raw_sig_same`, `raw_sig_opp`, `fdr_sig_same` (§4). |
| `IVFDT_WakeSleep_J_flux_parcel_consistency.npz` | Per condition: `<COND>__parcel_median`, `<COND>__parcel_pvalue_raw`, `<COND>__parcel_pvalue_fdr` ($62\times62$ each) and `<COND>__block_median`, `<COND>__block_pvalue` ($7\times7$ each), plus `tasks` and `rsn_names`. Saved so the numbers can be reused without repeating the run. |
| `IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.{png,pdf}` | Two panels (`sign_agree`, `raw_sig_same`), one violin per condition, dashed line at the chance level. |

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute --output 07a_J_flux_parcel_consistency_check.ipynb 07a_J_flux_parcel_consistency_check.ipynb
```

**Report.** The last cell writes `output/Ceff1_Tau{FIT_TAU}_subject_var/07a_J_flux_parcel_consistency_report.md` from the saved `.csv`/`.npz` (per condition, significant block and parcel pairs and the homogeneity medians, raw and FDR; the per-pair table; the figure). `make_report.py` in this directory rebuilds it from the saved outputs without re-running the notebook.

**Prerequisite:** `Hopf_params_subjects_WakeSleep/*.mat` for W and N3.

**Runtime** is dominated by the $62\times62$ sign-flip permutation test
($10^4$ permutations per pair, against $7\times7$ in `07_J_flux`); with 15
subjects per condition the Lyapunov solves take seconds. No smoke knob is included; the
notebook is meant to be run once, with the `.csv`/`.npz` above serving every
later reader. §11 reads the saved CSV rather than the in-kernel DataFrame, so
the figure can be re-made on its own after a kernel restart.

Thread-limit environment variables (`OPENBLAS_NUM_THREADS` etc.) are set in
§1 before `numpy`/`scipy` import — leave them there; oversubscription makes
the per-subject solves slower, not faster.

---

## 9. Relationship to `07_J_flux.ipynb`

§7's block-level test is deliberately redundant with `07_J_flux.ipynb` §6/§8:
same estimator, same `N_PERM`, same `RANDOM_STATE`, same per-subject-first
block reduction. Its purpose is a numerical cross-check — the significant-edge
counts printed there must match `07_J_flux.ipynb`'s exactly, which is what
licenses reading §8's parcel-level result as evidence *about that notebook's
claim* rather than about a separately-specified analysis. Because both levels
are derived from the same per-subject stack, this costs no extra
Lyapunov-solve pass.

Nothing here feeds back into `07_J_flux.ipynb`, the manuscript figures, or any
other notebook: the audit's outputs are terminal.

---

## 10. Self-contained by design

Following the same project convention as its siblings (see
`README_07_J_flux.md` §10), this notebook recomputes $\tilde{\mathbf{J}}_{ss}$
from the raw Hopf parameter `.mat` files rather than importing
`07_J_flux.ipynb`'s in-kernel state or reading any of its saved intermediates.
It shares only the analysis library (`fdt.ivfdt_metrics`, `fdt.yeo7`) that
every notebook in the project imports,
and can be run, read, and understood in isolation.

---

*Part of the IV–FDT Wake/Sleep notebook set. Audit of: [`07_J_flux` — $\tilde{\mathbf{J}}_{ss}$ directional flux](../07_J_flux/README_07_J_flux.md). Not a narrative step.*
