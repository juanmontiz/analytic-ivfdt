# 07a_J_flux_parcel_consistency_check.ipynb

**Does `07_J_flux.ipynb`'s Yeo7 block-level significance reflect widespread parcel-level agreement, or a handful of strong parcel pairs? — a one-off, run-once robustness audit of the block-level sign-flip permutation test, repeated at the raw 62-parcel level.**

| | |
|---|---|
| **Role** | QC/robustness audit of `07_J_flux.ipynb`'s directional claim. Not a narrative step, not a manuscript figure source. |
| **Input** | Subject-level Hopf parameters (`Hopf_params_subjects_dk62/`, all 8 conditions) — same files `04_compute_metrics`/`07_J_flux` read. Nothing else; $\tilde{\mathbf{J}}_{ss}$ is recomputed here (§10). |
| **Output** | `IVFDT_HCP_J_flux_parcel_block_homogeneity.csv`, `IVFDT_HCP_J_flux_parcel_consistency.npz`, and one PNG + PDF figure, all under `07a_J_flux_parcel_consistency/output/Ceff<CEFF_NORM_TAG>_Tau<TAU_TAG>_<FREQS_TAG>_var/` (§7) |
| **Depends on** | `functions_FDT_IVFDT_analytic_asymptotic_metrics_v4.py` (`construct_matrix_A`, `check_Hurwitz_stability`, `solve_Vinf_from_Lyapunov`, `compute_rsn_block_metrics_from_indices`, `sign_flip_block_permutation_test`), `functions_FDT_YEO7_networks.py`, `plot_config.py`, `statsmodels` (`multipletests`), `pandas` |

**See also:** [`README_07_J_flux.md`](../07_J_flux/README_07_J_flux.md) — the notebook this
one audits. Split out of it on 2026-09-04 because the check is slow (~1h) and
needs running once, whereas `07_J_flux.ipynb` is re-executed on every figure
edit.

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
21 network pairs, each tested against a sign-flip permutation null. A
significant block edge is consistent with two very different underlying
pictures:

- a spatially homogeneous current, shared by essentially every parcel pair
  inside that block; or
- a handful of strong parcel pairs dominating the block median, while most
  parcel pairs inside the block disagree in sign or sit at the noise floor.

The block-level test cannot distinguish them, because block reduction happens
before the test. This notebook repeats the identical test one level down — at
the raw 62-parcel resolution — so the two pictures can be told apart
empirically rather than assumed.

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

The difference from `07_J_flux.ipynb` is what is **kept**: the raw
$62\times62$ per-subject matrix, not only its Yeo7 block reduction. Two tests
then run on the same per-subject stack:

| Level | Array tested | Edges | Correction |
|---|---|---|---|
| Yeo7 block ($7\times7$) | per-subject block reduction (`compute_rsn_block_metrics_from_indices`, `I_skew` field) | 42 directed | none (as in `07_J_flux`) |
| Parcel ($62\times62$) | per-subject parcel matrix | 1891 unique off-diagonal pairs | Benjamini–Hochberg FDR |

Both use the same `sign_flip_block_permutation_test` with the same `N_PERM`
and `RANDOM_STATE` as `07_J_flux.ipynb` — per subject, each subject's whole
matrix is multiplied by a random $\pm1$, the median across subjects is
recomputed, and each edge gets a two-sided $p$-value against the resulting
null distribution of the median.

---

## 3. Multiplicity handling

Only the upper triangle (`np.triu_indices(62, k=1)`, 1891 pairs) is tested and
FDR-corrected. The null is antisymmetric, so $(j,i)$ carries the same
$p$-value as $(i,j)$ by construction; testing both would double-count the
multiplicity and make the BH correction needlessly conservative. The corrected
$p$-values are mirrored back into the lower triangle afterwards, so the saved
matrices stay full $62\times62$ and can be indexed with `np.ix_` per block in
§4 without special-casing the triangle.

BH-FDR across parcel pairs within each task is the same convention used
elsewhere in this project (e.g. `05_IV-FDT_metrics.ipynb`); no correction is
applied across the 8 tasks, which are treated as separate analyses.

---

## 4. The homogeneity statistic

For every Yeo7 network pair whose block edge is significant, the notebook takes
the submatrix of parcel pairs spanning it (`RSN_INDICES[A]` $\times$
`RSN_INDICES[B]`, oriented so the block median points $A\to B$) and reports:

| Column | Definition | Chance level |
|---|---|---|
| `fdr_sig_same` | fraction of parcel pairs BH-FDR-significant **and** with the block's sign — **the headline** | — |
| `sign_agree` | fraction whose median has the block's sign | 0.5 |
| `raw_sig_same` | fraction with raw $p<\alpha$ and the block's sign | $\alpha/2 = 0.025$ |
| `raw_sig_opp` | fraction with raw $p<\alpha$ and the **opposite** sign | $\alpha/2 = 0.025$ |

A `fdr_sig_same` near 1 is the homogeneous-current picture; a small value is the
few-strong-pairs picture. `raw_sig_opp` above 0.025 flags parcel pairs
significantly *against* their block — heterogeneity that the headline alone does
not show. The figure plots its complement, $1-$`raw_sig_opp` (chance 0.975), so all
three panels read high = homogeneous block.

The test is antisymmetric ($A\to B$ and $B\to A$ carry the same $p$ and opposite
medians), so each network pair is reported once. Earlier versions listed both
directions, which counted every pair twice in the summary statistics.

The same table layout is used in `FDT_Neuro_LinHopf_WakeSleep/07a_…`, where FDR is
unusable at 15 subjects (the median sign-flip $p$ has a floor near 0.008) and the raw
columns carry the read-out. At $N_{\mathrm{sub}}=968$ the permutation floor is
$1/(N_{\mathrm{perm}}+1)\approx10^{-4}$ and FDR works as intended.

Note when reading the CSV that block sizes are very uneven (Yeo7 network sizes
under DK62 range from 2 to 16 parcels), so the denominator varies by more than
an order of magnitude across edges, and the smallest blocks are the noisiest.

---

## 5. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | Analytic-metrics + YEO7 helpers, `multipletests`, `pandas`, `matplotlib`. Thread-limit env vars set before `numpy`/`scipy` import. |
| 2 | Plot style | `apply_plot_config('paper')` — `'paper'`, not `07_J_flux`'s `'nature'`, since the one figure here is a QC panel, not a manuscript figure. |
| 3 | Configuration | Parcellation, file-name tags (must match `04_compute_metrics`), tasks, `N_PERM`/`RANDOM_STATE`/`SIG_ALPHA`, output directory, `SAVE_PLOTS`. |
| — | | `save_fig` helper (PNG + PDF at `PLOT_DPI`), same as `07_J_flux`. |
| 4 | Load Hopf parameters | Existence check only, all 8 tasks, before the slow loop starts. |
| 5 | YEO7 setup | DK62 → YEO7 partition, keyed by numeric network code; asserts the partition covers all 62 parcels exactly once. |
| 6 | Per-subject $\tilde{\mathbf{J}}_{ss}$ + block reduction | The slow part: one Lyapunov solve per subject per task. Keeps both the parcel-level array and its Yeo7 block reduction from the same solve. |
| 7 | Block-level permutation test | $7\times7$ sign-flip test; prints significant-edge counts per task. |
| 8 | Parcel-level permutation test | $62\times62$ sign-flip test, BH-FDR over the 1891 unique pairs; prints raw and corrected counts per task. |
| 9 | Homogeneity read-out | §4's fractions per significant network pair (one row each), printed with chance levels and saved to CSV. |
| 10 | Saved arrays | Parcel-level median/$p$-value matrices + the block-level pair written to `.npz`. |
| 11 | Plot | Three panels (`fdr_sig_same`, `sign_agree`, $1-$`raw_sig_opp`), one violin per task over its significant network pairs. Reads the saved CSV, not the in-kernel DataFrame. |

---

## 6. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `NPARCELS` | `62` | DK62 parcellation size; also sets the 1891 = $\binom{62}{2}$ unique pair count. |
| `PARCELLATION` | `'dk62'` | Used in the Hopf `.mat` filename and the YEO7 label CSV name. |
| `GCONST` | `1.0` | Global coupling, matches `04_compute_metrics`/`07_J_flux`. |
| `CEFF_NORM_TAG` | `1` | Must match `04_compute_metrics`'s `.mat` filenames. |
| `TAU_TAG` | `2` | Must match `04_compute_metrics`. |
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

Written to `07a_J_flux_parcel_consistency/output/Ceff1_Tau{FIT_TAU}_subject_var/`:

| File | Contents |
|---|---|
| `IVFDT_HCP_J_flux_parcel_block_homogeneity.csv` | One row per (task, significant network pair): `task`, `edge` (`A->B`, along the block median), `n_parcel_pairs` (the block's denominator), `fdr_sig_same`, `sign_agree`, `raw_sig_same`, `raw_sig_opp` (§4). |
| `IVFDT_HCP_J_flux_parcel_consistency.npz` | Per task: `<TASK>__parcel_median`, `<TASK>__parcel_pvalue_raw`, `<TASK>__parcel_pvalue_fdr` ($62\times62$ each) and `<TASK>__block_median`, `<TASK>__block_pvalue` ($7\times7$ each), plus `tasks` and `rsn_names`. Saved so the numbers can be reused without repeating the ~1h run. |
| `IVFDT_HCP_J_flux_parcel_block_homogeneity.{png,pdf}` | Three panels (`fdr_sig_same`, `sign_agree`, $1-$`raw_sig_opp`), one violin per task, dashed line at the chance level where defined. |
| `07a_J_flux_parcel_consistency_report.md` | The generated report (last cell → `make_report.py`, reads the two files above): per task, significant block and parcel pairs and the homogeneity medians; the full per-pair table; the figure. `make_report.py` can be run alone to rebuild it without the ~1 h run. |

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute --output 07a_J_flux_parcel_consistency_check.ipynb 07a_J_flux_parcel_consistency_check.ipynb
```

**Prerequisite:** `Hopf_params_subjects_dk62/*.mat` for all 8 tasks.

**Runtime ≈ 1 h** for the full 968-subject, 8-task run — per-subject Lyapunov
solves plus a $62\times62$ sign-flip permutation test ($10^4$ permutations per
pair, against $7\times7$ in `07_J_flux`). No smoke knob is included; the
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
It shares only the analysis library
(`functions_FDT_IVFDT_analytic_asymptotic_metrics_v4.py`,
`functions_FDT_YEO7_networks.py`) that every notebook in the project imports,
and can be run, read, and understood in isolation.

---

*Part of the [IV–FDT HCP notebook set](../README.md). Audit of: [`07_J_flux` — $\tilde{\mathbf{J}}_{ss}$ directional flux](../07_J_flux/README_07_J_flux.md). Not a narrative step — see the top-level README's tier table for the notebook order.*
