# GoF (Goodness-of-Fit) for Linear Hopf Model — HCP dk62

Docs for `GoF_LinHopf_analysis.ipynb` (per-config GoF) and
`GoF_LinHopf_comparison.ipynb` (cross-task/config comparison).

**Note:** both `r_FC` and `r_COVtau` reported here are in-sample — the fit
was optimised to match exactly these two quantities at `Tau=2`. See
[`../03_gof_independent_lag/README_GoF_independent_lag.md`](../03_gof_independent_lag/README_GoF_independent_lag.md)
for the out-of-sample check (an independent lag the fit never saw).

## 1. Inputs

Per-config `.mat` file (produced by MATLAB fit, one file per
TASK × Ceffnorm × Tau × Freqs_type):

```
Hopf_Params_Subjects_{TASK}_Ceffnorm_[{CN}]_Tau_[{TAU}]_Freqs_[{FREQS}]_dk62.mat
```

Config axes:
- `TASK`: EMOTION, GAMBLING, LANGUAGE, MOTOR, RELATIONAL, REST1, SOCIAL, WM
- `CEFFNORM`: 0 (unnormalized) or 1 (normalized, maxC=0.2)
- `FREQS_TYPE`: `group` (group-avg freq) or `subject` (per-subject freq)
- `TAU`: fitting lag in TRs, `FIT_TAU` from `src/fdt/config.py` (TR=0.72s)

Per subject, file holds `FCemp_sub`/`FCsim_sub`, `COVtauemp_sub`/`COVtausim_sub`
(NSUB×62×62 each), and per-iteration error traces
`error_iter_sub`, `error_iter_FC_sub`, `error_iter_COVtau_sub`.

## 2. GoF metrics (analysis notebook, §3)

**2026-09-03: switched from upper-triangle-only to full off-diagonal**
(`functions_STAT_gof_metrics_v1.full_offdiag_mask`, `N(N-1)=3782` entries,
diagonal excluded, both triangles included), for both FC and COVtau, and
uniformly for r/MSE/RMSE (previously r used upper-triangle while MSE/RMSE
used the full matrix *including* the diagonal — an internal inconsistency).
FC is symmetric, so this doesn't change its numbers. COVtau (lagged, and
generally *not* symmetric — $\mathrm{Cov}(x_i(t),x_j(t+\tau)) \neq
\mathrm{Cov}(x_j(t),x_i(t+\tau))$) does change: upper-triangle-only silently
discarded half the matrix. Checked against the literature this project's
linear-Hopf approach is built on (Ponce-Alvarez & Deco, *Sci Rep* 2024): the
paper's own goodness-of-fit metric for the lagged case (R²/Frobenius-norm
relative error) is inherently full-matrix, not upper-triangle. Full
rationale in `functions_STAT_gof_metrics_v1.py`'s module docstring (now `src/fdt/gof_metrics.py`). Also now
consistent with `../markets/4b_gof_metrics.py`, which
already used this convention in its own production GoF path.

- **Pearson r**: `pearson_r_masked(emp, sim, MASK)`
  (`functions_STAT_gof_metrics_v1.py`). Vectorized per-subject batch version
  (`pearson_r_batch_masked`) computes correlation across all subjects at
  once via manual centering/dot-product.
- **MSE**: `mean((emp - sim)**2)`, over the same off-diagonal mask.
- **RMSE**: `sqrt(MSE)`.

`03a_gof_tier1_audit/gof_tier1_neuro.py` (internal audit) independently recomputes this
same full-off-diagonal metric from the raw `.mat` matrices as a standing
regression check — as of this fix, its `r_COVtau` and `r_COVtau_legacy`
columns are now identical (both read the same harmonized convention), which
was not true before 2026-09-03.

Applied at two levels:
- **Group-level**: emp/sim matrices averaged across subjects first
  (`nanmean` over subject axis), then r/MSE/RMSE computed once on the
  group-mean matrices.
- **Subject-level**: r/MSE/RMSE computed per subject, then distribution
  stats (mean, std, median, 5/25/75/95th percentile) taken across subjects.
  Subjects with NaN r_FC or r_COV excluded from valid set.

**Combined r** per subject = `(r_FC + r_COVtau) / 2`, used to rank
best/median/worst-fit subjects (§12) and pick winning config per task in
comparison notebook.

**Convergence** (§5, §10): `error_iter_*_sub` are NaN-padded after each
subject's fit stops, so the final error is taken per subject at its last
finite checkpoint and averaged over subjects. The report also gives the
number of subjects whose fit reached the checkpoint cap.

## 3. Analysis notebook outputs (per config)

Tag: `GoF_{TASK}_Ceffnorm[{CN}]_Tau[{TAU}]_Freqs[{FREQS}]_{FIT_TAG}`

- `output/{tag}.md` — report: group + subject metrics tables, embedded
  figures (base64 + file link).
- `output/{tag}.npz` — all scalars/arrays: group r/MSE/RMSE, error
  traces, per-subject r_FC/r_COVtau/rmse/mse arrays, `combined_r_sub`,
  `subject_id`. This is what the comparison notebook consumes.
- `output/figures/{tag}_*.png/.pdf`:
  - `convergence_group` — semilogy MSE vs iteration (total/FC/COVtau)
  - `scatter_group` — hexbin emp vs sim, FC and COVtau, with r/RMSE annotation
  - `heatmaps_group` — emp/sim/diff matrices for FC and COVtau
  - `distributions_sub` — KDE+rug of r_FC, r_COVtau, RMSE_FC, RMSE_COVtau
    across subjects
  - `examples_sub` — hexbin emp vs sim for best/median/worst subject (by
    combined r)
  - `convergence_sub` — mean±1SD error trace across subjects

Run once per config: edit `TASK`/`CEFFNORM`/`FREQS_TYPE` in §1's config cell,
run all. (Papermill-parameterizable — `TASK` cell tagged for injection.)

## 4. Comparison notebook (cross-config)

Only `Ceffnorm=1` (normalized) with `Freqs_type='subject'` is run
(`GoF_batch_run_analysis.py` and the analysis notebook both set
`CEFFNORM=[1]`, `FREQS_TYPE=['subject']`). The comparison notebook loads the
8 per-task `.npz` files at that config into one DataFrame, one row per task.
The code still supports a wider CEFFNORM/FREQS_TYPE sweep: re-run
`GoF_batch_run_analysis.py` with the wider lists first.

Outputs (all in `output/`, tagged `Tau_[{TAU}]_{FIT_TAG}`):

- `comparison_violin_{config}_Tau_[N]_....png/.pdf` — subject-level r_FC / r_COVtau
  violin plots across all 8 tasks, for one config.
- `comparison_heatmap_summary_Tau_[N]_....png/.pdf` — task × config heatmap of group r
  (FC and COVtau), colored RdYlGn (0.6–1.0).
- `comparison_group_scatter_Tau_[N]_....png/.pdf` — r_FC vs r_COVtau (group) scatter.
- `comparison_summary_Tau_[N]_....csv` / `.md` — the generated report: group
  metrics per task and config, subject-level median [IQR] of r_FC and
  r_COVtau, best config per task, figure links.

**Best-config selection** (§5): per task, `groupby('task')` and
`idxmax(combined_group_r)`; with a single config it is trivial.

## 5. Requirement

Comparison notebook needs `GoF_LinHopf_analysis.ipynb` already run (papermill
loop or manual) for every desired TASK/CEFFNORM/FREQS_TYPE combo — it only
reads `.npz`, never touches raw `.mat` files.
