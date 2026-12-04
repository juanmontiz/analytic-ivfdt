# GoF (Goodness-of-Fit) for Linear Hopf Model — Wake/Sleep, DK62

Docs for `GoF_LinHopf_analysis.ipynb` (per-config GoF),
`GoF_LinHopf_comparison.ipynb` (cross-condition comparison) and
`GoF_batch_run_analysis.py` (papermill loop over conditions). Adapted from the
HCP version of this stage (`../../neuro_HCP/02_gof_fixed_lag/`).

**Note:** both `r_FC` and `r_COVtau` reported here are in-sample — the fit
was optimised to match exactly these two quantities at the fitting lag
(`fdt.config.FIT_TAU`, currently 1 TR = 2.08 s). See
[`../03_gof_independent_lag/README_GoF_independent_lag.md`](../03_gof_independent_lag/README_GoF_independent_lag.md)
for the out-of-sample check (an independent lag the fit never saw).

## 1. Inputs

Per-config merged fit file, read from `../Hopf_params_subjects_WakeSleep/`
(links to the merged fits in
`00_TS_and_Hopf_parameters_WakeSleep_dk62/2_Ceff_fitting_Python_WakeSleep_dk62/`):

```
Hopf_Params_Subjects_{COND}_Ceffnorm_[{CN}]_Tau_[{TAU}]_Freqs_[{FREQS}]_{FIT_TAG}_dk62.mat
```

Config axes:
- `TASK` (condition): `W` (wake), `N3` (N3 sleep)
- `CEFFNORM`: 0 (unnormalized) or 1 (normalized, maxC=0.2) — only 1 is run
- `FREQS_TYPE`: `group` (group-avg freq) or `subject` (per-subject freq) — only `subject` is run
- `TAU`: fitting lag in TRs, from `fdt.config.FIT_TAU` (currently 1; TR = 2.08 s)
- `FIT_TAG`: fit generation, from `fdt.config` (currently `nstarts_[10]_loss_[mse_norm]`)

Per subject, the file holds `FCemp_sub`/`FCsim_sub`, `COVtauemp_sub`/`COVtausim_sub`
(NSUB×62×62 each), per-iteration error traces
`error_iter_sub`, `error_iter_FC_sub`, `error_iter_COVtau_sub`, and `subject_id`
(the subject's position in the time-series file, 0 … NSUB−1). NSUB = 15 per
condition.

Configuration cell (§2 of the analysis notebook): `PARC = 'dk62'`,
`N_NODES = 62`, `TR = 2.08`, `DATA_DIR = ../Hopf_params_subjects_WakeSleep/`.

## 2. GoF metrics (analysis notebook, §3)

Computed over the **full off-diagonal** (`fdt.gof_metrics.full_offdiag_mask`,
N(N−1) = 3782 entries for N = 62, diagonal excluded, both triangles included),
for both FC and COVtau, and uniformly for r/MSE/RMSE. FC is symmetric, so this
is equivalent to the upper triangle for FC. COVtau is a lagged covariance and
generally *not* symmetric — $\mathrm{Cov}(x_i(t),x_j(t+\tau)) \neq
\mathrm{Cov}(x_j(t),x_i(t+\tau))$ — so an upper-triangle-only metric would
discard half of it. This matches the goodness-of-fit convention of the
linear-Hopf reference (Ponce-Alvarez & Deco, *Sci Rep* 2024), whose lagged-case
metric (R²/Frobenius-norm relative error) is full-matrix. Full rationale in
`src/fdt/gof_metrics.py`'s module docstring.

- **Pearson r**: `pearson_r_masked(emp, sim, MASK)` (`fdt.gof_metrics`).
  The per-subject batch version (`pearson_r_batch_masked`) computes the
  correlation for all subjects at once via manual centering/dot-product.
- **MSE**: `mean((emp - sim)**2)`, over the same off-diagonal mask.
- **RMSE**: `sqrt(MSE)`.

Applied at two levels:
- **Group-level**: emp/sim matrices averaged across subjects first
  (`nanmean` over the subject axis), then r/MSE/RMSE computed once on the
  group-mean matrices.
- **Subject-level**: r/MSE/RMSE computed per subject, then distribution
  stats (mean, std, median, 5/25/75/95th percentile) taken across subjects.
  Subjects with NaN r_FC or r_COVtau are excluded from the valid set.

**Combined r** per subject = `(r_FC + r_COVtau) / 2`, used to rank
best/median/worst-fit subjects (§12) and to pick the winning config per
condition in the comparison notebook.

**Convergence** (§5, §10): `error_iter_*_sub` are NaN-padded after each
subject's fit stops, so the final error is taken per subject at its last
finite checkpoint and averaged over subjects. The report also gives the
number of subjects whose fit reached the checkpoint cap.

## 3. Analysis notebook outputs (per config)

Tag: `GoF_{COND}_Ceffnorm[{CN}]_Tau[{TAU}]_Freqs[{FREQS}]_{FIT_TAG}`

- `output/{tag}.md` — report: group + subject metrics tables, embedded
  figures (base64 + file link).
- `output/{tag}.npz` — all scalars/arrays: group r/MSE/RMSE, error
  traces, per-subject r_FC/r_COVtau/rmse/mse arrays, `combined_r_sub`,
  `subject_id`. This is what the comparison notebook and the
  `../03_gof_independent_lag/` plots consume.
- `output/figures/{tag}_*.png/.pdf`:
  - `convergence_group` — semilogy MSE vs iteration (total/FC/COVtau)
  - `scatter_group` — hexbin emp vs sim, FC and COVtau, with r/RMSE annotation
  - `heatmaps_group` — emp/sim/diff matrices for FC and COVtau
  - `distributions_sub` — KDE+rug of r_FC, r_COVtau, RMSE_FC, RMSE_COVtau
    across subjects
  - `examples_sub` — hexbin emp vs sim for best/median/worst subject (by
    combined r)
  - `convergence_sub` — mean±1SD error trace across subjects

Run once per condition: set `TASK` in the parameters cell (tagged for
papermill injection) and run all, or run `GoF_batch_run_analysis.py`, which
loops over `TASKS = ['W', 'N3']` with `CEFFNORM = [1]`, `FREQS_TYPE = ['subject']`.

## 4. Comparison notebook (cross-condition)

Only `Ceffnorm = 1` (normalized) with `Freqs_type = 'subject'` is run, so the
comparison notebook loads one `.npz` per condition (W, N3) at that single
config and builds one DataFrame (`df`), one row per condition, columns = group
r/MSE/RMSE + subject-level mean±std. The code still supports a wider
CEFFNORM/FREQS_TYPE sweep; to use it, re-run `GoF_batch_run_analysis.py` with
wider lists first.

Outputs (all in `output/`, tagged `Tau_[{TAU}]_{FIT_TAG}`):

- `comparison_violin_CN1_subject_Tau_[N]_{FIT_TAG}.png/.pdf` — subject-level
  r_FC / r_COVtau violin plots per condition.
- `comparison_heatmap_summary_Tau_[N]_{FIT_TAG}.png/.pdf` — condition × config heatmap
  of group r (FC and COVtau), colored RdYlGn (0.6–1.0).
- `comparison_group_scatter_Tau_[N]_{FIT_TAG}.png/.pdf` — r_FC vs r_COVtau (group)
  scatter, marker = condition.
- `comparison_summary_Tau_[N]_{FIT_TAG}.csv` / `.md` — the generated report:
  group metrics, subject-level median [IQR] of r_FC and r_COVtau, figure links,
  and a "best config per condition" table, ranked by combined group r =
  `(r_FC_group + r_COVtau_group)/2`. With a single config run, the "best
  config" selection is trivial.

## 5. Results

Generated by code, not kept in this file: the per-condition GoF reports
(`output/GoF_{COND}_....md`) and the comparison summary (`output/comparison_summary_Tau_[N]_....md`).

## 6. Requirement

The comparison notebook needs `GoF_LinHopf_analysis.ipynb` already run
(papermill loop or manual) for every condition/config it compares — it only
reads the `.npz` files, never the raw `.mat` files.
