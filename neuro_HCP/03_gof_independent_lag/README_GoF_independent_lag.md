# Independent-Lag GoF Test for Linear Hopf Model — HCP dk62

Docs for `compute_independent_lag_gof.py` (per-subject independent-lag GoF) and
`plot_independent_lag_comparison.py` / `plot_independent_lag_heatmap.py`
(fitting-lag vs. independent-lag comparison plots).

Companion to [`02_gof_fixed_lag/README_GoF_LinHopf.md`](../02_gof_fixed_lag/README_GoF_LinHopf.md)
(the fitting-lag GoF this test validates against).

## 1. Why this exists

The Ceff-fitting pipeline optimises the coupling matrix to match empirical
FC (lag 0) **and** lagged covariance at a single fitting lag
(`FIT_TAU` in `src/fdt/config.py`). Both `r_FC` and `r_COVtau` reported by the fixed-lag
GoF are therefore in-sample: the fit was explicitly pushed to make them
high, so a high value there confirms the optimiser converged, not that the
linear model captures real temporal structure beyond what it was told to
match.

This test computes `r_COVtau` at an **independent lag** (`INDEP_TAU` in
`src/fdt/config.py`, fixed at 1 TR so fits at different lags stay comparable) that the fit never saw. The model side is free (analytic, no refit);
the empirical side is computed directly from the real preprocessed BOLD
time series. This is the one number in the whole GoF report that could
actually fail.

**Literature context** (checked before building this): the two papers
closest to this exact method — Deco et al. 2023 (Phys. Rev. E 108, 064410,
the direct precursor of this manuscript's FDT framework) and Ponce-Alvarez
& Deco 2024 (Sci. Rep. 14, 2615, the linear Hopf approximation) — report
**no** independent-lag validation and **no** per-subject GoF distribution,
only a single group-level fit-quality number. Gilson et al. 2016 (PLOS
Comput. Biol. 12, e1004762), the foundational paper this two-target
(FC + lagged-covariance) fitting approach descends from, does check
error across a range of lags beyond the estimation lag — the closest
precedent for what this test does, though not via a fully independent
dataset. This test exceeds current-lineage convention, matching the
foundational paper's spirit instead.

## 2. Inputs

Per-task real preprocessed time series (`HCP_dk62_TS_prepro/`, symlinks
into the local data store — same 968-subject cohort, same order, as the
Hopf-params files):

```
TS_prepro_{TASK}_dk62.mat
```

Fields: `ts_task_prepro` (968×62×T, T = per-task run length in TRs),
`subject_ids` (968,), `prepro_readme` (documents the preprocessing chain —
detrend → demean/z-score → 2nd-order Butterworth bandpass 0.008–0.08 Hz,
SOS, `sosfiltfilt`, TR=0.72s — verified to match `FILTER_PIPELINE_NOTES.md`
exactly).

Per-task already-fitted Hopf parameters (`../Hopf_params_subjects_dk62/`,
same files the fixed-lag GoF reads):

```
Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat
```

Fields used: `Ceff_sub`, `a_sub`, `sigma_sub`, `f_diff_sub` (968×62 or
968×62×62) — the already-fitted parameters, reused as-is, **no refitting**.

Subject alignment between the two sources is asserted at load time
(`subject_id` / `subject_ids` must match exactly; they do, for all 8
tasks).

## 3. Method (`compute_independent_lag_gof.py`)

Computed per subject, per task, both restricted to the observable
(BOLD/x) 62×62 block:

- **Empirical** `COV(tau=1)`: exact replica of
  `hopf_linfit_Ceff_sigma_v5.py`'s own empirical-covariance construction —
  same edge trim (`ts[:, 9:-10]`, matching MATLAB `10:end-10`), same lag
  construction (`COVtau[i,j] = E[x_i(t+tau) x_j(t)]`, divided by `T` not
  `T-1`), same normalisation (by lag-0 std, `sqrt(diag(cov0))` outer
  product) — evaluated at `INDEP_TAU` instead of `FIT_TAU`.
- **Model** `COV(tau=1)`: analytic, no simulation, no refit —
  `construct_matrix_A`/`solve_Vinf_from_Lyapunov` (same functions used
  throughout `FDT_Calculations_HCP`, imported from the parent directory)
  build $\Gamma$ and the stationary $2N\times2N$ covariance $V_\infty$ from
  the already-fitted parameters, then
  $\mathrm{COV}(\tau) = \exp(\tau\cdot TR\cdot\mathbf A)\,V_\infty$
  (same propagator as `hopf_int.py`/`hopf_linfit_Ceff_sigma_v5.py`'s
  `COVtausim_full`), normalised by the model's own lag-0 std.
- **r_COVtau_indep** per subject: Pearson correlation over the full
  off-diagonal (`functions_STAT_gof_metrics_v1.full_offdiag_mask(62)`,
  `N(N-1)=3782` entries, diagonal excluded, both triangles included — same
  convention as `02_gof_fixed_lag`, harmonized 2026-09-03). Previously
  upper-triangle-only; COVtau is a lagged, generally asymmetric covariance,
  so that discarded half the matrix — see
  `02_gof_fixed_lag/README_GoF_LinHopf.md` §2 for the full rationale and
  literature check.

**Validation of the formulas.** Running the same code at the fitting lag
must reproduce `02_gof_fixed_lag`'s own `r_COVtau_sub` for the same
subjects; this is how the empirical and model constructions here were
checked against the fitting code. Re-run it after any change to either.

## 4. Outputs

All tagged with the fit (`Tau_[{FIT_TAU}]`, `{FIT_TAG}`), so fits at different
lags write side by side.

- `output/independent_lag_{TASK}_Tau_[N]_{FIT_TAG}.npz` — `task`, `tau_fit`,
  `tau_indep`, `subject_id`, `r_covtau_indep_sub` (n subjects). One per task.
- `output/comparison_violin_fitlag_vs_independent_Tau_[N]_{FIT_TAG}.png/.pdf` —
  per-task subject distributions, fitting lag (red) vs. independent lag
  (green), same violin style as `02_gof_fixed_lag`'s `comparison_violin_*`.
- `output/comparison_heatmap_fitlag_vs_independent_Tau_[N]_{FIT_TAG}.png/.pdf` —
  rows = tasks, columns = {fitting lag, independent lag}, cell value =
  subject-level median `r_COVtau`; `imshow`, RdYlGn, fixed range [0, 1].
- `output/03_gof_independent_lag_report.md` — the generated report (below).

## 5. Results

Generated by code: `output/03_gof_independent_lag_report.md` (`make_report.py`,
the last step of `run_stage.sh`) — per task, subject median [IQR] at both
lags, the paired difference, and the figures. This file describes the method only.

## 6. How to run

```bash
./run_stage.sh     # compute_independent_lag_gof.py -> both plots -> make_report.py
```

**Prerequisite:** `../Hopf_params_subjects_dk62/` (fitting-lag GoF) and
`../02_gof_fixed_lag/output/` (for the fitting-lag
`r_COVtau_sub` arrays the plots compare against) must already exist —
for the current `FIT_TAU`/`FIT_TAG`.

## 7. Configuration reference

| Variable | Value | Meaning |
|---|---|---|
| `FIT_TAU` | from `src/fdt/config.py` | The lag the Ceff fit already targets (read, not recomputed). |
| `INDEP_TAU` | from `src/fdt/config.py` (1) | Independent lag, never seen by the fit. |
| `TR` | `0.72` s | HCP repetition time. |
| `GCONST` | `1.0` | Fixed global-coupling constant throughout this project. |
| `NPARCELS` | `62` | DK62 parcellation. |
