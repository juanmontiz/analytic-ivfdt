# Independent-Lag GoF Test for Linear Hopf Model — Wake/Sleep, DK62

Docs for `compute_independent_lag_gof.py` (per-subject independent-lag GoF) and
`plot_independent_lag_comparison.py` / `plot_independent_lag_heatmap.py`
(fitting-lag vs. independent-lag comparison plots). Adapted from the HCP version
of this stage (`../../neuro_HCP/03_gof_independent_lag/`).

Companion to [`02_gof_fixed_lag/README_GoF_LinHopf.md`](../02_gof_fixed_lag/README_GoF_LinHopf.md)
(the fitting-lag GoF this test validates against).

## 1. Why this exists

The Ceff-fitting pipeline optimises the coupling matrix to match empirical
FC (lag 0) **and** lagged covariance at a single fitting lag
(`TAU_FIT = fdt.config.FIT_TAU`, currently 1 TR = 2.08 s). Both `r_FC` and
`r_COVtau` reported by the fixed-lag GoF are therefore in-sample: the fit was
explicitly pushed to make them high, so a high value there confirms the
optimiser converged, not that the linear model captures real temporal
structure beyond what it was told to match.

This test computes `r_COVtau` at an **independent lag**
(`TAU_INDEP = fdt.config.INDEP_TAU`, currently 2 TR ≈ 4.2 s) that the fit never
saw. The model side is free (analytic, no refit); the empirical side is
computed directly from the real preprocessed BOLD time series. This is the one
number in the whole GoF report that could actually fail.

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

Per-condition preprocessed time series, read through `fdt.config`'s `freqs`
data subtree (`00_TS_and_Hopf_parameters_WakeSleep_dk62/1_Freqs_Python_WakeSleep_dk62/`):

```
TS_prepro_{W,N3}_dk62.mat
```

Fields: `ts_task_prepro` — a MATLAB cell array, shape (1, n_sub), one
(62, T_s) array per subject, with **different run lengths per subject**
(`ts_lengths`); `removed_subjects`; `prepro_readme` (detrend → demean/z-score →
2nd-order Butterworth bandpass 0.008–0.08 Hz, SOS, `sosfiltfilt`, TR = 2.08 s).
There is no `subject_ids` field.

Per-condition already-fitted Hopf parameters (`../Hopf_params_subjects_WakeSleep/`,
links to the merged fits in `00_…/2_Ceff_fitting_Python_WakeSleep_dk62/`):

```
Hopf_Params_Subjects_{W,N3}_Ceffnorm_[1]_Tau_[FIT_TAU]_Freqs_[subject]_{FIT_TAG}_dk62.mat
```

Fields used: `Ceff_sub`, `a_sub`, `sigma_sub`, `f_diff_sub`, `subject_id` —
the already-fitted parameters, reused as-is, **no refitting**.

Subject alignment: the fit records `subject_id` as the position of the subject
in the time-series cell array (0 … n−1). The script asserts that the fit has as
many subjects as the cell array and that `subject_id == 0 … n−1`.

## 3. Method (`compute_independent_lag_gof.py`)

Computed per subject, per condition, both restricted to the observable
(BOLD/x) 62×62 block:

- **Empirical** `COV(tau)`: exact replica of `hopf_linfit_Ceff_sigma_v5.py`'s
  own empirical-covariance construction — same edge trim (`ts[:, 9:-10]`,
  matching MATLAB `10:end-10`), same lag construction
  (`COVtau[i,j] = E[x_i(t+tau) x_j(t)]`, divided by `T` not `T-1`), same
  normalisation (by lag-0 std) — evaluated at `TAU_INDEP` instead of `TAU_FIT`.
- **Model** `COV(tau)`: analytic, no simulation, no refit —
  `construct_matrix_A` / `solve_Vinf_from_Lyapunov` (from `fdt.ivfdt_metrics`)
  build $\Gamma$ and the stationary $2N\times2N$ covariance $V_\infty$ from the
  fitted parameters, then $\mathrm{COV}(\tau) = \exp(\tau\cdot TR\cdot\mathbf A)\,V_\infty$,
  normalised by the model's own lag-0 std.
- **r_COVtau_indep** per subject: Pearson correlation over the full
  off-diagonal (`fdt.gof_metrics.full_offdiag_mask(62)`, N(N−1) = 3782 entries,
  both triangles — same convention as `02_gof_fixed_lag`).

**Verified (2026-09-23):** run at `tau = TAU_FIT = 1`, the script reproduces
`02_gof_fixed_lag`'s in-sample `r_COVtau_sub` for every subject (max
difference 9e-9 for W, 2e-9 for N3), so its empirical and model formulas are
the fitting code's, not a reimplementation.

## 4. Outputs

- `output/independent_lag_{COND}_Tau_[FIT_TAU]_{FIT_TAG}.npz` — `task`,
  `tau_fit`, `tau_indep`, `subject_id`, `r_covtau_indep_sub` (n_sub,). One per
  condition.
- `output/comparison_violin_fitlag_vs_independent_Tau_[FIT_TAU]_{FIT_TAG}.png/.pdf` —
  fitting lag (red) vs. independent lag (green), per condition.
- `output/comparison_heatmap_fitlag_vs_independent_Tau_[FIT_TAU]_{FIT_TAG}.png/.pdf` —
  rows = conditions, columns = {fitting lag, independent lag}, cell = subject-level
  median `r_COVtau`. Colour scale fixed at [0, 1].
- `output/03_gof_independent_lag_report.md` — the generated report (below).

## 5. Results

Generated by code: `output/03_gof_independent_lag_report.md` (`make_report.py`,
the last step of `run_stage.sh`) — per condition, subject median [IQR] at both
lags, the paired difference, and the figures. This file describes the method only.

The held-out lag here (`INDEP_TAU` = 2 TR ≈ 4.2 s) is *longer* than the fitted one
(2.08 s), unlike HCP where it is shorter; a lower correlation at the held-out lag is
therefore expected from autocorrelation decay alone.

## 6. How to run

```bash
./run_stage.sh     # compute_independent_lag_gof.py -> both plots -> make_report.py
```

**Prerequisites:** `../Hopf_params_subjects_WakeSleep/` holding the merged fits
for the current `FIT_TAU`/`FIT_TAG`, and `../02_gof_fixed_lag/output/GoF_{COND}_*.npz`
(the fitting-lag `r_COVtau_sub` arrays the plots compare against).

## 7. Configuration reference

| Variable | Value | Meaning |
|---|---|---|
| `TAU_FIT` | `fdt.config.FIT_TAU` (1) | The lag the Ceff fit already targets (read, not recomputed). |
| `TAU_INDEP` | `fdt.config.INDEP_TAU` (2) | Independent lag, never seen by the fit. |
| `TR` | `2` s | Wake/Sleep repetition time as set in `compute_independent_lag_gof.py` (the acquisition TR used by the fitting scripts is 2.08 s). |
| `GCONST` | `1.0` | Fixed global-coupling constant throughout this project. |
| `NPARCELS` | `62` | DK62 parcellation (62 cortical regions). |
| `TASKS` | `['W', 'N3']` | Conditions (wake, N3 sleep). |
