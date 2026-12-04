# Supplementary Note: null-model test for the antisymmetric FDT-violation component — Wake/Sleep (W, N3), dk62

This note documents an auxiliary analysis supporting the directed-coupling
result, for the wake (W) and N3-sleep conditions. It is adapted from the HCP
version of this stage (`../../neuro_HCP/06_null_distribution/`), whose
method it follows unchanged; what differs is the data (15 subjects per
condition, dk62, TR = 2 s, subject-specific run lengths) and the pipeline
layout described in Section 4.

## 1. Motivation

The central quantity is
$\mathbf{I}_\infty = \mathbf{I}_\infty^{\mathrm{sym}} + \mathbf{I}_\infty^{\mathrm{skew}}$,
the decomposition of the integral FDT-violation matrix into a symmetric
("magnitude") component and an antisymmetric ("directed") component. The
antisymmetric component is the one directionality claims are drawn from, and
it is small relative to the symmetric one. The question is whether this small
antisymmetric component reflects a genuine property of the dynamics, or
estimation noise from fitting a linear model to finite, noisy fMRI time series.
	
This analysis answers it by building an explicit null distribution for the
antisymmetric component under a system with no true directed structure, and
comparing it with the distribution observed in real data. It is self-contained
under this directory and does not modify anything elsewhere in the project.

## 2. Construction of the null model

For each subject, the fitted effective connectivity $\mathbf{C}_{\mathrm{eff}}$
— the sole source of directed structure in the model (Section 3) — is replaced
by its symmetric part,
$\mathbf{C}_{\mathrm{eff}}^{\mathrm{sym}} = \tfrac{1}{2}(\mathbf{C}_{\mathrm{eff}} + \mathbf{C}_{\mathrm{eff}}^\top)$.
The resulting system has zero true directed structure. A synthetic BOLD-like
time series is simulated from it (exact discrete-time sampling of the linear
SDE, not Euler–Maruyama) with the same noise amplitude, per-region frequency
and **run length as that real subject** (run lengths differ between subjects
in this dataset), and preprocessed with the identical chain used on the real
data (detrend → demean/z-score → 2nd-order Butterworth bandpass
0.008–0.08 Hz, `sosfiltfilt`, TR = 2 s). The real, unmodified two-stage fitting
procedure (group-level fit, then subject-level fit seeded from it) is then
applied to the synthetic data as though it were a recording. Any antisymmetric
component recovered is attributable to the estimation procedure alone.

## 3. Verification that the null is analytically silent

`1_Simulate_synthetic_data/verify_analytic_null_zero.py` evaluates
$\mathbf{I}_\infty^{\mathrm{skew}}$ in closed form (no simulation, no fitting)
from every real subject's fitted $\mathbf{C}_{\mathrm{eff}}$, $a$, $\sigma$ and
$\omega$, and from the same parameters with $\mathbf{C}_{\mathrm{eff}}$
symmetrized, using the primary analysis's own `construct_matrix_A` /
`compute_all_nodes` / `global_iv_fdt_metrics`.

**Result (2026-09-23, `Tau_[1]`, run on the earlier `nstarts_[20]` fits; the current fits use `nstarts_[10]`):** with the real asymmetric
$\mathbf{C}_{\mathrm{eff}}$ the skew RMS is of order $10^{-3}$; with the
symmetrized one it is at most $7.1\times10^{-15}$ (W) and $4.0\times10^{-15}$
(N3) over all 15 subjects of each condition — zero to floating-point precision.

So, first, the only source of directed structure is the asymmetry of the fitted
$\mathbf{C}_{\mathrm{eff}}$ (the per-region frequency block
$A_{xy} = -\mathrm{Diag}(\omega)$ is a rotation within each region's own
$(x_i, y_i)$ plane and adds no cross-region asymmetry to the observable block);
and second, the symmetrized null is silent by construction, so any nonzero
antisymmetric signal after simulation and refitting comes from the estimation
procedure.

## 4. Pipeline

Per condition (`COND` = `W` or `N3`):

| Step | Script | What it does |
|---|---|---|
| 0 | `1_Simulate_synthetic_data/verify_analytic_null_zero.py [COND ...]` | Analytic check of Section 3; once, not per run. |
| 1 | `1_Simulate_synthetic_data/simulate_null_hopf_full.py COND` | Symmetrizes each subject's real $\mathbf{C}_{\mathrm{eff}}$, simulates for that subject's own run length, preprocesses. Skips (and reports) any subject whose system is not Hurwitz-stable. |
| 2 | `1_Simulate_synthetic_data/write_null_freqs_full.py COND` | Gives each synthetic subject its real subject's fitted frequencies (symmetrizing does not change them), selected by `subject_ids`, not position. |
| 3 | `2_Ceff_fitting_Python_WakeSleep_dk62/null_full/setup_task_symlinks.py COND` | Links the synthetic TS/Freqs of the current `FIT_TAU` into the fitting workspace under the names the fitting scripts read. |
| 4a | `null_full/Ceff_fitting_group_WakeSleep_dk62_v6_full.py COND` | Group-level seed fit (Ceffnorm 1, 10 restarts). **The slow step:** ~20 min per restart measured on 2026-09-23, so ~3–4 h per condition. |
| 4b | `null_full/Ceff_fitting_subject_WakeSleep_dk62_v6_full.py COND` | Subject-level fits, seeded from 4a, in parallel (~1 min per subject and restart; the 15 subjects run concurrently). |
| 5 | `null_full/merge_and_cleanup.py COND` | Stacks the per-subject files into one, reloads it to check the count, then deletes the per-subject files. |
| 6 | `3_null_distribution/compute_null_ratios_full.py COND` | Recomputes skew/sym RMS from the null $\mathbf{C}_{\mathrm{eff}}$ and compares with the real distribution; writes a text report and arrays. |
| 7 | `3_null_distribution/plot_null_vs_real_full.py COND` | Four-panel figure from Step 6's arrays. |

`run_null.sh COND [COND ...]` runs Steps 1–7 for exactly the listed conditions
and stops at the first failing step:

```bash
cd 06_null_distribution
nohup bash run_null.sh W N3 > null.log 2>&1 &
grep "====" null.log          # start/done line per condition
```

**Prerequisites:** `../Hopf_params_subjects_WakeSleep/` holding the real merged
fits for the current `FIT_TAU`/`FIT_TAG`, the real preprocessed time series
(`fdt.config` `freqs` subtree, used for run lengths), and
`../FDT_Metrics_WakeSleep/Subjects/` from `04_compute_metrics` (Step 6 reads the
real skew/sym RMS from it).

### Fitting code, lag and restarts

- **Same fitting code as the real fits.** `null_full/` links `hopf_linfit_Ceff_sigma_v5.py`,
  `hopf_int.py` and `SC_dk62.mat` (via `2_Ceff_fitting_Python_WakeSleep_dk62/`)
  to the files in `00_TS_and_Hopf_parameters_WakeSleep_dk62/2_Ceff_fitting_Python_WakeSleep_dk62/`,
  and the two fitting scripts are copies of the real Wake/Sleep group/subject
  fits with the settings listed in their headers.
- **Lag and restarts follow `src/fdt/config.py`**: `FIT_TAU` (currently 1) and,
  for the subject fit, `FIT_NSTARTS` (currently 20); the group seed uses 10
  restarts (`FDT_FIT_NSTARTS_GROUP`), as the real group fit does. The null is
  therefore fitted exactly like the real fit it is compared against. Override
  for one run with `FDT_FIT_TAU=… FDT_FIT_NSTARTS=… bash run_null.sh …`.
- **Every file carries its lag.** Simulated TS and frequencies
  (`…_NULL_FULL_Tau_[τ]_…`), fits (`…_Tau_[τ]_…`) and the Step 6–7 outputs
  (`null_vs_real_{COND}_FULL_Tau_[τ]…`) are all tau-tagged, so runs at different
  lags never overwrite each other. The workspace links keep untagged names but
  point at the tagged files, and Steps 4a–4b refuse a link whose target is not
  tagged with their own `Tau`.
- **Resuming.** Step 4b skips subjects whose output file already exists, so an
  interrupted run can be restarted. It checks the filename only: if anything
  upstream changed, delete that condition's `Hopf_Params_Sub_*_{COND}_NULL_FULL_*`
  files first.

## 5. Interpretation of the output

### 5.1 Per-condition summary (`3_null_distribution/output/null_vs_real_{COND}_FULL_Tau_[τ]_nullnstarts_[N]_ratio_summary.txt`)

Written by `compute_null_ratios_full.py`; computed values only.

- **Null sample / Real {COND}.** The skew/sym ratio distributions of the
  synthetic (null) and real subjects.
- **Mann–Whitney U test (null < real, one-sided)** and **AUC** = P(real > null),
  for the raw ratio. With 15 subjects per arm the smallest attainable one-sided
  p-value is $1/\binom{30}{15}\approx6\times10^{-9}$.
- **Fraction of real subjects below the null median.**
- **Separation verdicts (SEPARATED / OVERLAP / UNEXPECTED).** Null range vs.
  the real interquartile range.
- **Null sym_RMS / real sym_RMS (same subject), paired median.** The denominator
  mismatch of Limitation 2.
- **Denominator-matched cross-check** (Limitation 2): the same statistics with
  null skew RMS divided by the same subject's real sym RMS, its AUC, and the
  **paired check** (fraction of null subjects below their own real subject's
  value; each null subject is built from one real subject, so the pairing is exact).
- **Run.** n per arm, tau, null restarts.

### 5.1b All-condition report (`3_null_distribution/output/06_null_distribution_report.md`)

Written by `3_null_distribution/make_report.py`, called at the end of
`run_null.sh`: one table over every condition with results, and the figures.

### 5.2 Figure (`null_vs_real_{COND}_FULL_Tau_[τ]_nullnstarts_[N]_figure.png/.pdf`)

- **Panel A.** Histograms of the raw skew/sym ratio, null (blue) vs. real
  (orange), log abscissa, medians dashed.
- **Panel B.** As A, with the denominator-matched ratio.
- **Panel C.** Skew RMS vs. sym RMS for both arms, showing the denominator shift.
- **Panel D.** Each null subject's denominator-matched value against its own
  real subject's value (log–log, identity line); the fraction below the line
  is in the title.

## 6. Limitations

1. **Small cohort.** 15 subjects per condition limit the Mann–Whitney
   resolution (Section 5.1). Report the paired fraction and the
   denominator-matched comparison alongside the p-value.
2. **The sym RMS denominator is not matched between the null and real fits.**
   Each summary file reports the factor. Part of the separation in
   the raw ratio (Panel A) can come from this denominator difference; the
   denominator-matched comparison (null skew RMS / the same subject's real sym
   RMS, Panel B) removes it.
3. **The null model is correctly specified by construction.** The synthetic
   data come from exactly the linear Hopf model the fitter assumes, whereas real
   BOLD contains measurement noise, physiological artifacts and dynamics outside
   this model class. The null therefore likely understates the estimation noise
   of the real fits: it is a best-case, lower-bound noise floor. This acts in the
   opposite direction to Limitation 2; the two have not been jointly quantified
   and should be reported as separate caveats.

## 7. Results

Generated by code, not kept in this file: the per-condition summaries and the
all-condition report (Section 5).

## 8. Directory structure

```
06_null_distribution/
├── README_null-test.md
├── run_null.sh                              # Steps 1–7 for the listed conditions
├── 1_Simulate_synthetic_data/
│   ├── verify_analytic_null_zero.py         # Step 0
│   ├── simulate_null_hopf_full.py           # Step 1
│   ├── write_null_freqs_full.py             # Step 2
│   └── output/                              # TS_prepro_/Freqs_{COND}_NULL_FULL_Tau_[τ]_…_dk62.mat
├── 2_Ceff_fitting_Python_WakeSleep_dk62/
│   ├── hopf_int.py, hopf_linfit_Ceff_sigma_v5.py, SC_dk62.mat   # links to the real fitting code (00_…)
│   └── null_full/                           # fitting workspace
│       ├── setup_task_symlinks.py           # Step 3
│       ├── Ceff_fitting_group_WakeSleep_dk62_v6_full.py     # Step 4a
│       ├── Ceff_fitting_subject_WakeSleep_dk62_v6_full.py   # Step 4b
│       ├── merge_and_cleanup.py             # Step 5
│       └── (links: hopf_*.py, SC_dk62.mat, TS_prepro_/Freqs_{COND}_NULL_FULL_dk62.mat)
└── 3_null_distribution/
    ├── compute_null_ratios_full.py          # Step 6
    ├── plot_null_vs_real_full.py            # Step 7
    └── output/
```
