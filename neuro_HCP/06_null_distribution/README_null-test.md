# Supplementary Note: null-model test for the antisymmetric FDT-violation component

This note documents an auxiliary analysis supporting the manuscript's
directed-coupling result. It is intended to be read alongside the main text
and Supplementary Material, and follows their notation.

## 1. Motivation

The central quantity of the manuscript is
$\mathbf{I}_\infty = \mathbf{I}_\infty^{\mathrm{sym}} + \mathbf{I}_\infty^{\mathrm{skew}}$,
the decomposition of the integral FDT-violation matrix into a symmetric
("magnitude") component and an antisymmetric ("directed") component. The
antisymmetric component is the quantity from which directionality claims are
drawn (network $A$ driving network $B$ rather than the reverse). It is small
relative to the symmetric component in every condition reported. A natural
question is whether this small antisymmetric component reflects a genuine
property of the underlying dynamics, or whether it is attributable to
estimation noise incurred when fitting a linear dynamical model to finite,
noisy fMRI time series.

This analysis addresses that question by constructing an explicit null
distribution for the antisymmetric component under a system with no true
directed structure, and comparing it to the distribution observed in real
data. It is a self-contained pipeline under this directory
(`06_null_distribution/`) and does not modify any file elsewhere in the
repository.

## 2. Construction of the null model

For each subject, we take the fitted effective connectivity matrix
$\mathbf{C}_{\mathrm{eff}}$ — the sole source of directed structure in the
model, as established in Section 3 — and replace it with its symmetric part,
$\mathbf{C}_{\mathrm{eff}}^{\mathrm{sym}} = \tfrac{1}{2}(\mathbf{C}_{\mathrm{eff}} + \mathbf{C}_{\mathrm{eff}}^\top)$.
By construction, the resulting system has zero true directed structure. We
simulate a synthetic BOLD-like time series from this symmetrized system,
using the same noise amplitude, per-region frequency, and run length as the
corresponding real subject, and apply the identical preprocessing chain used
on real data. We then apply the real, unmodified two-stage fitting procedure
(group-level fit followed by subject-level fit) to this synthetic data, as
though it were an empirical recording. Any antisymmetric component recovered
from this refit is attributable to the estimation procedure alone, since the
generative system had none. Comparing the resulting null distribution to the
real-data distribution establishes whether the observed antisymmetric signal
exceeds this noise floor.

## 3. Verification that the null is analytically silent

Before constructing the null distribution, we verified directly
(`1_Simulate_synthetic_data/verify_analytic_null_zero.py`) that symmetrizing
$\mathbf{C}_{\mathrm{eff}}$ yields an antisymmetric component that is exactly
zero in closed form, not merely small. Using a real subject's fitted
$\mathbf{C}_{\mathrm{eff}}$, $a$, $\sigma$, and $\omega$, we construct
$\mathbf{\Gamma}_H$ via `construct_matrix_A` — the same function used in the
primary analysis — and evaluate $\mathbf{I}_\infty^{\mathrm{skew}}$
analytically, without simulation or fitting. With the real, asymmetric
$\mathbf{C}_{\mathrm{eff}}$, the resulting skew RMS is of order $10^{-3}$.
With $\mathbf{C}_{\mathrm{eff}}$ replaced by its symmetric part, the skew RMS
is $\sim 10^{-15}$, i.e. zero to floating-point precision.

This result establishes two points. First, the sole source of directed
structure in the model is the asymmetry of the fitted $\mathbf{C}_{\mathrm{eff}}$;
the per-region oscillation frequency, entering via the
$A_{xy} = -\mathrm{Diag}(\omega)$ block, contributes no cross-region
asymmetry of its own, since it corresponds to a self-contained rotation
within each region's own $(x_i, y_i)$ subspace that vanishes exactly upon
projection onto the observable (real) block. Second, symmetrizing
$\mathbf{C}_{\mathrm{eff}}$ produces a null model that is silent by
construction: the analytic contribution is exactly zero, so any nonzero
antisymmetric signal recovered after simulation and refitting is
attributable entirely to the estimation procedure.

## 4. Pipeline

All scripts are located under this directory
(`06_null_distribution/`). Two implementations are provided: a
ten-subject pilot (unsuffixed filenames, e.g. `simulate_null_hopf.py`),
which was developed and reviewed first (and was re-run on 2026-09-08 against
the NEW `nstarts_[10]` parameter fits, so it is no longer frozen), and a
full-cohort,
task-general implementation (`_full` suffix, e.g.
`simulate_null_hopf_full.py`), generalized subsequently and used for all
results reported here.

| Step | Script | Description |
|---|---|---|
| 0 | `1_Simulate_synthetic_data/verify_analytic_null_zero.py` | Analytic verification described in Section 3; performed once, not part of the per-task procedure. |
| 1 | `1_Simulate_synthetic_data/simulate_null_hopf_full.py [TASK]` | Symmetrizes each subject's fitted $\mathbf{C}_{\mathrm{eff}}$ and generates a synthetic time series by exact discrete-time sampling of the linear SDE (propagator $\Phi = \exp(-\mathbf{\Gamma}_H \cdot TR)$; innovation covariance $\mathbf{V}_\infty - \Phi \mathbf{V}_\infty \Phi^\top$, sampled via Cholesky decomposition — exact for a linear SDE, not an Euler–Maruyama approximation). Applies the same preprocessing chain as the real data (detrend, demean/z-score, Butterworth bandpass 0.008–0.08 Hz; see `FILTER_PIPELINE_NOTES.md` in the main pipeline's `1_Freqs_Python_HCP_dk62/`). Run length $T$ is looked up from a hardcoded table (verified against real data shapes during the move to self-containment); subject count is read from the loaded params file's own shape. |
| 2 | `1_Simulate_synthetic_data/write_null_freqs_full.py [TASK]` | Supplies each subject's real fitted per-region frequency directly, bypassing PSD-based frequency estimation, since symmetrizing $\mathbf{C}_{\mathrm{eff}}$ does not alter frequency. Subjects are selected by the identifiers retained in Step 1, not by position, to preserve correct subject correspondence if any subject is excluded. |
| 3 | `2_Ceff_fitting_Python_HCP_dk62/null_full/setup_task_symlinks.py [TASK]` | Links the synthetic time-series and frequency files for the specified task into the shared fitting workspace `null_full/`, under the untagged names the fitting scripts read, pointing at the simulation outputs for the current `FIT_TAU` (`TS_prepro_{TASK}_NULL_FULL_Tau_[N]_dk62.mat`, `Freqs_{TASK}_NULL_FULL_Tau_[N]_TS_prepro_dk62.mat`). Filenames are task-tagged, so multiple tasks may coexist in this workspace without collision; Steps 4a–4b refuse a link whose target is not tagged with their own `Tau`. |
| 4a | `null_full/Ceff_fitting_group_HCP_v6_full.py [TASK]` | Group-level fit, using an unmodified copy of the primary fitting script (`../Ceff_fitting_group_HCP_v6.py`), restricted to the specified task. Confirmed identical to the original script apart from task-arg parsing/`HCP_TASKS` (task selection) plus two further narrowings not about task selection: `CNORM_SET = [True, False] -> [True]` (drops the unnormalized-Ceff variant) and, in the subject-level sibling script, `PARAMETERS_SET = ["group", "subject"] -> ["subject"]`. None of these change the reported analysis (outputs are consistently tagged `Ceffnorm_[1]`), but the diff is more than just task selection. |
| 4b | `null_full/Ceff_fitting_subject_HCP_v6_full.py [TASK]` | Subject-level fit, seeded from the Step 4a group fit, following the same procedure used in the primary analysis. This is the computationally dominant step, requiring approximately 35–50 minutes for 968 subjects distributed across 20 parallel workers. |
| 5 | `null_full/merge_and_cleanup.py [TASK]` | Consolidates the individual per-subject output files into a single file, `Hopf_Params_Subjects_{TASK}_NULL_FULL_...mat` (adapted from `../_merge_subjects_nstarts.py`). The merged file is reloaded and its subject count verified before the individual files — which are not tracked under version control — are deleted. |
| 6 | `3_null_distribution/compute_null_ratios_full.py [TASK]` | Recomputes $\mathbf{I}_\infty^{\mathrm{skew}}$ and $\mathbf{I}_\infty^{\mathrm{sym}}$ from the refit $\mathbf{C}_{\mathrm{eff}}$ using the same closed-form procedure as the primary analysis, compares the resulting distribution to the real-data distribution, and writes a summary report together with the underlying arrays. |
| 7 | `3_null_distribution/plot_null_vs_real_full.py [TASK]` | Generates a four-panel figure from the Step 6 output, formatted with the manuscript's shared plotting style (`plot_config.py`). |

The `TASK` argument defaults to `REST1` and accepts any of the eight HCP
conditions: `REST1, EMOTION, GAMBLING, LANGUAGE, MOTOR, RELATIONAL, SOCIAL, WM`.

### Which fitting lag this arm uses

Every script in the live (`*_full`) path takes its lag and restart count from
`fdt.config` (`FIT_TAU`, `FIT_NSTARTS`), overridable with `FDT_FIT_TAU` /
`FDT_FIT_NSTARTS`. Export them once and the whole chain follows — the synthetic
data is generated from the fits at that lag, the null's own Ceff is fitted at
that lag, and every output filename carries `Tau_[N]` -- simulated time series
and frequencies (Steps 1–2), fits (4a–5), and the ratio summary, arrays and
figure (6–7) -- so a tau=3 run cannot overwrite the tau=2 null. (Until
2026-09-23 Steps 1–2 and 6–7 were *not* tau-tagged; files from before then were
renamed to their verified lag.)

**Set `FDT_FIT_NSTARTS` and `--null-nstarts` explicitly.** The subject-level fit
and `merge_and_cleanup.py` default to 1 restart when `FDT_FIT_NSTARTS` is unset
(not to `fdt.config`'s 10), and Steps 6–7 default to `--null-nstarts 1`.

```bash
export FDT_FIT_TAU=3 FDT_FIT_NSTARTS=10     # subject-level restarts: 1, 10, or 20
```

**`FDT_FIT_NSTARTS` is subject-level only.** The group seed is a separate axis,
fixed at 10 restarts (`FDT_FIT_NSTARTS_GROUP`, default 10) regardless of which
subject-level sweep point is running — matching the real pipeline, where group
fitting is never swept. Run the group fit (Step 4a) **once** per tau, and all
three subject-level runs (`FDT_FIT_NSTARTS`=1, 10, 20) will find it, since its
filename tag depends only on `FDT_FIT_NSTARTS_GROUP`. Coupling both to the same
variable was tried and reverted: it would have refitted a fresh group seed per
sweep point and broken `compare_null_nstarts_1_vs_10.py`, whose whole premise is
that only the subject-level Ceff differs between the arms being compared.

Two things this does **not** cover:

- The null arm needs its **own Ceff fitting run** at the new lag (Steps 4a–4b).
  It is not a re-analysis of existing fits. At tau=3 the subject-level fit takes
  about 7 h per task for the full cohort (20 workers), about 45 min with
  `--n-subjects 100`.
- The REST1-only pilot scripts (`simulate_null_hopf.py`, `write_null_freqs.py`,
  `verify_analytic_null_zero.py`, `null_pilot/`) stay pinned to the 2026-07-29
  pilot's parameters and are deliberately not wired to `FIT_TAU`.

### Procedure for a given task

```bash
cd FDT_Neuro_LinHopf_HCP/06_null_distribution
export FDT_FIT_TAU=3 FDT_FIT_NSTARTS=10 FDT_FIT_NSTARTS_GROUP=10
python 1_Simulate_synthetic_data/simulate_null_hopf_full.py TASK
python 1_Simulate_synthetic_data/write_null_freqs_full.py TASK
python 2_Ceff_fitting_Python_HCP_dk62/null_full/setup_task_symlinks.py TASK
cd 2_Ceff_fitting_Python_HCP_dk62/null_full
python Ceff_fitting_group_HCP_v6_full.py TASK      # ~30 s at tau=2, ~4.5 min at tau=3; once per task and tau
python Ceff_fitting_subject_HCP_v6_full.py TASK    # 968 subjects: ~35-50 min at tau=2, ~7 h at tau=3
python merge_and_cleanup.py TASK
cd ../..
python 3_null_distribution/compute_null_ratios_full.py TASK --null-nstarts $FDT_FIT_NSTARTS
python 3_null_distribution/plot_null_vs_real_full.py TASK --null-nstarts $FDT_FIT_NSTARTS
```

`run_null_tau3.sh TASK [TASK ...]` runs exactly this chain at tau=3, nstarts=10
for the listed tasks only:
`nohup bash run_null_tau3.sh WM RELATIONAL > null_tau3.log 2>&1 &`.

### Reduced-size run (`--n-subjects N`)

The effect size (AUC) does not depend on N, only the p-value does, so a
subset is enough. This was checked on REST1 at tau=3, which was run at full
cohort, N=200 and N=100: compare the reports in `3_null_distribution/output/`,
`output/null_200/` and `output/null_100/`. With
`--n-subjects N`, the subject fit, merge, ratio and plot steps use only N
subjects, drawn at random with a fixed seed from the full cohort
(`null_subset.py`), so every task gets the same subjects. Everything for that
run lives in `null_N/` directories: fits and the merged file in
`2_Ceff_fitting_Python_HCP_dk62/null_N/`, results in
`3_null_distribution/output/null_N/`. The null and real arms are compared on
the same N subjects. Simulation, frequencies and the group seed (Steps 1–4a)
still use the full cohort: about a minute for Steps 1–3, and ~4.5 min for the
tau=3 group fit (one fit on the cohort average, done once per task and tau and
reused by every N). For N=100 the subject fit takes ~45 min per task at tau=3.

```bash
N_SUBJECTS=100 nohup bash run_null_tau3.sh WM RELATIONAL > null_tau3_n100.log 2>&1 &
```

A task already fitted in full is not refitted: take the subset from its merged
file instead (identical to what the N-subject fit produces), then run Steps 6–7
with `--n-subjects N`:

```bash
cd 2_Ceff_fitting_Python_HCP_dk62/null_full
python take_subset_from_full.py REST1 --n-subjects 100
```

> **Note on the `*_n10` script variants.** `Ceff_fitting_group_HCP_v6_full_n10.py`,
> `Ceff_fitting_subject_HCP_v6_full_n10.py` and `merge_and_cleanup_n10.py` differ
> from their siblings by exactly one line — the restart constant. Since those
> constants now read `FDT_FIT_NSTARTS`, the duplicates are redundant: use the base
> script with `FDT_FIT_NSTARTS=10`. They are kept for now so existing commands in
> notes and job scripts keep working.

The fitting scripts (Steps 4a–4b) skip subjects for which output already
exists, so the procedure may be interrupted and resumed without loss of
completed work.

> **Warning.** That skip is silent and checks only whether the output file
> exists, not whether it was produced with the current inputs or settings. If
> anything upstream changes — parameters, τ, restart count — the output
> directory must be cleared first, or stale per-subject fits are merged into
> the new result without warning. This nearly contaminated the 2026-09-08
> re-run, where an existing group fit was silently reused.

## 5. Interpretation of the output

### 5.1 Per-task summary (`3_null_distribution/output/[null_N/]null_vs_real_{TASK}_FULL_Tau_[N]_nullnstarts_[M]_ratio_summary.txt`)

Written by `compute_null_ratios_full.py`; computed values only.

- **Null sample / Real {TASK}.** The skew/sym ratio distributions of the
  synthetic (null) and real subjects.
- **Mann–Whitney U test (null < real, one-sided)** and **AUC** = P(real > null),
  for the raw ratio.
- **Fraction of real subjects below the null median.**
- **SEPARATED / OVERLAP / UNEXPECTED.** A coarse range-based classification
  (null maximum versus the 25th percentile of the real distribution), kept
  from the pilot. With many draws per arm the extreme tails can overlap even
  when the bulk separation is large, so an OVERLAP label does not by itself
  mean there is no effect; use the Mann–Whitney p-value and the AUC.
- **Null sym_RMS / real sym_RMS (same subject), paired median.** The
  denominator mismatch of Section 6, Limitation 2.
- **Denominator-matched cross-check** (Section 6, Limitation 2): the same
  statistics with null skew RMS divided by the same subject's real sym RMS,
  plus its AUC and the **paired check** (fraction of null subjects below their
  own real subject's value).
- **Run.** Cohort or subset, n per arm, tau, null restarts.

### 5.1b All-task report (`3_null_distribution/output/[null_N/]06_null_distribution_report.md`)

Written by `3_null_distribution/make_report.py` (called at the end of
`run_null_tau3.sh`): one table over every task with results for that
configuration, the Spearman correlation across tasks between the real ratio
median and the denominator-matched AUC, and the per-task figures.

### 5.2 Figure (`null_vs_real_{TASK}_FULL_Tau_[N]_nullnstarts_[M]_figure.png`)

- **Panel A.** Histograms of the raw skew/sym ratio for the null (blue) and
  real (orange) distributions, log-scaled abscissa, with medians indicated
  by dashed lines. This is the principal comparison.
- **Panel B.** As Panel A, using the denominator-matched ratio (Section 6,
  Limitation 2); the more conservative comparison.
- **Panel C.** Skew RMS plotted against sym RMS for both distributions,
  illustrating the origin of the difference between Panels A and B: the
  real and null distributions occupy distinct regions of sym RMS even where
  their skew RMS ranges overlap more substantially.
- **Panel D.** Paired scatter of each null subject's denominator-matched
  value against the corresponding real subject's own value (log–log axes,
  identity line shown for reference). The fraction of points below the
  identity line is reported in the panel title.

## 6. Limitations

The following limitations were identified during code review of the
ten-subject pilot and apply to every subsequent run of the full-cohort
pipeline. They are properties of the method, not implementation defects.

1. **Statistical resolution depends on cohort size.** The ten-subject pilot
   supported only a coarse range comparison. The full-cohort procedure
   yields a conventional Mann–Whitney p-value and is the version on which
   any quantitative claim should be based.

2. **The sym RMS denominator is not matched between the null and real
   fits.** The null refit's sym RMS is systematically larger than the
   corresponding real subject's sym RMS (the factor is reported in each
   summary file). Consequently, part of the
   separation observed in the raw ratio (Panel A) reflects this denominator
   difference rather than a difference in skew magnitude alone. The
   denominator-matched comparison (null skew RMS divided by the same
   subject's real sym RMS; Panel B) removes this confound and constitutes
   the more conservative statistic.

3. **The null model is correctly specified by construction.** The synthetic
   data are generated from precisely the linear Hopf model class assumed by
   the fitting procedure, whereas real BOLD data are subject to measurement
   noise, physiological artifact, and dynamics not captured by this model
   class. The null distribution therefore likely understates the estimation
   noise present in the real-data fits, and should be regarded as a
   best-case, lower-bound noise floor rather than a fully general one. This
   consideration acts in the opposite direction to Limitation 2; the two
   effects have not been jointly quantified, and should be reported as
   separate caveats rather than combined into a single adjusted estimate.

## 7. Results

Generated by code, not kept in this file: the per-task summaries and the
all-task report (Section 5).

## 8. Directory structure

```
FDT_Neuro_LinHopf/06_null_distribution/
├── Hopf_params_subjects_dk62/     Symlinks to the real per-subject Ceff/a/sigma/
│                                   frequency fits (all eight tasks), used as
│                                   the empirical basis for the null model.
├── 2_Ceff_fitting_Python_HCP_dk62/
│   ├── Ceff_fitting_*_HCP_v6.py    Primary fitting scripts, unmodified.
│   ├── null_pilot/                 Ten-subject pilot workspace (re-run 2026-09-08).
│   ├── null_full/                  Full-cohort, task-general workspace.
│   └── null_N/                     N-subject runs (--n-subjects N).
├── 1_Simulate_synthetic_data/
│   ├── verify_analytic_null_zero.py
│   ├── simulate_null_hopf(_full).py
│   ├── write_null_freqs(_full).py
│   └── output/                     Synthetic time-series/frequency files
│                                   (not version-controlled).
└── 3_null_distribution/
    ├── compute_null_ratios(_full).py
    ├── plot_null_vs_real_full.py
    ├── plot_config.py              Shared manuscript plotting style.
    └── output/                     Summary reports, arrays, and figures.

Note: The `1_Freqs_Python_HCP_dk62/` directory (real preprocessed BOLD
data and preprocessing documentation) is not part of this project — it
belongs to the main `FDT_Neuro_LinHopf` pipeline. The run length $T$
per task was read from real data shapes during the move to
self-containment and hardcoded in `simulate_null_hopf_full.py`; no
runtime dependency on that directory remains.
```
