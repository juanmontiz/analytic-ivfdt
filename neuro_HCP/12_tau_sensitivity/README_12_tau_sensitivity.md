# 12_tau_sensitivity — choice of the fitting lag $\tau$

How the lag $\tau$ of the lagged-covariance target $\mathrm{COV}_\tau$ in the
Ceff fit is chosen, and the code that applies the choice. Results (every
number) are in the generated report, `output/12_tau_sensitivity_report.md`;
this file describes the method only.

The value adopted for the pipeline is set in `src/fdt/config.py` (`FIT_TAU`).

---

## 1. Why the lag needs a criterion

The Ceff fit minimises a loss over two targets: FC (lag 0) and
$\mathrm{COV}_\tau$ (lag $\tau$). At short lags $\mathrm{COV}_\tau$ is close to
a rescaled copy of FC, so the two terms of the loss constrain nearly the same
thing, and whatever $\mathrm{COV}_\tau$ adds beyond FC lives mostly in its
antisymmetric part, which is exactly what the FDT metrics
($I_\infty^{\mathrm{skew}}$, $\rho_{\mathrm{brk}}$) measure. The report's first
table quantifies this at the reference lag: the correlation of FC and
$\mathrm{COV}_\tau$, the linear fit $\mathrm{COV}_\tau \approx a\,FC + b$, the
size of the residual, and its antisymmetric share (off-diagonal entries of the
group-mean empirical matrices).

Raising $\tau$ has two opposing effects:

- **beneficial:** $\mathrm{COV}_\tau$ becomes less redundant with FC and carries
  more antisymmetric structure, so the objective gains independent directional
  information;
- **harmful:** beyond some lag the lagged covariance decorrelates into noise
  and the fit itself degrades.

In earlier work with this model the lag was taken from a convention (~2 s),
not from a stated criterion.

## 2. The criterion

**Choose the largest $\tau$ at which the FC fit is not degraded.**

- **FC is the diagnostic** because it is the same target at every $\tau$; only
  the $\mathrm{COV}_\tau$ term of the loss changes. $r_{FC}$ and
  $\mathrm{mse}_{FC}$ therefore isolate "did raising $\tau$ damage the fit?"
  from "did the target get harder?". $r_{\mathrm{COV}\tau}$ must not be used:
  its target changes with $\tau$, so its decline would confound a harder target
  with a worse fit and favour small $\tau$.
- **Two diagnostics, both required.** $r_{FC}$ (pattern) and $\mathrm{mse}_{FC}$
  (magnitude) can disagree; a small drop in $r_{FC}$ with an improvement in
  $\mathrm{mse}_{FC}$ is the fit trading pattern correlation for scale, not a
  worse fit. A candidate lag is **degraded** when $r_{FC}$ drops significantly
  (paired t-test, $p<0.05$) **and** $\mathrm{mse}_{FC}$ rises, both against the
  reference lag on the same subjects.
- **Replicated across tasks.** The criterion is applied to more than one task;
  a lag is acceptable only if no task tested is degraded.

## 3. Literature convention

The Deco group uses a lag of about 2 s, with `Tau` in TRs chosen per dataset
("$\tau$ is typically 2 s to take into account the time within which a change in
the BOLD signal can occur, and $\tau$ should be short to capture causality").
Values in the lab's released code:

| repository / file | TR (s) | `Tau` (TRs) | lag (s) |
|---|---|---|---|
| `decolab/charm` — `Qdiffmap.m` (**HCP**) | 0.72 | 3 | 2.16 |
| `decolab/gec` — `FCchronosBlock_Movie.m` | 1.00 | 2 | 2.00 |
| `decolab/insideout` — `FCchronosBlock_SleepAAL.m` | 2.08 | 1 | 2.08 |
| `decolab/insideout` — `FCchronosBlock_Monkey1.m` | — | 4 | — |
| `decolab/insideout` — `FCchronosBlock_HCP.m` | 0.72 | sweeps 1–6 | — |

`decolab/charm` is the directly comparable case: same HCP data and TR.

## 4. Procedure

1. **Empirical sweep, no fit** (`make_tau_figures.py`, `fig_sweep`). On the
   preprocessed BOLD of 60 REST1 subjects, for $\tau$ from 1 to 20 TRs: the
   correlation of $\mathrm{COV}_\tau$ with FC, the antisymmetric fraction
   $\lVert A\rVert/\lVert S\rVert$, and an antisymmetric signal-to-noise ratio
   against a per-parcel circular-shift null (which keeps each parcel's
   autocorrelation and destroys cross-parcel timing).
2. **Candidate fits** (`code/Ceff_fitting_{group,subject}_HCP_v6_tau{3,4,5,6}.py`).
   Identical to production (`Ceffnorm=1`, subject-specific frequencies,
   `nstarts=10`, `mse_norm` loss) except for $\tau$. The group seed is fitted on
   the full cohort at each $\tau$; the subject loop is limited to the first 200
   subjects (`N_SUBJECTS_LIMIT`). REST1 at $\tau$ = 3, 4, 5, 6; WM and RELATIONAL
   at $\tau$ = 3 and 5. Outputs carry `Tau_[N]`, so they cannot collide with the
   production fits.
3. **Criterion curve** (`analyse_tau_curve.py {TASK}`). Per candidate $\tau$,
   paired against the reference fit ($\tau=2$, production, same subjects):
   $\rho_{\mathrm{brk}}$, $I_{\mathrm{skew}}$, $I_{\mathrm{sym}}$, $r_{FC}$ and
   $\mathrm{mse}_{FC}$ with their differences and the paired test.
4. **Replication** (`make_tau_figures.py`, `fig_replication`). The same
   comparison for REST1, WM and RELATIONAL at $\tau$ = 3 and 5.
5. **Tables** (`make_tau_figures.py tables`). The redundancy table of §1, and
   the candidate fits' convergence: optimizer iterations per subject (summed
   over restarts, from `code/logs/`) and the group fit's final loss. A fit that
   settles in far fewer iterations at a long lag is a sign of premature
   convergence rather than a better fit.
6. **Report** (`make_report.py`), from all the CSVs above, with the
   degradation rule applied as a computed column.

## 5. How to run

```bash
cd 12_tau_sensitivity
python analyse_tau_curve.py REST1      # output/tau_curve_REST1.{csv,png,pdf}
python make_tau_figures.py             # sweep + replication figures and CSVs, tables
python make_report.py                  # output/12_tau_sensitivity_report.md
```

The candidate fits in `code/` must exist first (they are kept, with their
logs); refitting them takes hours per task and $\tau$.

## 6. Outputs (`output/`)

| file | content |
|---|---|
| `tau_curve_{TASK}.csv/.png/.pdf` | criterion curve, paired against $\tau=2$ |
| `tau_replication.csv/.png/.pdf` | criterion at $\tau$ = 3, 5 for REST1, WM, RELATIONAL |
| `tau_sweep_empirical.csv/.png/.pdf` | empirical sweep, no fit |
| `tau_redundancy_REST1_tau2.csv` | redundancy of $\mathrm{COV}_\tau$ with FC at the reference lag |
| `tau_fit_convergence.csv` | iterations and group loss of the candidate fits |
| `12_tau_sensitivity_report.md` | the generated report |

## 7. Method caveats

- The criterion is defined on FC fit quality only. It does not ask whether the
  asymmetry recovered at longer lags is physiologically meaningful; the
  empirical sweep's antisymmetric SNR is the relevant check for that.
- The circular-shift null preserves autocorrelation and destroys cross-parcel
  timing, the relevant null for directional structure, but it is not the only
  possible one (phase randomisation would give a different floor).
- The candidate fits use 200 subjects per task and three tasks; the reference
  is the production fit restricted to the same subjects.
- The group-fit loss rises with lag as $\mathrm{COV}_\tau$ decorrelates from FC.
  This is expected from a harder target and is not by itself evidence of a
  degraded fit, which is why the criterion is defined on FC.

## References

- Deco et al. (2019), *Awakening: Predicting external stimulation to force transitions
  between different brain states*, PNAS 116:18088–18097.
- Rolls, Deco et al. (2022), *The human language effective connectome*, NeuroImage.
- Gilson, Moreno-Bote, Ponce-Alvarez, Ritter, Deco (2016), *Estimation of Directed Effective
  Connectivity from fMRI Functional Connectivity Hints at Asymmetries of Cortical Connectome*,
  PLOS Comput Biol 12:e1004762.
- Deco lab code: https://github.com/decolab — `charm` (HCP, TR 0.72, Tau 3), `gec`, `insideout`.
