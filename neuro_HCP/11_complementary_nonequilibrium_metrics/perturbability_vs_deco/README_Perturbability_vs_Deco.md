# Generalised Perturbability vs. Deco et al. (2023) — HCP dk62

Docs for `compute_perturbability_vs_deco.py` and
`plot_perturbability_vs_deco.py`. Self-contained: recomputes everything
directly from the fitted Hopf parameters, no dependency on any other
script in this project tree.

**Moved here 2026-09-08** from the main pipeline's `08_perturbability.ipynb`
— that notebook's Part 1 only. Part 2 (YEO7 network profile, global
scalar raincloud, correlation with $\rho_{\mathrm{brk}}$) was reviewed and
dropped: real bugs (a shared colorscale hiding 6 of 8 conditions in the
YEO7 heatmap, a stale/incorrect printed "top network" claim, no
significance testing anywhere) and, more importantly, the global scalar
showed a genuine, unresolved direction-disagreement with Deco et al.
(2023)'s own published task-ranking (their Fig. 2b has REST as *lowest*
nonequilibrium; this project's own fitted data gave REST1 as *highest*) —
tested three candidate explanations (signed-vs-$|{\cdot}|$ averaging,
connectivity asymmetry, coupling/susceptibility magnitude), none
resolved it. Not something to present without a real explanation, so it
was cut rather than carried forward. Only the validation below survives.

## 0. In plain terms

This project's own perturbability construction, $D^{(\mathrm{gen})}$/$P^{(\mathrm{gen})}$,
works for **any** noise covariance $\mathbf Q$. Deco, Lynn, Sanz Perl &
Kringelbach (2023, *Phys. Rev. E* 108, 064410) define their own
$D$/$P$ under the special case of **isotropic** noise
($\mathbf Q=\sigma^2\mathbf I$). This folder shows theirs is exactly the
isotropic-noise special case of ours — algebraically (derived by hand
from their eqs. 13–15) and numerically, computed here on this project's
own fitted HCP data (§5 for the number).

**This is a formula-equivalence validation, not a result replication.**
No numbers from Deco et al. (2023)'s own published figures are used —
both sides are computed here, on this project's own fitted Hopf
parameters, using two independently-coded routes to the same quantity.

## 1. Why this exists

$D^{(\mathrm{gen})}_{ij}=I_{\infty,ij}/\chi_{\infty,ij}$ (pairwise FDT
deviation) and $P^{(\mathrm{gen})}_j=\sum_i I_{\infty,ij}/\sum_i\chi_{\infty,ij}$
(node-wise perturbability map), with $\boldsymbol\chi_\infty=\boldsymbol\Gamma^{-1}$
and $\mathbf I_\infty=\boldsymbol{\mathcal V}_\infty-\tfrac12\boldsymbol\Gamma^{-1}\mathbf Q$,
are this project's general, noise-shape-agnostic quantities
(`functions_FDT_Dij_Pj_analytic_v1.py`). For isotropic noise
$\mathbf Q=\sigma^2_{\mathrm{iso}}\mathbf I$, Deco et al. (2023) define
their own $D^{(\mathrm{Deco})}_{ij}$/$P^{(\mathrm{Deco})}_j$ directly from
$\boldsymbol{\mathcal V}_\infty$/$\boldsymbol\chi_\infty$/$\sigma^2_{\mathrm{iso}}$
(their eqs. 13–15, read directly from the PDF, not a summary). Because
$\beta\,\mathbf I_\infty=\beta\,\boldsymbol{\mathcal V}_\infty-\boldsymbol\chi_\infty$
exactly when $\mathbf Q=\sigma^2_{\mathrm{iso}}\mathbf I$ ($\beta:=2/\sigma^2_{\mathrm{iso}}$),
this is algebraically equivalent to $\beta\cdot D^{(\mathrm{gen})}$ /
$\beta\cdot P^{(\mathrm{gen})}$ — re-derived by hand from the paper's own
equations, not assumed.

## 2. Method

Per subject, per condition: $\boldsymbol\Gamma=-\mathbf A$, $\mathbf Q$
from the fitted Hopf parameters; $\boldsymbol{\mathcal V}_\infty$ solved
from the Lyapunov equation; $\mathbf I_\infty$, $\boldsymbol\chi_\infty$
computed and projected to the observable $x$-block (62 parcels).
$D^{(\mathrm{gen})}$/$P^{(\mathrm{gen})}$ computed from these directly.
$D^{(\mathrm{Deco})}$/$P^{(\mathrm{Deco})}$ computed **independently**
(`compute_D_Deco`/`compute_P_Deco`, from
$\boldsymbol{\mathcal V}_\infty$/$\boldsymbol\chi_\infty$/$\sigma^2_{\mathrm{iso}}$
directly, not by just rescaling the gen route) — so the reported
correlation is a genuine two-route cross-check, not a tautology.
$\sigma^2_{\mathrm{iso}}$ is the across-node mean of that subject's
fitted per-node noise variance. Global scalar: RMS over all $62\times62$
off-diagonal-included entries per subject. Node-wise: all 62 parcels,
all 8 tasks, pooled.

## 3. Inputs

- `../../Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_dk62.mat`
  — fitted Hopf/OU parameters (`Ceff_sub`, `a_sub`, `sigma_sub`,
  `f_diff_sub`, `subject_id`), all 8 HCP conditions. No other input
  needed — this comparison never touches `04_compute_metrics`'s output.

## 4. Outputs

- `output/perturbability_vs_deco_{TASK}.npz` — `D_gen`, `D_deco_over_beta`
  (968,), `P_gen`, `P_deco_over_beta` (968, 62), `subject_id`. One per task.
- `output/perturbability_vs_deco_pooled.npz` — pooled across all 8 tasks,
  plus the pooled `r_D`/`p_D`/`r_P`/`p_P`.
- `output/perturbability_vs_deco_summary.md` — Pearson $r$/$p$ table,
  pooled + per task.
- `output/perturbability_vs_deco.png/.pdf` — two scatter panels:
  $D^{(\mathrm{gen})}_{\mathrm{tot}}$ vs. $D^{(\mathrm{Deco})}/\beta_{\mathrm{tot}}$
  (global RMS, one point per subject-condition); $P^{(\mathrm{gen})}_j$
  vs. $P^{(\mathrm{Deco})}/\beta_j$ (node-wise, all parcels pooled).

## 5. Results

Not documented here — see `output/perturbability_vs_deco_summary.md`
(generated by `compute_perturbability_vs_deco.py`, updated with a figure
by `plot_perturbability_vs_deco.py`) for the pooled and per-task
Pearson/Spearman tables and the validation scatter figure.

## 6. How to run

```bash
python3 compute_perturbability_vs_deco.py   # writes reports/perturbability_vs_deco_{TASK}.npz + summary.md
python3 plot_perturbability_vs_deco.py      # writes reports/perturbability_vs_deco.png/.pdf
```

**Prerequisite**: `../../Hopf_params_subjects_dk62/` must exist for all 8
tasks — it does. Runtime: ~2 minutes for all 7,744 subject-condition
pairs.

## 7. Configuration reference

| Variable | Value | Meaning |
|---|---|---|
| `GCONST` | `1.0` | Fixed global-coupling constant throughout this project. |
| `CEFF_NORM_TAG` / `TAU_TAG` / `FREQS_TAG` | `1` / `2` / `'subject'` | Must match the saved `.mat` filenames (§3). |
| `COLSUM_ABS_FLOOR` | `1e-5` | Absolute floor on the column-sum denominator in $P^{(\mathrm{gen})}$/$P^{(\mathrm{Deco})}$, guarding against sign cancellation near a bifurcation. Ported verbatim from the original `08_perturbability.ipynb`. |

## 8. Bibliography

- Deco, G., Lynn, C. W., Sanz Perl, Y. & Kringelbach, M. L. (2023).
  *Violations of the fluctuation-dissipation theorem reveal distinct
  nonequilibrium dynamics of brain states.* Physical Review E 108(6),
  064410. doi:10.1103/PhysRevE.108.064410. Read directly from the published
  article, not a summary — eqs. 13–15 re-derived
  by hand against this project's own construction (§1).
- Sanz Perl, Y., Escrichs, A., Tagliazucchi, E., Kringelbach, M. L. &
  Deco, G. (2022). *Strength-dependent perturbation of whole-brain model
  working in different regimes reveals the role of fluctuations in brain
  dynamics.* PLOS Computational Biology 18(11), e1010662.
- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity.* Journal of
  Neurophysiology 106(3), 1125–1165.
