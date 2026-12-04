# Oscillatory-Nonnormal Decomposition of Φ — HCP dk62

Docs for `compute_epr_decomposition.py` and `plot_epr_decomposition.py`.
Self-contained: recomputes everything it needs directly from the fitted
Hopf parameters, no dependency on any other analysis in this project tree.

## 1. Why this exists

Given a fitted linear Hopf/Ornstein-Uhlenbeck whole-brain model — drift
matrix $\boldsymbol\Gamma$ (Hurwitz), noise covariance $\mathbf Q$,
diffusion matrix $\mathbf D:=\mathbf Q/2$, and stationary covariance
$\boldsymbol{\mathcal V}_\infty$ solving the Lyapunov equation
$\boldsymbol\Gamma\boldsymbol{\mathcal V}_\infty+\boldsymbol{\mathcal V}_\infty\boldsymbol\Gamma^\top=\mathbf Q$
— the steady-state entropy production rate (EPR) is

$$
\Phi = \mathrm{tr}\!\left(\boldsymbol\Gamma^\top \mathbf D^{-1} \mathbf J_{ss}\right),
\qquad
\mathbf J_{ss} := \tfrac12\!\left(\boldsymbol\Gamma \boldsymbol{\mathcal V}_\infty - \boldsymbol{\mathcal V}_\infty\boldsymbol\Gamma^\top\right),
$$

with $\mathbf J_{ss}$ the (exactly antisymmetric) stationary probability
current. This formula is **verified against the primary source**: Gilson,
Tagliazucchi & Cofré (2023, *Phys. Rev. E* 107, 024121, arXiv:2207.05197),
eq. 24, $\Phi=\mathrm{tr}(\mathbf B^\top\mathbf D^{-1}\mathbf Q)$ with their
$\mathbf B$/$\mathbf S$/$\mathbf Q$ = our
$\boldsymbol\Gamma$/$\boldsymbol{\mathcal V}_\infty$/$\mathbf J_{ss}$ —
identical, confirmed term-by-term, not a new derivation.

[Nagayama, Kolchinsky & Ito, "Oscillatory-nonnormal decomposition of
dissipation in Ornstein-Uhlenbeck processes"](https://arxiv.org/abs/2606.07263)
(arXiv:2606.07263, 2026) give an exact split of this same $\Phi$ into an
**oscillatory** contribution (from the drift matrix's eigenvalues alone)
and a **non-normal** contribution (from how far the drift matrix departs
from normality). Both pieces are closed-form, computable directly from
$\boldsymbol\Gamma$, $\mathbf Q$, $\boldsymbol{\mathcal V}_\infty$ — no
simulation, no refit, no new model infrastructure beyond what building
$\Phi$ itself already requires.

This is thematically on point for a **Hopf oscillator** model in
particular: $\sigma^{\mathrm{osc}}$ asks how much of the dissipation comes
from genuine rotational/oscillatory structure in the fitted dynamics
(exactly what a Hopf model is built to have), and $\sigma^{\mathrm{nn}}$
asks how much comes from non-normal (non-orthogonally-diagonalizable)
coupling structure instead — a distinction $\Phi$ alone cannot make.

## 2. Method

$\Phi$, rewritten in whitened coordinates
$\tilde{\mathbf K} := \boldsymbol{\mathcal V}_\infty^{-1/2}\boldsymbol\Gamma\boldsymbol{\mathcal V}_\infty^{1/2}$,
becomes

$$
\sigma^{\mathrm{st}} = \mathrm{tr}\!\left(\tilde{\mathbf K}_-^\top \tilde{\mathbf K}_+^{-1} \tilde{\mathbf K}_-\right) \;(=\Phi),
\qquad
\tilde{\mathbf K}_\pm := \tfrac12\!\left(\tilde{\mathbf K}\pm\tilde{\mathbf K}^\top\right).
$$

$\Phi=\sigma^{\mathrm{st}}$ — same scalar, different coordinates. Verified
here **by hand**, not just asserted: $\tilde{\mathbf K}_+ = \boldsymbol{\mathcal V}_\infty^{-1/2}\mathbf D\boldsymbol{\mathcal V}_\infty^{-1/2}$
follows directly from the stationary Lyapunov equation
$\boldsymbol\Gamma\boldsymbol{\mathcal V}_\infty+\boldsymbol{\mathcal V}_\infty\boldsymbol\Gamma^\top=2\mathbf D$
by left/right-multiplying by $\boldsymbol{\mathcal V}_\infty^{-1/2}$ — a
short derivation, reproduced in the script's own docstring.

The exact split:

$$
\sigma^{\mathrm{st}} = \sigma^{\mathrm{osc}} + \sigma^{\mathrm{nn}}, \qquad
\sigma^{\mathrm{osc}} = \sum_{n=1}^{2N} \frac{\mathrm{Im}(\lambda_n)^2}{\mathrm{Re}(\lambda_n)},
$$

where $\lambda_n$ are the eigenvalues of $\tilde{\mathbf K}$ — identical to
the eigenvalues of $\boldsymbol\Gamma$ itself, since whitening is a
similarity transform. $\sigma^{\mathrm{nn}}$ is computed from the (complex)
Schur decomposition $\tilde{\mathbf K}=\mathbf U\mathbf T\mathbf U^\dagger$:
with $\mathbf H:=\tfrac12(\mathbf T+\mathbf T^\dagger)$,
$\mathbf S:=\tfrac12(\mathbf T-\mathbf T^\dagger)$, and $\mathbf S^\star:=\mathbf H\mathbf X^\star$
the projection of $\mathbf S$ onto the $\mathbf H$-weighted diagonal
subspace ($X^\star_{nn}=i\,\mathrm{Im}(\lambda_n)/\mathrm{Re}(\lambda_n)$),

$$
\sigma^{\mathrm{nn}} = \lVert\mathbf S-\mathbf S^\star\rVert^2_{\mathbf H^{-1}} = \mathrm{tr}\!\left((\mathbf S-\mathbf S^\star)^\dagger \mathbf H^{-1}(\mathbf S-\mathbf S^\star)\right).
$$

Computed on the full $2N$-dimensional OU system ($N=62$ DK cortical
parcels, both real and imaginary Stuart-Landau quadratures), per subject,
per condition, reusing the already-fitted Hopf parameters (`Ceff_sub`,
`a_sub`, `sigma_sub`, `f_diff_sub`) — no refitting.

**Self-verifying, not just transcribed.** The oscillatory/non-normal
formulas above were sourced from the paper via automated web-fetch (no
local PDF at the time of writing; a copy has since been saved, see §8);
rather than trust that transcription blindly, the script computes **both**
routes to the total — $\Phi$ (the independently-verified formula above)
and $\sigma^{\mathrm{st}}$ (the paper's whitened direct formula) — and
**both** sides of the claimed identity — $\sigma^{\mathrm{st}}$ directly
and $\sigma^{\mathrm{osc}}+\sigma^{\mathrm{nn}}$ — on every one of the
7,744 subject-condition pairs, warning on any disagreement beyond
$10^{-6}$ relative tolerance.

## 3. Inputs

- `../../Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_dk62.mat`
  — already-fitted Hopf/OU parameters (`Ceff_sub`, `a_sub`, `sigma_sub`,
  `f_diff_sub`, `subject_id`), all 8 HCP conditions.
- `../../FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_{TASK}_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_dk62.mat`
  — only the pre-computed
  $I_{\mathrm{skew}}^{\mathrm{RMS}}$/$I_{\mathrm{sym}}^{\mathrm{RMS}}$
  arrays, to build $\rho_{\mathrm{brk}}=I_{\mathrm{skew}}^{\mathrm{RMS}}/(I_{\mathrm{skew}}^{\mathrm{RMS}}+I_{\mathrm{sym}}^{\mathrm{RMS}})$
  for §5's correlation. No raw BOLD time series needed.

## 4. Outputs

- `output/epr_decomposition_{TASK}.npz` — `phi`, `sigma_st`,
  `sigma_osc`, `sigma_nn`, `osc_frac` (`=sigma_osc/sigma_st`), `rho_brk`,
  `subject_id` (968,) each. One per task.
- `output/epr_decomposition_pooled.npz` — `osc_frac`, `rho_brk`
  concatenated across all 8 tasks (n=7,744), plus a `task` label array.
- `output/epr_decomposition_summary.md` — cross-check numbers +
  Pearson/Spearman table (`osc_frac` vs. $\rho_{\mathrm{brk}}$), pooled +
  per task.
- `output/epr_decomposition.png/.pdf` — two panels: (A) validation
  scatter, $\Phi$ vs. $\sigma^{\mathrm{osc}}+\sigma^{\mathrm{nn}}$ (sits
  exactly on $y=x$); (B) violin of per-subject
  $\sigma^{\mathrm{osc}}/\sigma^{\mathrm{st}}$, one violin per task.

## 5. Results

Not documented here — see `output/epr_decomposition_summary.md`
(generated by `compute_epr_decomposition.py`, updated with figures by
`plot_epr_decomposition.py`) for the cross-check numbers, the
Pearson/Spearman table (pooled + per task), and the validation/violin
figure.

## 6. How to run

```bash
python3 compute_epr_decomposition.py   # writes epr_reports/epr_decomposition_{TASK}.npz + summary.md
python3 plot_epr_decomposition.py      # writes epr_reports/epr_decomposition.png/.pdf
```

**Prerequisite**: `../../Hopf_params_subjects_dk62/` and
`../../FDT_Metrics_HCP/Subjects/` must already exist for all 8 tasks —
both do.

## 7. Configuration reference

| Variable | Value | Meaning |
|---|---|---|
| `GCONST` | `1.0` | Fixed global-coupling constant throughout this project. |
| `CEFF_NORM_TAG` / `TAU_TAG` / `FREQS_TAG` | `1` / `2` / `'subject'` | Must match the saved `.mat` filenames (§3). |
| `CROSS_CHECK_RTOL` | `1e-6` | Relative-tolerance threshold for the two internal identity checks (§2); a subject exceeding it prints a warning. |

## 8. Bibliography

- Nagayama, R., Kolchinsky, A. & Ito, S. (2026). *Oscillatory-nonnormal
  decomposition of dissipation in Ornstein-Uhlenbeck processes.*
  arXiv:2606.07263. 
- Gilson, M., Tagliazucchi, E. & Cofré, R. (2023). *Entropy production of
  multivariate Ornstein-Uhlenbeck processes correlates with consciousness
  levels in the human brain.* Phys. Rev. E 107, 024121 (arXiv:2207.05197)
  — primary source for the $\Phi$ formula this decomposes (§1).
