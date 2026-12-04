# 08_influence_susceptibility.ipynb

**Which YEO7 network is more *influential* (drives the rest of the network) vs more *susceptible* (is driven by the rest), in wake (W) and N3 sleep.** Adapted from the HCP version of this stage (`../../neuro_HCP/08_influence_susceptibility/`).

| | |
|---|---|
| **Input** | Subject-level Hopf parameters (self-contained — recomputes everything directly, no dependency on any other notebook's output) |
| **Output** | PNG + PDF under `08_influence_susceptibility/output/`, a standalone HTML export, and a per-run Markdown results report (`IVFDT_WakeSleep_influence_susceptibility_report.md`, §5) saved alongside the figures |
| **Depends on** | `fdt.dij_pj` (`compute_I_inf`, `compute_chi_inf`, `compute_P_gen`, `compute_S_gen`), `fdt.perturbability_plots` (`compute_phi_node`), `fdt.yeo7`, `dk62_labels_YEO7.csv` |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Structural axis — `P_gen` (influence) and `S_gen` (susceptibility)](#2-structural-axis--p_gen-influence-and-s_gen-susceptibility)
3. [Dynamical axis — signed net current `phi`](#3-dynamical-axis--signed-net-current-phi)
4. [YEO7 aggregation convention](#4-yeo7-aggregation-convention)
5. [Results report (generated per run)](#5-results-report-generated-per-run)
6. [Notebook walkthrough](#6-notebook-walkthrough)
7. [Configuration reference](#7-configuration-reference)
8. [How to run](#8-how-to-run)
9. [Bibliography](#9-bibliography)

---

## 1. Overview

Per condition (W, N3; 15 subjects each, 62 dk62 regions), per YEO7 network: is
it a net **driver** of the rest of the network, or is it net **driven**? Two independent,
complementary lenses answer this, both built from this project's existing
IV-FDT construction — no new model fit, only new node-level quantities and
new aggregations:

- **Structural** (static susceptibility $\boldsymbol\chi_\infty=\boldsymbol\Gamma^{-1}$):
  column-sum ratio $P^{(\mathrm{gen})}_j$ (perturbability/influence) and
  row-sum ratio $S^{(\mathrm{gen})}_i$ (susceptibility, new) — §2.
- **Dynamical** (antisymmetric probability current): node-level signed
  row-sum $\phi_i$ (new) — §3.

This is a **cross-sectional structural/dynamical classification** (which
dk62/YEO7 nodes are hubs vs. followers, per condition) — not a time-resolved
precursor/early-warning signal (no sliding-window OU fit exists in this
pipeline; the proposal this notebook grew out of, `influential_influenced_nodes.md`,
is not present in this project or in the HCP one).

**Self-contained**: $P^{(\mathrm{gen})}$ and the antisymmetric current are
recomputed here directly from the fitted Hopf parameters.

**Regions:** node-level quantities ($P^{(\mathrm{gen})}_j$, $S^{(\mathrm{gen})}_i$,
$\phi_i$) are computed over all 62 regions; the YEO7 network profiles average over
the same 62 cortical regions (every dk62 region has a Yeo network).

---

## 2. Structural axis — `P_gen` (influence) and `S_gen` (susceptibility)

$$
P^{(\mathrm{gen})}_j = \frac{\sum_i I_{\infty,ij}}{\sum_i \chi_{\infty,ij}} \qquad\text{(influence, column-sum ratio)}
$$
$$
S^{(\mathrm{gen})}_i = \frac{\sum_j I_{\infty,ij}}{\sum_j \chi_{\infty,ij}} \qquad\text{(susceptibility, row-sum ratio, new)}
$$

$P^{(\mathrm{gen})}_j$ aggregates over all *receivers* $i$ for a fixed
*source* $j$ — how reactive the network is to a perturbation entering at
$j$. $S^{(\mathrm{gen})}_i$ aggregates over all *sources* $j$ for a fixed
*receiver* $i$ — how much node $i$'s stationary mean is shifted by
perturbations entering anywhere else, i.e. how *driven* it is. Both are
computed by `compute_P_gen`/`compute_S_gen`
(`fdt.dij_pj`) with the same floor-guard: entries
where $\lvert\sum \chi\rvert$ is numerically negligible (near-zero sums from
sign cancellation in $\boldsymbol\chi\sim\boldsymbol\Gamma^{-1}$, worst near
a bifurcation) are masked to `NaN` (`colsum_abs_floor`/`rowsum_abs_floor`,
default $10^{-5}$ here).

Neither quantity's sign is trustworthy as a source/sink indicator on its own
(the notebook's own generated report quantifies why, via
$\mathrm{corr}(P^{(\mathrm{gen})}, S^{(\mathrm{gen})})$ — see §5) — this
notebook takes $\lvert P^{(\mathrm{gen})}\rvert$ and $\lvert
S^{(\mathrm{gen})}\rvert$ as pure magnitudes, and leaves direction to §3.

---

## 3. Dynamical axis — signed net current `phi`

`phi` is now built from $\tilde{\mathbf J}_{ss}$, the
z-scored stationary probability current (same recipe as `07_J_flux`), not
the $\mathbf I^{\mathrm{anti}}$ basis. $\mathbf I^{\mathrm{anti}}$ is the antisymmetric part of the
($\boldsymbol\Gamma^{-1}$-transformed) IV-FDT matrix — not coordinate-covariant,
as in `07_J_flux` — so its sign can disagree with the true current. It is kept in this
notebook only as `phi_iskew`/`node_phi_iskew`, for the §9b sign-flip
comparison against the new `phi`.

$$
\mathbf J_{ss} = \tfrac12\bigl(\boldsymbol\Gamma\mathbf V_\infty - \mathbf
V_\infty\boldsymbol\Gamma^{\!\top}\bigr), \qquad
\tilde{\mathbf J}_{ss} = \mathbf S^{-1}\mathbf J_{ss}\mathbf S^{-1},
\quad \mathbf S=\mathrm{Diag}(\mathbf V_\infty)^{1/2}, \qquad
\phi_i = \sum_j \tilde J_{ss,ij}
$$

computed on the full $2N\times2N$ system (both $\boldsymbol\Gamma$ and
$\mathbf V_\infty$ full-size) then restricted to the $x$-block before
normalisation — the $x$-block of $\mathbf J_{ss}$ is not derivable from the
$x$-block of $\boldsymbol\Gamma$, $\mathbf V_\infty$ alone, since the
$y$-quadratures couple in through the cross-block terms (same caveat as
`07_J_flux`). `compute_phi_node`
(`fdt.perturbability_plots`) is the node-resolution row-sum,
generic over any antisymmetric input: **signed**, $\phi_i>0$ ⇒ node/network
$i$ is a net *source* (influential, drives the rest); $\phi_i<0$ ⇒ net
*sink* (susceptible, driven by the rest). Unlike
$P^{(\mathrm{gen})}$/$S^{(\mathrm{gen})}$, no $\lvert\cdot\rvert$ is taken —
the sign is the classification. How much the choice of basis matters is
measured in §9b (region-level sign-flip fraction between the two `phi`s, per
condition).

Because raw $\phi$ magnitudes are tiny, direction is only trusted where it
is statistically resolvable:

$$
z_{a,c} = \frac{\overline{\phi}_{a,c}}{\mathrm{SEM}(\phi_{a,c})},
\qquad
\text{consistency}(a) = \sum_{c\,\in\,\{W,\,N3\}} \operatorname{sign}\!\big(z_{a,c}\big)\, \mathbb{1}\!\left[\,|z_{a,c}| > 2\,\right]
$$

i.e. count a condition towards network $a$'s source/sink tally only when its
$\overline{\phi}$ is resolved at $>2$ SEM from zero (SEM over the 15 subjects of
that condition), then sum signs across conditions. With two conditions the score
runs from $-2$ to $+2$: $\pm2$ means the network keeps the same role (driver or
follower) in W and N3; $\pm1$ means a role resolved in only one condition; $0$ means
opposite roles, or a role resolved in neither.

---

## 4. YEO7 aggregation convention

Per-subject-first:

$$
\overline{P}_a \;=\; \operatorname{median}_{\text{subjects}}\Bigl[\operatorname{median}_{i\in a} \lvert P^{(\mathrm{gen})}_i\rvert \Bigr]
\quad(\text{same for } S^{(\mathrm{gen})};\ \text{spread: IQR}), \qquad
\overline{\phi}_a \;=\; \Bigl\langle \tfrac{1}{|a|}\textstyle\sum_{i\in a}\phi_i \Bigr\rangle_{\text{subjects}} \ (\pm\,\mathrm{SEM})
$$

**Medians for $P^{(\mathrm{gen})}$/$S^{(\mathrm{gen})}$.** Both are ratios
($\sum I / \sum\chi$ over a column or row). When the entries of that $\chi$ sum nearly
cancel, the ratio blows up even though the absolute denominator stays above the
$10^{-5}$ floor, and a single region or a few subjects can then dominate a
network mean. The median over regions removes single-region blow-ups; the
median across subjects removes the few subjects in which they happen, and also
protects networks too small for a region median to help (Dorsal attention has 2
regions). $\phi$ is a signed current with no ratio, so it keeps the mean and the SEM
(its $z$-scores, §3, are built on them).

Two reasons this order matters
and isn't swapped for "average $\boldsymbol\chi_\infty$/$\mathbf I_\infty$
across subjects, then take one ratio":

1. The floor guard (`colsum_abs_floor`/`rowsum_abs_floor`) is applied
   **per subject**, guarding against near-zero row/column sums from sign
   cancellation (worst near the bifurcation). Averaging $\Gamma^{-1}$
   across subjects first could hide or shift that instability in a way the
   floor wasn't designed for.
2. Aggregating last preserves subject-level variance (the IQR for
   $P^{(\mathrm{gen})}$/$S^{(\mathrm{gen})}$, the SEM for $\phi$) — averaging matrices
   first collapses to a single number with no uncertainty estimate.

---

## 5. Results report (generated per run)

This README documents the *method* only — it does not carry frozen result
numbers. Every execution of the notebook writes a self-contained Markdown
report next to that run's figures:

```
08_influence_susceptibility/output/Ceff<C>_Tau<T>_<freqs>/IVFDT_WakeSleep_influence_susceptibility_report.md
```

Section §11 of the notebook builds this file from the live in-memory
results (no hardcoded text): it recaps the equations above, then reports,
for that run —

- the $P^{(\mathrm{gen})}$ and $S^{(\mathrm{gen})}$ YEO7 × condition median tables (§4),
- the $\phi$ z-score table and sign-consistency ranking,
- $\mathrm{corr}(P^{(\mathrm{gen})}, S^{(\mathrm{gen})})$ across all condition ×
  network cells (the structural/dynamical cross-check — see §2's caveat),
- a Key quantities table (condition with the largest/smallest max $|z|$, most
  consistent source/sink network and score, W-to-N3 ratio of $|P^{(\mathrm{gen})}|$,
  networks with < 5 regions) and the two figures.

Because it's regenerated from the live variables on every run, it cannot
drift out of sync with the figures it sits beside — re-run the notebook
(§8) to refresh both. The same content is also rendered inline in the
executed notebook (and in the standalone HTML export).

---

## 6. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | `fdt.dij_pj` + `fdt.perturbability_plots` (`compute_phi_node`) + YEO7 helpers; `apply_plot_config`. |
| 2–4 | Configuration / loader / YEO7 mapping | Model tags, smoke knob, `.mat` loader, and YEO7 partition (62 of 62 regions; the notebook checks the blocks do not overlap). |
| 5 | Compute | Per-condition, per-subject loop: full $2N\times2N$ $\boldsymbol\Gamma$, $\mathbf V_\infty$ → $\mathbf I_\infty$, $\boldsymbol\chi_\infty$ ($x$-block) → $P^{(\mathrm{gen})}$, $S^{(\mathrm{gen})}$; $\mathbf J_{ss}$ ($x$-block) → node-level $\phi$ (primary, §3) and, for comparison, $\mathbf I^{\mathrm{anti}}$ → `phi_iskew`. |
| 9b | `phi` sign-flip check | Region- and network-level sign-flip fraction, `phi` ($\tilde{\mathbf J}_{ss}$) vs. `phi_iskew` ($\mathbf I^{\mathrm{anti}}$) — §3. |
| 6 | YEO7 network profile | §4's per-subject-first, average-last aggregation for all three quantities. |
| 7 | Heatmaps | Three YEO7 × condition heatmaps (influence, susceptibility, signed dynamical). |
| 8 | Rankings | Per-condition top-3 printout for each of the four labels (most influential/susceptible/source-like/sink-like). |
| 9 | Significance | §3's $z$-score table + sign-consistency ranking. |
| 10 | Structural vs dynamical | §2's caveat quantified: correlation + quadrant scatter. |
| 11 | Report | Builds the Markdown report described in §5 from the live results, writes it to `OUT_DIR`, and renders it inline (`display(Markdown(...))`). |

---

## 7. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORMALIZATION` | `True` (tag `[1]`) | Default Hopf-model convention throughout this project. |
| `FREQS_TAG` | `'subject'` | Subject-level intrinsic frequencies. |
| `TAU_LABEL` | `FIT_TAU` (1) | Filename tag, from `fdt.config`. |
| `TASKS` | `['W', 'N3']` | Conditions, W first (the baseline of the summary's ratio). |
| `NPARCELS` / `PARCELLATION` | `62` / `'dk62'` | Regions and filename/CSV tag. |
| `COLSUM_ABS_FLOOR` | `1e-5` | Floor on column-sum denominator, $P^{(\mathrm{gen})}$. |
| `ROWSUM_ABS_FLOOR` | `1e-5` | Floor on row-sum denominator, $S^{(\mathrm{gen})}$ (new, same rationale as `COLSUM_ABS_FLOOR`). |
| `Z_SIG_THRESH` | `2.0` | $\lvert z\rvert$ threshold for a condition to count towards a network's sign-consistency score (§3). |
| `MAX_SUBJECTS` | `None` (smoke knob) | Set to an integer in the fenced block of the configuration cell to truncate the subject loop for a fast check (outputs go to `_smoke_<N>/`). The `FDT_MAX_SUBJECTS` environment-variable line there is commented out. |

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute --inplace 08_influence_susceptibility.ipynb
```

- **Self-contained:** only needs `Hopf_params_subjects_WakeSleep/*.mat` (W and N3).
- **Smoke run:** set `MAX_SUBJECTS = 5` in the configuration cell's smoke-knob block; outputs (figures + report) go to `_smoke_5/`. With 15 subjects per condition the full run is already fast.
- **Standalone HTML report:** `jupyter nbconvert --to html 08_influence_susceptibility.ipynb --output-dir 08_influence_susceptibility/output` renders the executed notebook (equations, tables, figures, §11's auto-narrative) as one self-contained HTML file.
- **Markdown results report:** written automatically by §11 on every execution — no separate command needed; see §5.

---

## 9. Bibliography

- **[TODO: Wake/Sleep (W, N3) fMRI dataset reference — authors (year). *Title.* Journal volume, pages. DOI.]**
- Tzourio-Mazoyer, N. et al. (2002). *Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain.* **NeuroImage** 15, 273–289. https://doi.org/10.1006/nimg.2001.0978
- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Menon, V. (2011). *Large-scale brain networks and psychopathology: a unifying triple network model.* **Trends in Cognitive Sciences** 15(10), 483–506.

---

*Part of the IV–FDT Wake/Sleep notebook set. Previous: [`07_J_flux` — J flux](../07_J_flux/README_07_J_flux.md). Next: [`09_classification` — Classification](../09_classification/README_09_classification.md).*
