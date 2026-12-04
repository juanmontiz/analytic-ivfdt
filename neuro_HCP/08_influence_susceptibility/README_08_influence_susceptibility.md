# 08_influence_susceptibility.ipynb

**Which YEO7 network is more *influential* (drives the rest of the network) vs more *susceptible* (is driven by the rest), per HCP task condition.**

| | |
|---|---|
| **Input** | Subject-level Hopf parameters (self-contained — recomputes everything directly, no dependency on any other notebook's output) |
| **Output** | PNG + PDF under `08_influence_susceptibility/output/`, a standalone HTML export, and a per-run Markdown results report (`IVFDT_HCP_influence_susceptibility_report.md`, §5) saved alongside the figures |
| **Depends on** | `functions_FDT_Dij_Pj_analytic_v1.py` (`compute_S_gen`, new), `functions_FDT_perturbability_plots_v1.py` (`compute_phi_node`, new), `functions_FDT_YEO7_networks.py` |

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

Per HCP task condition, per YEO7 network: is it a net **driver** of the
rest of the network, or is it net **driven**? Two independent,
complementary lenses answer this, both built from this project's existing
IV-FDT construction — no new model fit, only new node-level quantities and
new aggregations:

- **Structural** (static susceptibility $\boldsymbol\chi_\infty=\boldsymbol\Gamma^{-1}$):
  column-sum ratio $P^{(\mathrm{gen})}_j$ (perturbability/influence) and
  row-sum ratio $S^{(\mathrm{gen})}_i$ (susceptibility, new) — §2.
- **Dynamical** (antisymmetric probability current): node-level signed
  row-sum $\phi_i$ (new) — §3.

This is a **cross-sectional structural/dynamical classification** (which
DK62/YEO7 nodes are hubs vs. followers, per task) — not a time-resolved
precursor/early-warning signal (no sliding-window OU fit exists in this
pipeline; see `influential_influenced_nodes.md` for the cross-session
proposal this notebook grew out of).

**Self-contained**: $P^{(\mathrm{gen})}$ and the antisymmetric current are
recomputed here directly from the fitted Hopf parameters.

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
(`functions_FDT_Dij_Pj_analytic_v1.py`) with the same floor-guard: entries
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
z-scored stationary probability current (same recipe as `07_J_flux`), not the original $\mathbf I^{\mathrm{anti}}$
basis. $\mathbf I^{\mathrm{anti}}$ is the antisymmetric part of the
($\boldsymbol\Gamma^{-1}$-transformed) IV-FDT matrix — not coordinate-covariant,
per the manuscript decision already applied to `07_J_flux`'s main-text flux
figure — so its sign can disagree with the true current. It is kept in this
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
(`functions_FDT_perturbability_plots_v1.py`) is the node-resolution row-sum,
generic over any antisymmetric input: **signed**, $\phi_i>0$ ⇒ node/network
$i$ is a net *source* (influential, drives the rest); $\phi_i<0$ ⇒ net
*sink* (susceptible, driven by the rest). Unlike
$P^{(\mathrm{gen})}$/$S^{(\mathrm{gen})}$, no $\lvert\cdot\rvert$ is taken —
the sign is the classification. §9b of the notebook measures how often the
node-level sign of `phi` differs between the $\tilde{\mathbf J}_{ss}$ basis and
the old $I^{\mathrm{anti}}$ basis (reported in the generated report).

Because raw $\phi$ magnitudes are tiny, direction is only trusted where it
is statistically resolvable:

$$
z_{a,\text{task}} = \frac{\overline{\phi}_{a,\text{task}}}{\mathrm{SEM}(\phi_{a,\text{task}})},
\qquad
\text{consistency}(a) = \sum_{\text{task}} \operatorname{sign}\!\big(z_{a,\text{task}}\big)\, \mathbb{1}\!\left[\,|z_{a,\text{task}}| > 2\,\right]
$$

i.e. count a task towards network $a$'s source/sink tally only when its
$\overline{\phi}$ is resolved at $>2$ SEM from zero, then sum signs across
tasks — a network with a consistently positive (or negative) sign across
most tasks is a reliable driver (or follower); a network whose sign flips by
task has a task-dependent role instead of a fixed one.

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
   cancellation (worst at rest, near bifurcation). Averaging $\Gamma^{-1}$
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
08_influence_susceptibility/output/Ceff<C>_Tau<T>_<freqs>/IVFDT_HCP_influence_susceptibility_report.md
```

Section §11 of the notebook builds this file from the live in-memory
results (no hardcoded text): it recaps the equations above, then reports,
for that run —

- the $P^{(\mathrm{gen})}$ and $S^{(\mathrm{gen})}$ YEO7 × task median tables (§4),
- the $\phi$ z-score table and sign-consistency ranking,
- $\mathrm{corr}(P^{(\mathrm{gen})}, S^{(\mathrm{gen})})$ across all task ×
  network cells (the structural/dynamical cross-check — see §2's caveat),
- a Key quantities table (task with largest/smallest max $|z|$, most
  consistent source/sink network and score, REST1-vs-task ratio of
  $|P^{(\mathrm{gen})}|$, networks with < 5 parcels) and the two figures.

Because it's regenerated from the live variables on every run, it cannot
drift out of sync with the figures it sits beside — re-run the notebook
(§8) to refresh both. The same content is also rendered inline in the
executed notebook (and in the standalone HTML export).

---

## 6. Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Imports | `Dij_Pj` (+ new `compute_S_gen`) + perturbability-plot (+ new `compute_phi_node`) + YEO7 helpers; `apply_plot_config('paper')`. |
| 2–4 | Configuration / loader / YEO7 mapping | Model tags, smoke knob, `.mat` loader, and YEO7 partition (§7). |
| 5 | Compute | Per-task, per-subject loop: full $2N\times2N$ $\boldsymbol\Gamma$, $\mathbf V_\infty$ → $\mathbf I_\infty$, $\boldsymbol\chi_\infty$ ($x$-block) → $P^{(\mathrm{gen})}$, $S^{(\mathrm{gen})}$; $\mathbf J_{ss}$ ($x$-block) → node-level $\phi$ (primary, §3) and, for comparison, $\mathbf I^{\mathrm{anti}}$ → `phi_iskew`. |
| 9b | `phi` sign-flip check | Parcel- and network-level sign-flip fraction, new `phi` ($\tilde{\mathbf J}_{ss}$) vs. `phi_iskew` ($\mathbf I^{\mathrm{anti}}$) — §3's 2026-09-03 update note. |
| 6 | YEO7 network profile | §4's per-subject-first, average-last aggregation for all three quantities. |
| 7 | Heatmaps | Three YEO7 × task heatmaps (influence, susceptibility, signed dynamical). |
| 8 | Rankings | Per-task top-3 printout for each of the four labels (most influential/susceptible/source-like/sink-like). |
| 9 | Significance | §3's $z$-score table + sign-consistency ranking. |
| 10 | Structural vs dynamical | §2's caveat quantified: correlation + quadrant scatter. |
| 11 | Report | Builds the Markdown report described in §5 from the live results, writes it to `OUT_DIR`, and renders it inline (`display(Markdown(...))`). |

---

## 7. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `CEFF_NORMALIZATION` | `True` (tag `[1]`) | Default Hopf-model convention throughout this project. |
| `FREQS_TAG` | `'subject'` | Subject-level intrinsic frequencies. |
| `TAU_LABEL` | `2` | Filename tag. |
| `COLSUM_ABS_FLOOR` | `1e-5` | Floor on column-sum denominator, $P^{(\mathrm{gen})}$. |
| `ROWSUM_ABS_FLOOR` | `1e-5` | Floor on row-sum denominator, $S^{(\mathrm{gen})}$ (new, same rationale as `COLSUM_ABS_FLOOR`). |
| `Z_SIG_THRESH` | `2.0` | $\lvert z\rvert$ threshold for a task to count towards a network's sign-consistency score (§3). |
| `MAX_SUBJECTS` | `None` (smoke knob) | `FDT_MAX_SUBJECTS` env var truncates the subject loop for fast checks; fenced block, deletable without trace. |

---

## 8. How to run

```bash
jupyter nbconvert --to notebook --execute --inplace 08_influence_susceptibility.ipynb
```

- **Self-contained:** only needs `Hopf_params_subjects_dk62/*.mat`.
- **Smoke run:** `FDT_MAX_SUBJECTS=20 jupyter nbconvert --to notebook --execute --inplace 08_influence_susceptibility.ipynb` isolates outputs (figures + report) under `_smoke_20/`.
- **Standalone HTML report:** `jupyter nbconvert --to html 08_influence_susceptibility.ipynb --output-dir 08_influence_susceptibility/output` renders the executed notebook (equations, tables, figures, §11's auto-narrative) as one self-contained HTML file.
- **Markdown results report:** written automatically by §11 on every execution — no separate command needed; see §5.

---

## 9. Bibliography

- Yeo, B. T. T. et al. (2011). *The organization of the human cerebral cortex estimated by intrinsic functional connectivity.* **Journal of Neurophysiology** 106(3), 1125–1165.
- Menon, V. (2011). *Large-scale brain networks and psychopathology: a unifying triple network model.* **Trends in Cognitive Sciences** 15(10), 483–506.

---

*Part of the [IV–FDT HCP notebook set](../README.md). Previous: [`07_J_flux` — J flux](../07_J_flux/README_07_J_flux.md). Next: [`09_classification` — Classification](../09_classification/README_09_classification.md).*
