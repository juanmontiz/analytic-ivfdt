# 10_regional_statistics.ipynb

**Region- and Yeo7-block-level statistics of the variance-normalised IV-FDT violation, REST1 vs each HCP task (N = 968, paired).** Added 2026-10-30 in response to an internal-review request for regional statistics. Uses only existing per-subject outputs: no model is refitted.

| | |
|---|---|
| **Input** | `FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_<TASK>_..._Tau_[3]_..._nstarts_[10]_..._dk62.mat` (from `04_compute_metrics`); `Hopf_params_subjects_dk62/Hopf_Params_Subjects_<TASK>_...mat` (only to evaluate $\tilde{\mathbf J}_{ss}$ in closed form); `dk62_labels_YEO7.csv` |
| **Output** | `output/Ceff1_Tau3_subject_var/`: `regional_Itot_REST1_vs_tasks.csv` (+`_summary.csv`), `block_Imag_REST1_vs_tasks.csv`, `block_Jflux_REST1_vs_tasks.csv`, `block_REST1_vs_tasks_summary.csv`, `regional_statistics_REST1_vs_tasks.npz`, `summary_10_regional_statistics_HCP.md`, two PNG + PDF figures |
| **Depends on** | `fdt.ivfdt_metrics`, `fdt.yeo7`, `fdt.plot_config`, `scipy.stats`, `statsmodels` |
| **Downstream** | `Figures_main_SM/Figure_SM_15/make_figSM15.py` (panel d) |

## 1. Quantities

The definitions are the same as in the WakeSleep version of this stage:

- Node total $I_{\mathrm{tot}}(i)$.
- Block magnitude $\overline{|I|}_{A,B}$: mean $|I^{(\mathrm{var})}_{ij}|$, all 49 ordered blocks.
- Block flux $\tilde J_{A\to B}$: mean $\tilde J_{ij}$ over $A\times B$, 21 pairs with $A<B$.

$\tilde{\mathbf J}_{ss}$ is evaluated per subject, which takes about 2 min for 968 subjects × 8 conditions. It is exactly antisymmetric (checked to about 1e-15). All 968 × 8 fits are Hurwitz-stable.

## 2. Statistics

- Paired two-sided Wilcoxon signed-rank, task vs REST1. Subject index $k$ is the same participant in every file; the notebook asserts that `subject_id` is identical across tasks.
- Matched-pairs rank-biserial $r=(T_+-T_-)/(T_++T_-)$. **$r>0$ means task > REST1.**
- BH-FDR at q = 0.05: across all 62 × 7 = 434 region tests, across 49 × 7 magnitude-block tests, and across 21 × 7 flux tests.
- With N = 968, almost every test is significant, so **the effect sizes are the read-out**. For orientation, the summary uses conventional |r| bands of 0.1, 0.3 and 0.5.

## 3. Sanity check

REST1 median $I_{\mathrm{tot}}^{\mathrm{RMS}}$ = 0.4494 (published 0.449). The notebook asserts this.

## 4. Results (2026-10-30 run)

See `summary_10_regional_statistics_HCP.md` for the full numbers.

- **Regions:** 414/434 tests have $p_{\mathrm{FDR}}<0.05$. The median region $r$ per task runs from +0.28 (LANGUAGE) to +0.55 (SOCIAL), and the maximum from +0.72 to +0.86. The increase over REST1 is strongest in the frontoparietal control network: its network median $r$ is +0.55 to +0.82, the largest of all networks in every task. Default and Limbic come next. Visual is weakest (+0.04 to +0.39).
- **Exception (LANGUAGE):** bilateral superior and transverse temporal (auditory) cortex shows a *decrease* vs REST1, down to $r=-0.90$ in left transverse temporal.
- **Magnitude blocks:** 41–48/49 blocks are significant per task, with median $r$ from +0.40 to +0.62. The largest effect in every task is Cont,Cont ($r$ = +0.74 to +0.92).
- **Flux blocks:** 18–21/21 pairs are significant per task. Effects are large and mostly negative (median $r$ −0.28 to −0.60). SomMot→SalVentAttn (SomMot→DorsAttn for SOCIAL) drops from a positive REST1 median to about zero in tasks, with $r\approx-0.91$ to $-0.99$. In words, the REST1 net somatomotor outflow is weakened during tasks.

## 5. How to run

```bash
cd 10_regional_statistics
jupyter nbconvert --to notebook --execute --inplace 10_regional_statistics.ipynb --ExecutePreprocessor.timeout=3000
```
The configuration cell holds the `VAR_NORM` / `_metric_prefix` / `_out_suffix` / `_I_label` pattern.
