# 10_regional_statistics.ipynb

**Region- and Yeo7-block-level statistics of the variance-normalised IV-FDT violation, wake (W) vs N3 sleep.** Added 2026-10-30 in response to an internal-review request for regional (not only global) statistics. Uses only existing per-subject outputs: no model is refitted.

| | |
|---|---|
| **Input** | `FDT_Metrics_WakeSleep/Subjects/Ivar_metrics_Subjects_{W,N3}_..._Tau_[1]_..._nstarts_[10]_..._dk62.mat` (from `04_compute_metrics`); `Hopf_params_subjects_WakeSleep/Hopf_Params_Subjects_{W,N3}_...mat` (fitted parameters, only to evaluate $\tilde{\mathbf J}_{ss}$ in closed form); `00_TS_and_Hopf_parameters_WakeSleep_dk62/0_TS_raw_WakeSleep_dk62/TS_{W,N3}_dk62_min200.mat` (participant numbers); `dk62_labels_YEO7.csv` |
| **Output** | `output/Ceff1_Tau1_subject_var/`: CSV tables, `regional_statistics_W_vs_N3.npz`, `summary_10_regional_statistics_WakeSleep.md`, two PNG + PDF figures |
| **Depends on** | `fdt.ivfdt_metrics` (`construct_matrix_A`, `check_Hurwitz_stability`, `solve_Vinf_from_Lyapunov`), `fdt.yeo7`, `fdt.plot_config`, `scipy.stats`, `statsmodels` |
| **Downstream** | `../../figures/Figure_SM_15/make_figSM15.py` (panels a–c) |

## 1. Quantities

All on $\mathbf I^{(\mathrm{var})}=\mathbf S^{-1}\mathbf I_\infty\mathbf S^{-1}$, $\mathbf S=\mathrm{diag}(\mathbf V_\infty)^{1/2}$ ($x$-block). Row = source, column = target.

- Node total $I_{\mathrm{tot}}(i)=[\frac1N\sum_j I^{(\mathrm{var})}_{ij}{}^2]^{1/2}$ and self term $I_{\mathrm{self}}(i)=I^{(\mathrm{var})}_{ii}$ (stored by `04_compute_metrics`; the notebook checks they equal the values recomputed from the stored matrices).
- Block magnitude $\overline{|I|}_{A,B}$ = mean $|I^{(\mathrm{var})}_{ij}|$ over $i\in A$, $j\in B$. $\mathbf I$ is not symmetric, so all 49 ordered blocks are tested; diagonal blocks include $i=j$. This is a mean absolute value, not the RMS $I^{\mathrm{mag}}_{A,B}$ of stage 05.
- Block flux $\tilde J_{A\to B}$ = mean $\tilde J_{ij}$ over $A\times B$, with $\tilde{\mathbf J}_{ss}=\mathbf S^{-1}\mathbf J_{ss}\mathbf S^{-1}$ computed per subject (same function as `07_J_flux`). It is exactly antisymmetric, so only the 21 pairs $A<B$ (Yeo7 order) are tested.

Everything is computed per subject; the statistics come afterwards.

## 2. Statistics

- **Primary:** two-sided Mann–Whitney N3 vs W (n = 15 vs 15, unpaired, because inclusion was decided per stage). Rank-biserial $r=2U_{\mathrm{N3}}/(n_{\mathrm{N3}}n_{\mathrm W})-1$. **$r>0$ means N3 > W.**
- **Robustness:** paired Wilcoxon signed-rank on the 12 participants in both stages (1, 2, 5, 6, 7, 9, 12, 14, 15, 16, 17, 18), with the matched-pairs rank-biserial $r$ (same sign convention). The participant numbers come from the `subjects` field of the stage time-series files. The Zenodo `subject_index_to_participant.csv` was checked against them and agrees (participants and volume counts).
- BH-FDR at q = 0.05: across the 62 regions (separately per metric and test), across the 49 magnitude blocks, and across the 21 flux pairs.

## 3. Sanity checks (run first; the notebook stops if they fail)

- Median global $I_{\mathrm{tot}}^{\mathrm{RMS}}$: W 0.4883, N3 0.4084 (published 0.488 / 0.408).
- Global Mann–Whitney raw $p$ = 0.0042. The manuscript's $p_{\mathrm{FDR}}\approx0.005$ is BH over the nine Fig.-2 brackets, which include the HCP comparisons. Recomputed outside this notebook, it gives 0.0047.

## 4. Results (2026-10-30 run)

See `summary_10_regional_statistics_WakeSleep.md` for the full numbers.

- $I_{\mathrm{tot}}$: 52/62 regions significant after FDR (MW), all with N3 < W. All 62 regions have $r<0$ ($r\in[-0.89,-0.34]$). The effect is strongest in SomMot, SalVentAttn and Vis (network median $r\approx-0.65$ to $-0.69$) and weakest in Cont and Limbic. In the paired test, 22/62 regions are significant after FDR (Vis, SomMot, SalVentAttn, one Limbic).
- $I_{\mathrm{self}}$: 23/62 regions (MW), all N3 < W. Paired: 3/62.
- Block magnitude: 37/49 blocks significant, all N3 < W. Every block involving Vis, SomMot or SalVentAttn is significant. Paired: 10/49.
- Block flux: 3/21 pairs significant after FDR (MW), all with $r>0$: Vis→SomMot, Vis→Default and DorsAttn→Limbic. In these pairs the median goes from about 0 or slightly negative in W to slightly positive in N3, and the block-mean values are small (|median| < 0.006). None survives FDR in the paired test. Treat as weak.

## 5. How to run

```bash
cd 10_regional_statistics
jupyter nbconvert --to notebook --execute --inplace 10_regional_statistics.ipynb
```
It runs in seconds. The configuration cell holds the `VAR_NORM` / `_metric_prefix` / `_out_suffix` / `_I_label` pattern. `VAR_NORM=False` switches to raw $\mathbf I_\infty$ and skips the published-number assertions, which hold only for the var-normalised metric.
