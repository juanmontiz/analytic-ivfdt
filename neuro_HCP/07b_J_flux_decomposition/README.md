# 07b — Sources and stability of the directed block flux (HCP and sleep)

Scripts behind the flux-source and robustness analyses of the Supplementary Information
(Section "Sources of the directed flux" and the additivity/stability checks cited from
Figure 3). They were the appendices of `Figures_main_SM/Figure_3/Figure_3_discussion.md`
and moved here on 2026-11-15.

| Script | What it does | Output |
|---|---|---|
| `flux_decomposition.py` | Recomputes $\tilde{\mathbf J}_{ss}$ per subject from the fitted Hopf parameters and its Yeo7 block average, for the full fit and for three simplified versions (symmetric coupling; homogeneous nodes; both removed). Prints the per-network out-flux and the correlations between versions. | stdout |
| `additivity_stability.py` | Checks that the full block flux is approximately the sum of its C-asymmetry and frequency-difference parts; split-half reliability (Spearman–Brown), bootstrap stability of the signs of the 21 network pairs and of the most influential network. | stdout |

Both scripts use the package `fdt` in `neuro_HCP/src/` (`construct_matrix_A`, `load_yeo7_mapping`)
and the file `dk62_labels_YEO7.csv` of the application folder.

## Inputs

The per-subject Hopf fits are not in the repository. They are produced by the stage-00
fitting (`neuro_HCP/00_…`, `neuro_WakeSleep/00_…`) or obtained from the Zenodo deposit listed in
the top-level README. Expected files:

```
<HCP root>/Hopf_params_subjects_dk62/Hopf_Params_Subjects_{REST1,SOCIAL}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat
<WakeSleep root>/Hopf_params_subjects_WakeSleep/Hopf_Params_Subjects_{W,N3}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat
```

By default the roots are `neuro_HCP/` and `neuro_WakeSleep/` of this repository. Override them
with the environment variables `FDT_HCP_ROOT` and `FDT_WS_ROOT` if the fits live elsewhere.

## Running

```bash
cd neuro_HCP/07b_J_flux_decomposition
python flux_decomposition.py --max-subjects 300   # default; HCP capped at 300 for speed (~2 min, 4 threads)
python additivity_stability.py                    # caps HCP at 150 subjects per condition; seed 0
```

## Checks

On the same fits, the outputs of these scripts were compared line by line with the original
appendix code (first 3 subjects for `flux_decomposition.py`; 20 subjects and 20 resamples for
`additivity_stability.py`): identical.
