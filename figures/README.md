# Figure assembly

Scripts that build the main-text Figs. 1–5 and the Supplementary figures from the
saved outputs of `../neuro_HCP/`, `../neuro_WakeSleep/` and `../markets/` (or from the
derived-data archive on Zenodo, DOI [10.5281/zenodo.24835553](https://doi.org/10.5281/zenodo.24835553), unpacked at the same paths).

Install the dependencies in their own environment (`pip install -r requirements.txt`);
`build_fig2.py` and `build_fig3.py` also call the **Inkscape** command-line tool (≥ 1.0).

- `sm_style.py` — shared style (fonts, sizes, colours) and the paths to the three
  application folders (`HCP_DIR`, `WS_DIR`, `MARKETS_DIR`, relative to the repository root).
- `Figure_N/` — main figure N. `Figure_SM_N/` — Supplementary figure N.
  Each `make_fig*.py` lists its inputs in its docstring and writes `Figure_*_A4.{pdf,svg,png}`
  next to itself.
- `Figure_2/HCP_WakeSleep_Comparison/` — panel scripts for Fig. 2 (rainclouds, p-value
  matrices, brain maps). It carries its own copy of the `fdt` helper package (`src/fdt/`),
  which differs slightly from the copies in the neuro pipelines; this is deliberate (each
  pipeline is self-contained).
- `tools/adf_power_bandpassed_noise.py`, `tools/ws_decoding_grouped_cv.py` — two small
  supporting checks quoted in the Supplementary Material.

Run each script from its own folder, e.g. `cd Figure_SM_3 && python make_figSM3.py`.

## Assets to obtain separately

These are standard third-party files and are not redistributed here:

| File | What it is | Where it must be |
|---|---|---|
| `AAL90_atlas.nii` | the standard AAL atlas (NIfTI; AAL116 labels, of which the 90 cerebral regions are used) | `Figure_2/HCP_WakeSleep_Comparison/atlases/AAL90_atlas.nii` |
| `lh.aparc.annot`, `rh.aparc.annot` | FreeSurfer `fsaverage` Desikan–Killiany annotations (`$FREESURFER_HOME/subjects/fsaverage/label/`) | `Figure_2/HCP_WakeSleep_Comparison/atlases/` |

The `fsaverage5` surface itself is downloaded automatically by nilearn.

## Manual steps for Figs. 2 and 3

**Fig. 2 — metrics files.** The scripts in `Figure_2/HCP_WakeSleep_Comparison/`
(`plot_raincloud_comparison_WN3_HCP.py`, `plot_brain_Itot.py`, and the auxiliary
`plot_raincloud_HCP_tasks.py`, `plot_raincloud_WN3.py`, `plot_rest1_vs_w.py`) read the
per-subject metrics from **their own folder** (`METRICS_DIR = HERE`):

- `Ivar_metrics_Subjects_{TASK}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat`
  for the 8 HCP conditions, from `../neuro_HCP/FDT_Metrics_HCP/Subjects/`;
- `Ivar_metrics_Subjects_{W,N3}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat`
  from `../neuro_WakeSleep/FDT_Metrics_WakeSleep/Subjects/`.

Copy or symlink these ten files into `Figure_2/HCP_WakeSleep_Comparison/`, e.g.

```bash
cd Figure_2/HCP_WakeSleep_Comparison
ln -s ../../../neuro_HCP/FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_*_Tau_\[3\]_*.mat .
ln -s ../../../neuro_WakeSleep/FDT_Metrics_WakeSleep/Subjects/Ivar_metrics_Subjects_*_Tau_\[1\]_*.mat .
python plot_raincloud_comparison_WN3_HCP.py     # -> output_raincloud/
python plot_brain_Itot.py                       # -> output_brain/
```

(or edit `METRICS_DIR` / the `.mat` path helper at the top of each script).

**Fig. 2 — panels.** `build_fig2.py <svg_dir> <out.svg>` expects `<svg_dir>/2a.svg … 2f.svg`.
Convert each panel PDF with
`inkscape <panel>.pdf --export-type=svg --export-plain-svg --export-filename=<svg_dir>/<id>.svg`:

| Panel | Source PDF (in `Figure_2/HCP_WakeSleep_Comparison/`) |
|---|---|
| 2a | `output_raincloud/raincloud_I_inf_var_global_tot_RMS_sub.pdf` |
| 2b | `output_raincloud/pvalue_matrix_I_inf_var_global_tot_RMS_sub.pdf` |
| 2c | `output_raincloud/raincloud_rho_brk_sub.pdf` |
| 2d | `output_raincloud/pvalue_matrix_rho_brk_sub.pdf` |
| 2e | `output_brain/brain_Itot_REST1_vs_SOCIAL_magma.pdf` |
| 2f | `output_brain/brain_Itot_N3_vs_W_magma.pdf` |

**Fig. 3 — panels.** `build_fig3.py <svg_dir> <out.svg> [grid|vertical]` expects
`<svg_dir>/3a1.svg … 3e2.svg` (same Inkscape conversion):

| Panels | Source PDF |
|---|---|
| 3a1, 3b1, 3c1, 3d1 (current heatmaps: HCP REST1, HCP SOCIAL, W, N3) | `Figure_3/panels_flux/<id>.pdf`, written by `make_flux_panels.py` |
| 3a2, 3b2, 3c2, 3d2 (chord diagrams) | `Figure_3/chords/<id>.pdf`, written by `make_chords.py` (`make_flux_panels.py` also writes an alternative version to `panels_flux/<id>.pdf`) |
| 3e1 | `../neuro_HCP/08_influence_susceptibility/output/Ceff1_Tau3_subject/IVFDT_HCP_influence_susceptibility_yeo7_profile.pdf` |
| 3e2 | `../neuro_WakeSleep/08_influence_susceptibility/output/Ceff1_Tau1_subject/IVFDT_WakeSleep_influence_susceptibility_yeo7_profile.pdf` |

`make_flux_panels.py` and `make_chords.py` read
`{neuro_HCP,neuro_WakeSleep}/07_J_flux/output/Ceff1_Tau{3,1}_subject_var/J_flux_results.npz`.
