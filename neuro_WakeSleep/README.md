# IV–FDT — Wake/Sleep (W vs. N3) notebooks

Same analysis pipeline as [`../neuro_HCP/`](../neuro_HCP/README.md), applied to
fMRI recorded during wakefulness (W) and deep sleep (N3), Desikan–Killiany 62-region
parcellation (DK62: the cortical subset of DBS80; all 62 regions assigned to Yeo7 networks in
`dk62_labels_YEO7.csv`). 15 subjects per stage (recordings of at least 200 volumes; 12
participants contribute to both W and N3); TR = 2.08 s; fitting lag `FIT_TAU = 1`, held-out
lag `INDEP_TAU = 2`, 10 multistarts (`FIT_NSTARTS`), see `src/fdt/config.py`.

The stage numbering, configuration conventions (`src/fdt/config.py`, environment
overrides `FDT_*`) and run order are those documented in `../neuro_HCP/README.md`.
Stages 11 and 12 exist only for HCP. Each stage folder has its own README.
(`01_stationarity_checks/README_Stationarity_Checks_HCP_Data.md` keeps its HCP file
name; its content applies to this dataset.)

This folder ships its own copy of the helper package (`src/fdt/`), which differs
slightly from `../neuro_HCP/src/fdt/`; the duplication is deliberate so that each
pipeline is self-contained. Install the dependencies in a separate environment:
`pip install -r requirements.txt`.

## Data

- **Sleep time series (inputs)** are **restricted** and are not included; they are
  available from the original authors on request.
- **Structural connectivity** `SC_dk62HARDIFULL.mat` (variable `SC_dk62HARDI`) is the
  same matrix used for HCP, from the Zenodo deposit of Roffet, Deco, Delrieux & Patow,
  *Sci. Rep.* **15**, 41005 (2025), doi:10.1038/s41598-025-24702-4; data DOI
  [10.5281/zenodo.14508469](https://doi.org/10.5281/zenodo.14508469) (group-average DBS80
  matrix from multi-shell dMRI of 32 HCP participants; the 62 cortical regions are used).
- **Derived data** (fitted Hopf parameters, per-subject IV–FDT metrics, figure source
  data) are on Zenodo (DOI: [10.5281/zenodo.24835553](https://doi.org/10.5281/zenodo.24835553)); with them every stage from `01`
  onwards runs without the restricted time series.

Expected locations (all relative to this folder):

- time series, frequencies, SC and fits: `00_TS_and_Hopf_parameters_WakeSleep_dk62/`
  (`FDT_DATA_ROOT` default; subtrees `0_TS_raw_WakeSleep_dk62/`,
  `1_Freqs_Python_WakeSleep_dk62/`, `2_Ceff_fitting_Python_WakeSleep_dk62/`)
- selected subject-level fits (Zenodo): `Hopf_params_subjects_WakeSleep/`
- per-subject IV–FDT metrics (Zenodo, or written by stage 04): `FDT_Metrics_WakeSleep/Subjects/`
