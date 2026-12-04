# Analytical FDT Applications

Code accompanying the manuscript

> J. M. Monti, T. Berjaga-Buisan, S. M. Geli, Y. Sanz Perl, M. L. Kringelbach, G. Deco,
> *Closed-form quantification of nonequilibrium in linear Langevin systems* (2026, in preparation).

For a linear Langevin (Ornstein–Uhlenbeck) system the integral violation of the
fluctuation–dissipation theorem has a closed form,

$$\mathbf{I}_\infty = \boldsymbol{\mathcal V}_\infty - \tfrac{1}{2}\,\boldsymbol{\Gamma}^{-1}\mathbf{Q},$$

computable directly from the fitted drift and noise matrices, without simulation or
perturbation experiments. This repository applies it to two empirical systems:

| Directory | Application | Model |
|---|---|---|
| [`neuro_HCP/`](neuro_HCP/README.md) | Whole-brain fMRI, Human Connectome Project (968 subjects; REST1 + 7 tasks), Desikan–Killiany 62-region parcellation | Linearised Hopf (Stuart–Landau) model with fitted effective connectivity |
| [`neuro_WakeSleep/`](neuro_WakeSleep/README.md) | Whole-brain fMRI, wakefulness (W) vs. deep sleep (N3), DK62 | Same pipeline as `neuro_HCP/` |
| [`markets/`](markets/README.md) | Daily log-returns of US equities (S&P 500 constituents, curated 11/22-stock GICS panels, 1985–present) in sliding windows | Multivariate OU fitted per window |
| [`figures/`](figures/README.md) | Assembly scripts for main Figs. 1–5 and the Supplementary figures | — |

Each subdirectory keeps its own README(s) with the stage-by-stage documentation.

## Installation

Python ≥ 3.10. Each application is self-contained and has its own `requirements.txt`;
use **one environment per subfolder** (the neuro pipelines were run with pandas 2.3,
the markets pipeline with pandas 3):

```bash
cd neuro_HCP          # or neuro_WakeSleep, markets, figures
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Subfolder | Requirements | Notes |
|---|---|---|
| `neuro_HCP/` | `neuro_HCP/requirements.txt` (pinned) | also `pip install -e .` via `pyproject.toml` (optional) |
| `neuro_WakeSleep/` | `neuro_WakeSleep/requirements.txt` (pinned, same as HCP) | |
| `markets/` | `markets/requirements.txt` (floors verified with pandas 3) | needs network access for `yfinance` |
| `figures/` | `figures/requirements.txt` (pinned) | also needs the **Inkscape** CLI (≥ 1.0; used with 1.4) for `build_fig2.py` / `build_fig3.py` |

Each pipeline also carries its own copy of the small helper package `fdt`
(`neuro_HCP/src/fdt/`, `neuro_WakeSleep/src/fdt/`,
`figures/Figure_2/HCP_WakeSleep_Comparison/src/fdt/`). The copies differ slightly and
are kept separate on purpose, so that each pipeline is self-contained; scripts and
notebooks put their own `src/` on `sys.path` (no installation needed). Do not install
two of them into the same environment.

## Data

No data are stored in this repository.

| Data | Source | Expected location |
|---|---|---|
| HCP DK62-parcellated BOLD time series (968 subjects; REST1 + 7 tasks) **and** structural connectivity `SC_dk62HARDIFULL.mat` / `SC_dk62HARDI.npy` | Zenodo deposit of Roffet, Deco, Delrieux & Patow, *Sci. Rep.* **15**, 41005 (2025), doi:[10.1038/s41598-025-24702-4](https://doi.org/10.1038/s41598-025-24702-4); data DOI [10.5281/zenodo.14508469](https://doi.org/10.5281/zenodo.14508469). The SC is a group-average DBS80 matrix from multi-shell diffusion MRI of 32 HCP participants; its 62 cortical regions are used. HCP Data Use Terms apply. | `$FDT_DATA_ROOT` (default `neuro_HCP/data/HCP_DK62/`), then `neuro_HCP/setup_data_links.sh`; see `neuro_HCP/README.md` |
| Wake/N3 sleep fMRI time series (DK62) | Restricted; available from the original authors on request | `neuro_WakeSleep/00_TS_and_Hopf_parameters_WakeSleep_dk62/`; see `neuro_WakeSleep/README.md` |
| Equity prices | Downloaded from Yahoo Finance with `yfinance` by `markets/0_load_financial_data.py` (ticker panels defined in that file). Adjusted prices are revised over time, so a fresh download may differ slightly from the cached copy used in the paper. | cached to `markets/data/` on first run |
| Derived data: fitted Hopf and OU parameters, per-subject IV–FDT metrics, sliding-window results, figure source data | Zenodo, DOI: `ZENODO_DOI_PLACEHOLDER` | `neuro_HCP/Hopf_params_subjects_dk62/`, `neuro_HCP/FDT_Metrics_HCP/Subjects/`, `neuro_WakeSleep/Hopf_params_subjects_WakeSleep/`, `neuro_WakeSleep/FDT_Metrics_WakeSleep/Subjects/`, stage `output/` folders, `markets/Results_notebook_overlapping_windows_causal/` |
| HCP fits at τ = 2 (reference lag of `neuro_HCP/12_tau_sensitivity/`) | Not deposited: rerun the stage-00 fitting with `--tau 2` | `neuro_HCP/Hopf_params_subjects_dk62/` |
| Figure assets (standard third-party files, obtain separately) | AAL90 atlas NIfTI (standard AAL atlas); FreeSurfer `fsaverage` `lh.aparc.annot` / `rh.aparc.annot` (`$FREESURFER_HOME/subjects/fsaverage/label/`) | `figures/Figure_2/HCP_WakeSleep_Comparison/atlases/AAL90_atlas.nii`, `.../atlases/lh.aparc.annot`, `.../atlases/rh.aparc.annot` |

With the derived-data archive, every stage after model fitting, and every figure, can
be reproduced without the raw time series. Every stage writes to its own `output/`
folder (git-ignored); the markets notebooks write to
`markets/Results_notebook_overlapping_windows_causal/<TICKER_SET>/<run tag>/`.

## Pipeline order

### Neuro (HCP and Wake/Sleep — same numbering)

| Stage | What it does |
|---|---|
| `00_*_TS_and_Hopf_parameters/` | Preprocess BOLD, estimate per-parcel peak frequencies (`1_Freqs_*`), fit effective connectivity and noise of the linearised Hopf model at group and subject level (`2_Ceff_fitting_*`) |
| `01_stationarity_checks/` | Stationarity and covariance-stability checks of the time series |
| `02_gof_fixed_lag/`, `03_gof_independent_lag/` (`03a_gof_tier1_audit/`) | Goodness of fit at the fitted lag and at a held-out lag |
| `04_compute_metrics/` | Closed-form $\mathbf I_\infty^{(\mathrm{var})}$ per subject and condition |
| `05_IV-FDT_metrics/` | Node, global and block (Yeo-7) IV–FDT metrics, order parameter $\rho_{\mathrm{brk}}$ |
| `06_null_distribution/` | Detailed-balance surrogate null (simulate → refit → compare) |
| `07_J_flux/` (`07a_J_flux_parcel_consistency/`) | Stationary probability current $\tilde{\mathbf J}_{ss}$ between networks |
| `08_influence_susceptibility/` | Influence vs. susceptibility profiles |
| `09_classification/` | Condition decoding from IV–FDT features |
| `11_complementary_nonequilibrium_metrics/` (HCP only) | Comparison with entropy production, INSIDEOUT, perturbability |
| `12_tau_sensitivity/` (HCP only) | Choice of the fitting lag $\tau$ |

Order: 00 → (01, 02, 03 → 03a) → 04 → 05, 07, 09; 06, 08, 11, 12 are independent once the fits exist.
See `neuro_HCP/README.md` ("Run order") for the exact commands.

### Markets

`0_load_financial_data.py` → `1_ts_processing.py` → `2_stationarity_checks.py` →
`3_ou_parameters_fitting.py` → `4*_` goodness of fit / window validation → `5_ivfdt_core.py`
→ `6_ivfdt_plotting.py`, `7_results_writer.py`. The numbered modules are driven by
`IVFDT_Markets_Standard_OU_windows_overlapping.ipynb` (batch runner:
`run_Notebook_Market_Overlapping_Main_parallel.py`, uses papermill); appendices:
`*_Appendix_Financial_Crises.ipynb`, `*_Appendix_Holdout_Validation.ipynb`,
`*_Appendix_Node_Crisis_Influence.ipynb`. See `markets/README.md` and `markets/QUICKSTART.md`.

## Reproducing the figures

All figure scripts read the saved outputs of the stages above (or the Zenodo archive placed at the same paths).

| Figure | Script(s) | Inputs |
|---|---|---|
| Fig. 1 (schematic) | `figures/Figure_1/make_fig1.py` | per-subject IV-FDT metrics `neuro_HCP/FDT_Metrics_HCP/Subjects/` (REST1, SOCIAL) and `neuro_WakeSleep/FDT_Metrics_WakeSleep/Subjects/` (W, N3), for the panel-c inset (derived data, see Data) |
| Fig. 2 (HCP vs. W/N3 magnitude) | `figures/Figure_2/HCP_WakeSleep_Comparison/plot_*.py` → `figures/Figure_2/build_fig2.py <svg_dir> <out.svg>` | per-subject metrics `Ivar_metrics_Subjects_*.mat` (stage 04 of both neuro pipelines), read from the script folder; atlas files in `atlases/` |
| Fig. 3 (probability current, influence) | `figures/Figure_3/make_flux_panels.py`, `make_chords.py` → `build_fig3.py` | `07_J_flux/output/`, `08_influence_susceptibility/output/` of both neuro datasets |
| Fig. 4 (markets, crises) | `figures/Figure_4/make_fig4.py` | markets sliding-window `.npz` (TICKERS_1985_2_GICS) |
| Fig. 5 (markets, node-level precursors) | `figures/Figure_5/make_fig5.py` | markets `.npz` + `markets/node_crisis_influence.py` |
| Supplementary Figs. 1–14 | `figures/Figure_SM_N/make_figSMN.py` (shared style/paths in `figures/sm_style.py`) | stage outputs listed in each script's docstring |

Run each script from its own folder, e.g. `cd figures/Figure_4 && python make_fig4.py`.
Figs. 2 and 3 need two manual steps (pointing the Fig. 2 scripts at the metrics files and
copying the panel PDFs into place); they are written out in [`figures/README.md`](figures/README.md).

## License and citation

Code: MIT License (see `LICENSE`). The data the code operates on are not covered by
this licence and keep their own terms (HCP Data Use Terms; Wake/Sleep data-sharing
agreement; Yahoo Finance terms for downloaded prices).

Please cite the paper and the software; see `CITATION.cff`.
