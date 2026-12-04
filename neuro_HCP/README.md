# IV–FDT — HCP notebooks

Curated, reproducible notebooks and analyses computing the **HCP
(neuroscience) analyses** of the analytic integral violation of the
fluctuation–dissipation theorem (IV–FDT).

The IV–FDT object is computed in closed form from an Ornstein–Uhlenbeck fit
of the linearised Hopf whole-brain model,

$$\mathbf{I}_\infty = \boldsymbol{\mathcal V}_\infty - \tfrac{1}{2}\,\boldsymbol{\Gamma}^{-1}\mathbf{Q},$$

and z-scored to the variance-normalised form $\mathbf{I}_\infty^{(\mathrm{var})}$.

## Narrative order (2026-09-03)

The numbered prefix on every notebook/directory in this tree reflects one
methodological narrative, not just an arbitrary run order: **does the model
deserve trust → compute the observable → how far from equilibrium →
is that real → which direction does it flow → who drives whom → does it
matter behaviorally → what does it cost physically.**

| # | Tier | Unit | Question answered |
|---|---|---|---|
| 01 | 0 — Model validity | [`01_stationarity_checks/`](01_stationarity_checks/README_Stationarity_Checks_HCP_Data.md) | Does the fitted OU/Hopf model's stationarity assumption hold? |
| 02 | 0 — Model validity | [`02_gof_fixed_lag/`](02_gof_fixed_lag/README_GoF_LinHopf.md) | Does the fit reproduce empirical lagged covariance (primary GoF)? |
| 03 | 0 — Model validity | [`03_gof_independent_lag/`](03_gof_independent_lag/README_GoF_independent_lag.md) | Held-out, untargeted-lag cross-check of 02. (`03a_gof_tier1_audit/` is an internal audit of 02/03, not a narrative step.) |
| 04 | 1 — Core computation | [`04_compute_metrics.ipynb`](04_compute_metrics/README_04_compute_metrics.md) | Compute $\mathbf{I}_\infty^{(\mathrm{var})}$ per subject/condition (infrastructure, not itself a finding). |
| 05 | 2 — Magnitude | [`05_IV-FDT_metrics.ipynb`](05_IV-FDT_metrics/README_05_IV-FDT_metrics.md) | How far from equilibrium? Node/global/block IV–FDT metrics: global $\rho_{\mathrm{brk}}$ (main text), node-wise summaries, and YEO7 block-reduced quantities (SM). |
| 06 | 3 — Is it real? | [`06_null_distribution/`](06_null_distribution/README_null-test.md) | Is the skew/sym magnitude signal real, or estimation noise? (surrogate-refit null model) |
| 07 | 4 — Direction | [`07_J_flux.ipynb`](07_J_flux/README_07_J_flux.md) | Which direction does probability flow? $\tilde{\mathbf{J}}_{ss}$, the coordinate-covariant z-scored current (main text). ([`07a_J_flux_parcel_consistency_check.ipynb`](07a_J_flux_parcel_consistency/README_07a_J_flux_parcel_consistency.md) is a one-off parcel-level robustness audit of this notebook's Yeo7 block-level significance, not a narrative step.) |
| 07b | 4 — Direction (sources) | [`07b_J_flux_decomposition/`](07b_J_flux_decomposition/README.md) | Which sources shape $\tilde{\mathbf{J}}_{ss}$ (C asymmetry vs. frequency differences), additivity, and split-half/bootstrap stability of the flux. Scripts from the flux-source section of the SI. |
| 08 | 5 — Response (apply) | [`08_influence_susceptibility.ipynb`](08_influence_susceptibility/README_08_influence_susceptibility.md) | Who drives, who is driven? Influence ($P^{(\mathrm{gen})}$) vs. susceptibility ($S^{(\mathrm{gen})}$) vs. signed current $\phi$ (main text). |
| 09 | 6 — Behavioral relevance | [`09_classification.ipynb`](09_classification/README_09_classification.md) | Does the IV–FDT signal carry real, task-decodable information? |
| 11 | 7 — Physical grounding | [`11_complementary_nonequilibrium_metrics/`](11_complementary_nonequilibrium_metrics/) | What does it cost physically, and how does it compare with other irreversibility measures? Four sub-studies: `perturbability_vs_deco/` (formula equivalence with Deco et al. 2023), `epr_decomposition/` (oscillatory/non-normal split of the entropy production $\Phi$), `decomposition_vs_global/` (that split vs. the global IV-FDT magnitudes), `insideout_vs_analytical/` (model-free INSIDEOUT index, Deco et al. 2022, vs. $\rho_{\mathrm{brk}}$, $\mathrm{RMS}(\mathbf J_{ss})$ and a magnitude control). Results: the generated report (see Reports). |
| 12 | — Fit configuration | [`12_tau_sensitivity/`](12_tau_sensitivity/README_12_tau_sensitivity.md) | How is the fitting lag $\tau$ chosen? A criterion on the FC fit, applied to candidate fits at several lags and replicated across tasks; not a narrative step, but the justification of `FIT_TAU`. |

An earlier notebook, `IVFDT_HCP_5_noneq_flux.ipynb` (retired 2026-09-03, not
included), plotted the same $\mathbf{I}_\infty^{\mathrm{skew}}$-based
directed statistic as `05_IV-FDT_metrics`'s former Panel B, both now
superseded by `07_J_flux.ipynb`'s $\tilde{\mathbf{J}}_{ss}$.

## Run order

Full run after a refit — the ordering matters at two points, marked below:

```bash
# 0. point the tree at the new fits
#    edit FIT_TAU / FIT_NSTARTS in src/fdt/config.py, or export FDT_FIT_*
./setup_data_links.sh          # refuses if no fit exists at that tag

# 1. model-validity gate
#    02 and 03 write the saved reports that 03a re-checks, so they come first
(cd 02_gof_fixed_lag        && python GoF_batch_run_analysis.py \
                               && jupyter nbconvert --to notebook --execute --inplace GoF_LinHopf_comparison.ipynb)
(cd 03_gof_independent_lag  && ./run_stage.sh)

# 2. tests -- AFTER 02/03, because tests/test_gof_tier1_neuro.py exercises the
#    03a audit, which reads 02's and 03's saved reports for the current tag
pytest -q

# 3. the stages, in the dependency order listed below
```

**Why the two ordering constraints:**

- `03a_gof_tier1_audit/` reads `02_gof_fixed_lag/output/` and
  `03_gof_independent_lag/output/` and cross-checks them against
  an independent recompute from the raw `.mat`. It cannot run before they have
  been regenerated at the current `FIT_TAU`/`FIT_TAG` — it will say so by name
  rather than raising a bare `FileNotFoundError`.
- `pytest` is therefore not a pre-flight check after a refit; it depends on
  step 1 having run.

1. **`01_stationarity_checks/`, `02_gof_fixed_lag/`, `03_gof_independent_lag/`** — model-validity gate; no dependency on `04_compute_metrics`, can run first or in parallel.
2. **`04_compute_metrics.ipynb`** — writes the per-condition metrics/matrices to `FDT_Metrics_HCP/Subjects/` that `05_IV-FDT_metrics`, `07_J_flux`, and `09_classification` consume.
3. **`05_IV-FDT_metrics.ipynb`, `09_classification.ipynb`** — consume those metrics. **`06_null_distribution/`** — independent synthetic-data pipeline (own internal `1_/2_/3_` sub-stages), no dependency on step 2.
4. **`07_J_flux.ipynb`** — recomputes from Hopf params directly (like `08_influence_susceptibility`) but also reads `04_compute_metrics`'s saved metrics for its $\mathbf{I}_\infty^{\mathrm{skew}}$ comparison panel; run `04_compute_metrics` first.
5. **`08_influence_susceptibility.ipynb`** — self-contained (recomputes from Hopf params); can run independently.
6. **`11_complementary_nonequilibrium_metrics/`** — self-contained (reads Hopf params + saved `04_compute_metrics` output).

### Reports

Every stage writes a report **by code** at the end of its run: tables, figures
and computed values from that run's saved outputs, no hand-written results.
Re-running a stage regenerates its report. `src/fdt/report.py` gives them one
format; each stage's `make_report.py` can also be run on its own to rebuild the
report from saved outputs without recomputing.

| Stage | Report (under the stage directory) | Written by |
|---|---|---|
| 01 | `Results_Stationarity/01_stationarity_checks_report.md` | last cell of `Stationarity_Checks.ipynb` → `make_report.py` |
| 02 | `output/GoF_{TASK}_..._Tau[N]_....md` per task; `output/comparison_summary_Tau_[N]_....md` | `GoF_LinHopf_analysis.ipynb` (via `GoF_batch_run_analysis.py`); `GoF_LinHopf_comparison.ipynb` |
| 03 | `output/03_gof_independent_lag_report.md` | `run_stage.sh` → `make_report.py` |
| 03a | `output/gof_tier1_neuro_....md` | `gof_tier1_neuro.py` |
| 04 | `output/Ceff1_TauN_subject/04_compute_metrics_report.md` | last cell of `04_compute_metrics.ipynb` → `make_report.py` |
| 05 | `output/Ceff1_TauN_subject_var/05_IV-FDT_metrics_report.md` | last cell of `05_IV-FDT_metrics.ipynb` → `make_report.py` (runs `rho_brk_stats.py`, `block_magnitude_sm.py`, `plot_fig2_order_parameter.py`) |
| 06 | `3_null_distribution/output/[null_N/]06_null_distribution_report.md`; per task `..._ratio_summary.txt` | `run_null_tau3.sh` → `3_null_distribution/make_report.py`; `compute_null_ratios_full.py` |
| 07 | `output/Ceff1_TauN_subject_var/07_J_flux_report.md` | last cells of `07_J_flux.ipynb` (saves `J_flux_results.npz`) → `make_report.py` |
| 07a | `output/Ceff1_TauN_subject_var/07a_J_flux_parcel_consistency_report.md` | last cell of the notebook → `make_report.py` |
| 08 | `output/Ceff1_TauN_subject/IVFDT_HCP_influence_susceptibility_report.md` | report cell of `08_influence_susceptibility.ipynb` |
| 09 | `output/Ceff1_TauN_subject_var/09_classification_report.md` | last cells of `09_classification.ipynb` (saves `classification_results.npz`) → `make_report.py` |
| 11 | `output/11_complementary_nonequilibrium_metrics_report.md` (collects each sub-study's `output/*_summary.md`) | `make_report.py`, after each sub-study's `compute_*.py` and `plot_*.py` |
| 12 | `output/12_tau_sensitivity_report.md` | `make_report.py`, after `analyse_tau_curve.py {TASK}` and `make_tau_figures.py` |

### Where output goes

Two different things, deliberately kept apart:

- **`FDT_Metrics_HCP/Subjects/`** — the shared intermediate. `04_compute_metrics`
  writes it; `05`, `07`, `09`, `06_null_distribution/` and
  `11_complementary_nonequilibrium_metrics/` read it. It is a genuine cross-stage
  dependency (11 files across 6 stages), so it stays central. ~1 GB, never in git.
- **`<stage>/output/`** — that stage's own figures and tables. Write-only: no code
  anywhere reads another stage's output. Each stage keeps its own, matching what
  `02`, `03`, `06`, `11`, `12` and `03a_gof_tier1_audit/` already did.

Inside a stage's `output/`, results are further keyed by fit
(`Ceff1_Tau2_subject_var/`), so changing `FIT_TAU` writes alongside the previous
lag's results rather than overwriting them.

Figures are not tracked in git except the ~20 that tracked markdown documents
embed. Everything else is regenerable and ignored.

## Configuration

Fixed configuration: DK62 parcellation (62 cortical parcels), 8 conditions `['REST1','EMOTION','GAMBLING','LANGUAGE','MOTOR','RELATIONAL','SOCIAL','WM']` with REST1 as the baseline.

> **Verify config against each notebook's own config cell.** The notebooks are hand-maintained (no generator scripts) and some have been migrated away from the values below; treat the notebook cell as authoritative.

- **Which fit is read.** `src/fdt/config.py` holds the single definition of every
  tag that selects a fitted-parameter file:

  | constant | default | env override | filename part |
  |---|---|---|---|
  | `FIT_TAU` | `3` | `FDT_FIT_TAU` | `Tau_[3]` |
  | `INDEP_TAU` | `1` (fixed) | `FDT_INDEP_TAU` | (not a filename tag — `03`'s held-out lag; fixed so lags stay comparable across fits) |
  | `FIT_NSTARTS` | `10` | `FDT_FIT_NSTARTS` | `nstarts_[10]` |
  | `FIT_LOSS` | `mse_norm` | `FDT_FIT_LOSS` | `loss_[mse_norm]` |
  | `FIT_TAG` | composed | — | `nstarts_[10]_loss_[mse_norm]` |

  The six stage notebooks, `03_gof_independent_lag/`, `03a_gof_tier1_audit/` and
  `setup_data_links.sh` all import these, so switching fit generation is one edit
  rather than nine. `PYTHONPATH=src python3 -m fdt.config` prints the current values.

- **What is shared vs. local.** `src/fdt/config.py` holds *only* values every stage
  must agree on (the tags above, `PROJECT_ROOT`, `DATA_ROOT`). Everything else —
  tasks, Ceff normalisation, frequency tag, stage parameters, input/output paths —
  lives in each notebook's own **Configuration** cell, which imports the shared
  values at its top and prints them. Why these few are shared: when they were
  copied per notebook, one stale copy silently broke `04_compute_metrics`
  (Sept 2026, stale `Tau_` tag), and on 2026-09-08 a stale fit-generation tag
  made the notebooks read files that were gone or wrong, with no error. Paths are
  anchored on `PROJECT_ROOT` because `Path('.')` resolves against the launch
  directory and silently writes a new tree in the wrong place.

- **Fitting lag.** `FIT_TAU` (currently `3`, i.e. 2.16 s at
  TR = 0.72 s) is the single definition of the `Tau_[N]` tag. The six stage
  notebooks, `03_gof_independent_lag/` and `setup_data_links.sh` all import it, so
  switching lag is one edit — or `export FDT_FIT_TAU=2` — followed by a re-run of
  `./setup_data_links.sh`. If no fit exists at that lag the script now refuses,
  naming the directory and glob, rather than silently leaving the old links in
  place. `12_tau_sensitivity/` deliberately does **not** follow it — τ=2 is the fixed
  reference its lag-selection criterion measures against. `06_null_distribution/`
  follows it in its four live `*_full` scripts; its REST1-only pilot scripts stay
  pinned to the 2026-07-29 pilot. Everything else, `02_gof_fixed_lag/` included,
  follows `FIT_TAU`.
- `04_compute_metrics`, `05_IV-FDT_metrics`, `09_classification`: check each notebook's `CEFF_NORMALIZATION` / frequency settings directly (the metrics on disk under `FDT_Metrics_HCP/Subjects/` are `Ceffnorm [1]`).
- YEO7 network assignment uses `dk62_labels_YEO7.csv` (passed as `csv_path=PROJECT_ROOT / 'dk62_labels_YEO7.csv'`), grouping parcels by the numeric `yeo7_network` code (see Notes). The previously-referenced `dk62_labels_YEO7_OK.csv` no longer exists in the tree.

## Finalising for the full run

Each notebook carries a small **smoke knob** for fast end-to-end checks, confined to fenced blocks:

```python
# >>> SMOKE KNOB — delete this block to finalize >>>
MAX_SUBJECTS = int(os.environ.get('FDT_MAX_SUBJECTS', '0')) or None
# <<< SMOKE KNOB <<<
```

- **Full run (all 968 subjects):** just run the notebooks normally — with `FDT_MAX_SUBJECTS` unset, `MAX_SUBJECTS` is `None`, a no-op, and all subjects are used; results go to the normal (non-`_smoke`) directories.
- **Smoke run:** `FDT_MAX_SUBJECTS=20 jupyter nbconvert --to notebook --execute <notebook>` truncates to 20 subjects and isolates outputs under a `_smoke_20/` subdir so it cannot overwrite full-run results.
- **To finalise:** delete the fenced `# >>> SMOKE KNOB … <<<` regions in each notebook. Because `MAX_SUBJECTS=None` is already a no-op, removal changes nothing about the full-run behaviour.

## Data availability

- **Time series and structural connectivity (inputs).** The DK62-parcellated HCP BOLD
  time series (968 subjects; REST1 and seven tasks) and the structural connectivity
  `SC_dk62HARDIFULL.mat` / `SC_dk62HARDI.npy` (variable `SC_dk62HARDI`) come from the
  Zenodo deposit accompanying Roffet, Deco, Delrieux & Patow, *Sci. Rep.* **15**, 41005
  (2025), doi:[10.1038/s41598-025-24702-4](https://doi.org/10.1038/s41598-025-24702-4);
  data DOI [10.5281/zenodo.14508469](https://doi.org/10.5281/zenodo.14508469).
  The SC is a group-average DBS80 matrix from multi-shell diffusion MRI of 32 HCP
  participants, of which the 62 cortical (DK62) regions are used. Use of the HCP-derived
  data remains subject to the HCP Data Use Terms.
- **Derived data (fits, metrics, figure source data)** are deposited on Zenodo
  (DOI: [10.5281/zenodo.24835553](https://doi.org/10.5281/zenodo.24835553)). Unpack them so that the fitted subject-level parameters
  land in `Hopf_params_subjects_dk62/` and the per-subject IV–FDT metrics in
  `FDT_Metrics_HCP/Subjects/`; with these, every stage from `01` onwards (and every figure)
  runs without refitting.
- **τ = 2 fits** (the reference lag used in `12_tau_sensitivity/`) are not deposited; regenerate
  them with the stage-00 fitting scripts at that lag, e.g.
  `python Ceff_fitting_subject_HCP_v6.py --tau 2` in
  `00_HCP_TS_and_Hopf_parameters/2_Ceff_fitting_Python_HCP_dk62/`.

`11_complementary_nonequilibrium_metrics/insideout_vs_analytical/` is the only unit after
stage 00 that reads the raw time series rather than fitted Hopf parameters or derived metrics.

## Setting up the data

The pipeline reaches the input data through symbolic links, rebuilt from a single
configured location `FDT_DATA_ROOT` (default `data/HCP_DK62/` inside this folder,
git-ignored). Place the downloaded files there following the subtree layout in
`src/fdt/config.py` (`SUBTREES`): raw time series in `0_HCP_TS_raw_dk62/`, and
`SC_dk62HARDIFULL.mat` / `SC_dk62HARDI.npy` next to the preprocessed series and frequencies in
`1_Freqs_Python_HCP_dk62/` (the frequency files are produced by
`00_HCP_TS_and_Hopf_parameters/1_Freqs_Python_HCP_dk62/`). Then:

```bash
export FDT_DATA_ROOT=/path/to/your/hcp_dk62      # optional; see fdt/config.py for the default
PYTHONPATH=src python3 -m fdt.config              # report what resolves
./setup_data_links.sh --check                    # dry run
./setup_data_links.sh                            # create/repair the links
```

`setup_data_links.sh` is idempotent and exits non-zero if anything is missing or
left dangling. `00_HCP_TS_and_Hopf_parameters/` is the boundary where the tree
reaches outside itself; every other stage links relatively into it, so relocating
the data (to a cluster, say) means changing one thing.

## License and citation

Code in this repository is released under the **MIT License** (see `../LICENSE`).

The data it operates on are **not** covered by that licence (see *Data
availability* above). This repository ships code, not data.

If you use this software, please cite both the software and the paper — see
`../CITATION.cff`, which most reference managers and GitHub read directly.

## Files

| Path | Role |
|---|---|
| `04_compute_metrics/`, `05_IV-FDT_metrics/`, `07_J_flux/`, `08_influence_susceptibility/`, `09_classification/` | the five curated main-text/SM stages — each holds its notebook and that notebook's README |
| `07a_J_flux_parcel_consistency/` | one-off QC audit of `07_J_flux`'s directional claim; slow, not a narrative step |
| `01_stationarity_checks/`, `02_gof_fixed_lag/`, `03_gof_independent_lag/`, `06_null_distribution/`, `11_complementary_nonequilibrium_metrics/`, `12_tau_sensitivity/` | validation/robustness arms |
| `00_HCP_TS_and_Hopf_parameters/` | preprocessing and Ceff fitting — the single boundary to the external HCP data |
| `03a_gof_tier1_audit/` | cross-checks `02`'s and `03`'s **saved** reports against an independent recompute from the raw `.mat` — a staleness detector for those artifacts. Exercised by `pytest`, so it must run after them (was `GoF_test/`, renamed 2026-09-10) |
| `src/fdt/` | the shared library. **Not installed**: every notebook and script puts this project's own `src/` on `sys.path` in its first lines (walking up to the folder that holds `src/fdt`), so this project and `../neuro_WakeSleep/` (and `../figures/Figure_2/HCP_WakeSleep_Comparison/`), which ship different `fdt` packages, never shadow each other. Do not `pip install -e .` both into one Python — IV–FDT metrics, YEO7 networks, perturbability, GoF/statistics helpers, plotting, and `config.py` (`DATA_ROOT`, `PROJECT_ROOT`). See `src/fdt/__init__.py` for the old `functions_*.py` → module mapping. |
| `dk62_labels_YEO7.csv` | DK62 → YEO7 network mapping (corrected; see Notes) |
| `tests/` | unit tests |
| `tools/` | maintenance scripts (`check_stage_paths.py` — the stage-path gate) |
| `setup_data_links.sh` | rebuilds the symlinks into the external HCP data |
| `requirements.txt`, `pyproject.toml` | dependencies and packaging |

Every stage is a directory: the notebook, its README and any stage-local
scripts live together, and a stage can be handed to someone as a unit. Stage
paths are anchored on `PROJECT_ROOT` (`src/fdt/config.py`), not on the working
directory, so a notebook resolves the same data whether it is launched from its
own directory, from the repo root or by `nbconvert`. `tools/check_stage_paths.py`
enforces that: `--audit` rejects cwd-relative paths, `--check` verifies that a
move did not repoint anything.

`10` is absent by design — `09_influence_susceptibility`/`10_classification`
were renumbered to `08`/`09` on 2026-09-08 (see Notes); the gap is a leftover of
that renumbering, not a missing stage.

## Notes and scope

- **YEO7 mapping was corrected.** An earlier version of `dk62_labels_YEO7.csv` had 6 parcels whose numeric `yeo7_network` code disagreed with the (correct) `yeo7_network_name`, verified against the authoritative `dbs80_labels_YEO7.csv` (dk62 is its cortical subset). The correction now lives directly in `dk62_labels_YEO7.csv` — the intermediate `_OK`/`_x` split used during that fix no longer exists in this tree. Grouping keys by the numeric code and asserts the 7 networks partition all 62 parcels exactly once.
- **`IVFDT_HCP_5_noneq_flux.ipynb` archived 2026-09-03** (not included in this repository). It was rewritten once already (2026-07-31) to only recompute `05_IV-FDT_metrics`'s then-current Panel B method (per-subject median + sign-flip permutation) as chord diagrams (surface-map/trajectory content dropped 2026-07-31). It is now fully superseded: both it and Panel B plotted the non-coordinate-covariant $\mathbf{I}_\infty^{\mathrm{skew}}$ statistic, replaced by `07_J_flux.ipynb`'s $\tilde{\mathbf{J}}_{ss}$.
- **`05_order_parameter.ipynb` renamed/restructured → `05_IV-FDT_metrics.ipynb` (2026-09-05)**, old notebook retired (not included). Content reordered into three sections matching the manuscript's "Node-wise, block-wise and global IV–FDT metrics" subsection: node metrics (new), global metrics (was "Order-parameter raincloud"), block parameters (was "YEO7 between-network magnitude (SM)"). $I_{A,B}^{\mathrm{skew}}$ (block-level, comma notation) is reinstated in the block section — the manuscript now defines it explicitly as a non-flux quantity, distinct from `07_J_flux.ipynb`'s $\tilde J_{A\to B}$, so the 2026-09-03 directional-reading concern that led to its removal no longer applies. See [`README_05_IV-FDT_metrics.md`](05_IV-FDT_metrics/README_05_IV-FDT_metrics.md).
- **Notebooks are hand-maintained.** The `.ipynb` files are edited directly and are the sole source of truth for the computation; only the reports are generated (see Reports). (Earlier "deterministic transform" build scripts were retired and removed once the notebooks were hand-migrated to plain `dk62_labels_YEO7.csv`, `FREQS_TAG='subject'` and dynamic `Ceffnorm`.)
- **`07_J_flux.ipynb` replaces $\mathbf{I}_\infty^{\mathrm{skew}}$ with $\tilde{\mathbf{J}}_{ss}$ for directional flux (2026-09-02/03).** $\mathbf{I}_\infty^{\mathrm{skew}}$ is not a coordinate-covariant flux (it inherits a $\boldsymbol{\Gamma}^{-1}$ pre-multiplication from $\mathbf{I}_\infty$); the two observables disagree in sign on roughly half of YEO7 network-pair edges.md`](07_J_flux/README_07_J_flux.md). Deliberately self-contained — unlike the archived `noneq_flux` notebook, it does not attempt to stay numerically pinned to another notebook's output. The same fix was applied to `08_influence_susceptibility`'s `phi` (2026-09-03, numbered `09` at the time): originally $\mathbf{I}^{\mathrm{anti}}$-based, now $\tilde{\mathbf{J}}_{ss}$-based, mean parcel-level sign-flip fraction 0.47 between the two bases.
- **`08_perturbability.ipynb` reviewed and cut down to Part 1 only, moved 2026-09-08.** Full-notebook review found Part 2 (YEO7 network profile, global perturbability-scalar raincloud, correlation with $\rho_{\mathrm{brk}}$) not presentation-ready (plotting and reproducibility problems, no significance testing, and an unresolved disagreement with the task ordering published by Deco et al. 2023; details in the archived notebook and git history). Part 1 (the $D^{(\mathrm{gen})}$/$P^{(\mathrm{gen})}$ vs. Deco/$\beta$ formula-equivalence validation) survived and was converted to a script pair, moved to `11_complementary_nonequilibrium_metrics/perturbability_vs_deco/` (Tier 7 row above) since that is where every other literature-comparison in this project now lives. The old notebook is retired (not included). At
the time, `09_influence_susceptibility.ipynb` kept its own number — no
renumbering cascade, per this project's established practice of leaving
numbering gaps rather than risking the kind of off-by-one bugs documented
elsewhere in this repo's manuscript history. **Later the same day**, per
explicit user request, the gap was closed after all: `09_influence_susceptibility.ipynb` → `08_influence_susceptibility.ipynb`,
`10_classification.ipynb` → `09_classification.ipynb` (both files + their
READMEs renamed; every cross-reference across this file, both notebooks'
own internal prose, and every other README swept and fixed — including 4
stale internal self-references inside `08_influence_susceptibility.ipynb`
that had pointed at `08_perturbability` even before this rename, an
artifact of the earlier move above that had been missed at the time).
Neither notebook's own computation logic changed — this was a pure
rename/cross-reference sweep, not a recompute.
- **Directory-tier renumbering (2026-09-03).** The seven notebooks were previously numbered `IVFDT_HCP_1`–`7` in a curated-only sequence that did not include Tier 0/3/7's validation and complementary-metrics work (`Stationarity_Tests/`, the two `GoF_HCP_LinHopf_*` dirs, `Null_distribution_test/`, `HCP_Complementary_nonequilibrium_metrics/`, all pre-existing but outside the numbered story). All units were renamed/renumbered into one 8-tier narrative (table above); see the design doc linked at the top of this file for the full rationale and rename table.
- **Scope.** These notebooks cover only the curated core analyses. The full classification grid, feature-importance neuroscience, and individual fingerprinting belong to a deeper follow-up (climate/markets universality panels are handled elsewhere).
- **READMEs describe method and code only.** Results are never written into them; they are in each stage's generated report (see Reports), which is rewritten on every run.
