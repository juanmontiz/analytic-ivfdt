# WakeSleep Effective Connectivity Fitting (Hopf Model) - DK62

## Overview

This Python package implements **group-level and subject-level fitting of effective connectivity (Ceff)** for wake/sleep fMRI data using a **Stuart-Landau (Hopf) model** with the **DK62 parcellation** (the 62 cortical Desikan–Killiany regions of the DBS80 atlas). The methodology estimates directed coupling strengths between brain regions that best reproduce empirical functional connectivity and temporal dynamics.

## Author

**Juan Manuel Monti**  
Date: 2026

---

## Table of Contents

1. [Theoretical Background](#theoretical-background)
2. [Package Structure](#package-structure)
3. [Module Documentation](#module-documentation)
    - [hopf_int.py](#hopf_intpy)
    - [hopf_linfit_Ceff_sigma_v5.py](#hopf_linfit_ceff_sigma_v5py)
    - [Ceff_fitting_group_WakeSleep_dk62_v6.py](#ceff_fitting_group_wakesleep_dk62_v6py)
    - [Ceff_fitting_subject_WakeSleep_dk62_v6.py](#ceff_fitting_subject_wakesleep_dk62_v6py)
4. [Usage](#usage)
5. [Input/Output Files](#inputoutput-files)
6. [Dependencies](#dependencies)

---

## Theoretical Background

### The Hopf Model

The Stuart-Landau (Hopf) oscillator is a canonical model for systems near a supercritical Hopf bifurcation. In neuroscience, it has been used to model the dynamics of brain regions, capturing the transition between stable fixed points and oscillatory activity.

For each brain region $i$, the dynamics in polar coordinates are:

$$\frac{dz_i}{dt} = (a_i + i\omega_i - |z_i|^2)z_i + \sum_{j} C_{ij}(z_j - z_i) + \sigma_i \eta_i(t)$$

Where:
- $z_i = x_i + iy_i$ is the complex state variable
- $a_i$ is the bifurcation parameter (negative = stable fixed point, positive = oscillatory)
- $\omega_i = 2\pi f_i$ is the angular frequency
- $C_{ij}$ is the effective connectivity from region $j$ to region $i$
- $\sigma_i$ is the noise amplitude
- $\eta_i(t)$ is Gaussian white noise

### Linearized Dynamics and Covariance

In the linearized regime near the fixed point, the system can be written as:

$$\frac{d\mathbf{X}}{dt} = \mathbf{A}\mathbf{X} + \mathbf{\eta}(t)$$

where $\mathbf{X} = [x_1, ..., x_N, y_1, ..., y_N]^T$ and $\mathbf{A}$ is the drift matrix constructed from the model parameters.

The stationary covariance matrix $\mathbf{\Sigma}$ satisfies the **continuous Lyapunov equation**:

$$\mathbf{A}\mathbf{\Sigma} + \mathbf{\Sigma}\mathbf{A}^T = -\mathbf{Q}$$

where $\mathbf{Q}$ is the noise covariance matrix.

### Fitting Procedure

The algorithm iteratively adjusts $C_{eff}$ values to minimize:

$$\text{Error} = \text{MSE}(FC_{emp}, FC_{sim}) + \text{MSE}(COV\tau_{emp}, COV\tau_{sim})$$

Using a gradient-descent-like update rule:

$$C_{ij}^{new} = C_{ij}^{old} + \varepsilon_{FC}(FC_{emp}^{ij} - FC_{sim}^{ij}) + \varepsilon_{COV\tau}(COV\tau_{emp}^{ij} - COV\tau_{sim}^{ij})$$

Loss function options (via `LOSS_TYPE`):
- `"mse"`: plain MSE (original behavior)
- `"mse_norm"`: MSE normalized by mean(empirical²) — dimensionless
- `"pearson"`: 1 - Pearson r of upper-triangle elements

---

## Package Structure

```
2_Ceff_fitting_Python_WakeSleep_dk62/
├── README.md                                    # This documentation file
├── requirements.txt                             # Python dependencies
├── hopf_int.py                                  # Hopf model integration core
├── hopf_linfit_Ceff_sigma_v5.py                 # Fitting algorithm implementation
├── Ceff_fitting_group_WakeSleep_dk62_v6.py      # Group-level fitting script
├── Ceff_fitting_subject_WakeSleep_dk62_v6.py    # Subject-level fitting script
└── merge_subjects_nstarts.py                    # Utility: merge multi-start results
```

---

## Module Documentation

### `hopf_int.py`

Core module for computing theoretical functional connectivity and covariance from the Hopf model parameters.

#### Functions

##### `hopf_int(gC, f_diff, sigma, a_vec)`

Computes the theoretical functional connectivity (FC) and covariance (CV) matrices from the Hopf model.

**Parameters:**
- `gC` (np.ndarray): Effective connectivity matrix [N × N]
- `f_diff` (np.ndarray): Frequency differences for each region [N]
- `sigma` (np.ndarray): Noise amplitude for each region [N] or scalar
- `a_vec` (np.ndarray): Bifurcation parameters for each region [N]

**Returns:**
- `FC` (np.ndarray): Functional connectivity matrix [N × N]
- `CV` (np.ndarray): Covariance matrix (real components) [N × N]
- `Cvth` (np.ndarray): Full theoretical covariance matrix [2N × 2N]
- `A` (np.ndarray): Drift matrix of the linearized system [2N × 2N]

**Algorithm:**
1. Constructs the drift matrix **A** from the connectivity and frequency parameters
2. Solves the Lyapunov equation for the stationary covariance
3. Converts covariance to correlation (FC)

---

##### `corrcoef_from_cov(C)`

Converts a covariance matrix to a correlation matrix.

**Parameters:**
- `C` (np.ndarray): Covariance matrix [N × N]

**Returns:**
- `R` (np.ndarray): Correlation matrix [N × N]

**Formula:**
$$R_{ij} = \frac{C_{ij}}{\sqrt{C_{ii} C_{jj}}}$$

---

##### `lyapunov_symmetric(A, Q)`

Solves the continuous Lyapunov equation for symmetric matrices.

**Parameters:**
- `A` (np.ndarray): System matrix [N × N]
- `Q` (np.ndarray): Noise covariance matrix [N × N]

**Returns:**
- `X` (np.ndarray): Solution matrix satisfying $AX + XA^T = -Q$

**Implementation:** Uses `scipy.linalg.solve_continuous_lyapunov`

---

### `hopf_linfit_Ceff_sigma_v5.py`

Implements the iterative fitting algorithm for estimating effective connectivity and noise parameters. Supports **variable-length time series** across subjects via MATLAB cell array format.

#### Functions

##### `hopf_linfit_Ceff_sigma(...)`

Main fitting function that estimates Ceff (and optionally sigma) by minimizing the difference between empirical and simulated FC and time-lagged covariance.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tsdata` | **list\|np.ndarray** | — | Time series data. **Accepted formats:**<br>• `list` of 2D arrays `[(N, T₁), (N, T₂), ...]` — **cell array format (variable length)**<br>• `np.ndarray` shape `(n_subjects, N, T)` — 3D array (equal length)<br>• `np.ndarray` shape `(N, T)` — single subject 2D array |
| `C` | np.ndarray | — | Initial connectivity matrix (structural or group Ceff) |
| `NPARCELS` | int | — | Number of brain parcels/regions (62 for DK62) |
| `TR` | float | — | Repetition time in seconds (2.08) |
| `f_diff` | np.ndarray | — | Frequency differences [N] |
| `sigma` | float/np.ndarray | — | Noise amplitude (scalar or per-region) |
| `a_bifurc` | float/np.ndarray | — | Bifurcation parameter (scalar or per-region) |
| `Tau` | int | 1 | Time lag for covariance (in TR units) |
| `fit_Ceff` | bool | True | Whether to fit effective connectivity |
| `competitive_coupling` | bool | False | Allow negative Ceff values |
| `fit_sigma` | bool | False | Whether to fit noise parameters |
| `sigma_reset` | bool | False | Reset sigma to initial if negative |
| `epsFC_Ceff` | float | 8e-5 | Learning rate for FC gradient (Ceff) |
| `epsCOVtau_Ceff` | float | 3e-5 | Learning rate for COVτ gradient (Ceff) |
| `epsFC_sigma` | float | 8e-5 | Learning rate for FC gradient (sigma) |
| `epsCOVtau_sigma` | float | 3e-5 | Learning rate for COVτ gradient (sigma) |
| `MAXiter` | int | 10000 | Maximum iterations |
| `error_tol` | float | 5e-4 | Convergence tolerance |
| `Ceff_norm` | bool | True | Normalize Ceff to maxC |
| `maxC` | float | 0.2 | Maximum Ceff value after normalization |
| `iter_check` | int | 100 | Check convergence every N iterations |
| `loss_type` | str | "mse" | Loss function: `"mse"`, `"mse_norm"`, `"pearson"` |

**Returns:**
- `Ceff_new` (np.ndarray): Fitted effective connectivity matrix [N × N]
- `sigma_new` (np.ndarray): Fitted noise parameters [N]
- `FCemp` (np.ndarray): Empirical functional connectivity [N × N]
- `FCsim` (np.ndarray): Simulated functional connectivity at convergence [N × N]
- `COVtauemp` (np.ndarray): Empirical time-lagged covariance [N × N]
- `COVtausim` (np.ndarray): Simulated time-lagged covariance [N × N]
- `error_iter` (list): Total error history per check iteration
- `error_iter_FC` (list): FC error component history
- `error_iter_COVtau` (list): COVτ error component history

**Algorithm Steps:**
1. **Preprocessing:** Remove first/last 10 timepoints per subject, compute empirical FC and COVτ
2. **Group averaging:** Average FC and COVτ across subjects
3. **Iterative fitting:**
   - Simulate FC and COVτ using current Ceff (via `hopf_int`)
   - Compute time-lagged covariance using matrix exponential
   - Calculate error metrics (selected loss type)
   - Update Ceff using gradient descent
   - Check convergence criteria
4. **Termination:** Return when converged or max iterations reached

**Note on variable-length data:** When `tsdata` is a list of 2D arrays, each subject's time series is processed independently (covariance computed per subject), then averaged. This preserves the MATLAB cell array semantics where subjects can have different numbers of timepoints.

---

##### `hopf_linfit_multistart(...)`

Multi-start wrapper that runs `hopf_linfit_Ceff_sigma` from multiple initializations and returns the best result.

**Additional Parameters:**
- `n_starts`: Number of random initializations (first is unperturbed SC)
- `perturb_scale`: Perturbation magnitude (percentage for multiplicative)
- `perturbation`: `"additive"` or `"multiplicative"`
- `rng_seed`: Random seed for reproducibility

---

##### `cov_matrix(X)`

Computes the sample covariance matrix from time series data.

**Parameters:**
- `X` (np.ndarray): Time series [T × N]

**Returns:**
- `C` (np.ndarray): Covariance matrix [N × N]

---

### `Ceff_fitting_group_WakeSleep_dk62_v6.py`

**Purpose:** Fits group-level effective connectivity by averaging across all subjects.

**Workflow:**
1. Loads structural connectivity matrix and normalizes it
2. For each wake/sleep task (default W, N3; N1, N2 can also be passed):
    - Loads preprocessed time series and frequency parameters
    - For each normalization setting (True/False):
      - Calls `hopf_linfit_multistart` with all subjects' data (list format)
      - Saves fitted Ceff and diagnostics to MAT file

**Configuration (top of script; defaults, each overridable on the command line):**
```python
HCP_TASKS = ['W', 'N3']        # positional:  python script.py W N3
CNORM_SET = [True, False]      # --ceffnorm   0 | 1 | both
Tau = 1                        # --tau        lag in TRs
N_STARTS = 10                  # --nstarts
LOSS_TYPE = "mse_norm"         # --loss
parcellation = "dk62"
SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"
TR = 2.08
a_fixed = -0.02
sigma_fixed = 0.05
maxC = 0.2
```

> **Note on `HCP_TASKS`.** The variable keeps the name it has in the HCP version of these
> scripts, from which they were adapted. Here it holds the Wake/Sleep conditions: `W`
> (wakefulness) and `N3` (deep NREM sleep); `N1` and `N2` can also be passed. The name is
> historical only; it has nothing to do with HCP data.


**Output Variables (MAT file):**
- `Ceff_group`: Fitted effective connectivity [N × N]
- `FCemp_group`: Empirical functional connectivity [N × N]
- `FCsim_group`: Simulated functional connectivity [N × N]
- `COVtauemp_group`: Empirical time-lagged covariance [N × N]
- `COVtausim_group`: Simulated time-lagged covariance [N × N]
- `error_iter_group`: Convergence history (total error)
- `error_iter_FC_group`: FC error component history
- `error_iter_COVtau_group`: COVτ error component history
- `f_diff_group`: Frequency parameters used
- `a_group`: Bifurcation parameters [N]
- `sigma_group`: Noise parameters [N]
- `n_starts`: Number of multi-start runs
- `loss_type`: Loss function used

---

### `Ceff_fitting_subject_WakeSleep_dk62_v6.py`

**Purpose:** Fits subject-specific effective connectivity, initialized from group-level Ceff. Uses `ProcessPoolExecutor` for parallelization.

**Workflow:**
1. Loads structural connectivity matrix
2. For each wake/sleep task:
    - Loads group-level Ceff as seed (must run group fitting first)
    - For each normalization setting and frequency source (group/subject):
      - Dispatches subject fitting jobs to worker pool
      - Each worker calls `hopf_linfit_multistart` with individual subject's TS (2D array)
      - Saves fitted parameters to individual MAT file

**Configuration (top of script):**
```python
HCP_TASKS = ['W', 'N3']        # positional:  python script.py W N3
CNORM_SET = [True, False]      # --ceffnorm   0 | 1 | both   (--ceffnorm-both = both)
PARAMETERS_SET = ["subject"]   # --parameters group | subject | both
Tau = 1                        # --tau        lag in TRs
N_STARTS_GROUP = 10            # --nstarts-group
N_STARTS_SUB = 10              # --nstarts-sub
N_WORKERS = 15                 # --workers
parcellation = "dk62"
SC_file_name = "SC_dk62HARDIFULL.mat"
SC_var_name = "SC_dk62HARDI"
TR = 2.08
a_fixed = -0.02
sigma_fixed = 0.05
maxC = 0.2
LOSS_TYPE_GROUP = "mse_norm"
```
`HCP_TASKS`: see the note under the group script above.

The fits used downstream (`Hopf_params_subjects_WakeSleep/`) are the ones selected by
`src/fdt/config.py` (`FIT_TAU`, `FIT_NSTARTS`, `FIT_LOSS`), run with the matching
command-line flags.

**Command-line arguments:**
```bash
python Ceff_fitting_subject_WakeSleep_dk62_v6.py --help
# Options: --task, --tau, --nstarts-sub, --nstarts-group, --workers, --subjects, --ceffnorm-both, --parameters
```

**Output Variables (MAT file):**
- `Ceff_sub`: Subject-specific effective connectivity [N × N]
- `FCemp_sub`: Subject's empirical functional connectivity [N × N]
- `FCsim_sub`: Simulated functional connectivity [N × N]
- `COVtauemp_sub`: Empirical time-lagged covariance [N × N]
- `COVtausim_sub`: Simulated time-lagged covariance [N × N]
- `error_iter_sub`: Convergence history (padded to 300 with NaN)
- `error_iter_FC_sub`: FC error component history
- `error_iter_COVtau_sub`: COVτ error component history
- `f_diff_sub`: Frequency parameters used (group or subject-specific)
- `a_sub`: Bifurcation parameters [N]
- `sigma_sub`: Noise parameters [N]
- `subject_id`: Subject identifier
- `n_starts`: Number of multi-start runs
- `loss_type`: Loss function used

---

## Usage

### Prerequisites

1. Ensure all required input files are present (see below)
2. Install dependencies from `requirements.txt`

```bash
pip install -r requirements.txt
```

### Step 1: Group-Level Fitting

Run the group-level fitting first to obtain seed Ceff matrices:

```bash
OPENBLAS_NUM_THREADS=1 python Ceff_fitting_group_WakeSleep_dk62_v6.py
```

This will generate files like:
- `Hopf_Params_Group_W_Ceffnorm_[1]_Tau_[1]_nstarts_[10]_loss_[mse_norm]_dk62.mat`
- `Hopf_Params_Group_N3_Ceffnorm_[0]_Tau_[1]_nstarts_[10]_loss_[mse_norm]_dk62.mat`

### Step 2: Subject-Level Fitting

After group-level fitting completes, run subject-level fitting:

```bash
# Default: W and N3, 15 workers, subject-specific frequencies, Ceff_norm both
python Ceff_fitting_subject_WakeSleep_dk62_v6.py

# Custom options:
python Ceff_fitting_subject_WakeSleep_dk62_v6.py W N3 --workers 20 --ceffnorm-both --parameters both
```

This will generate individual MAT files for each subject, task, and parameter combination.

---

## Input/Output Files

### Required Input Files

| File Pattern | Description |
|--------------|-------------|
| `SC_dk62HARDIFULL.mat` | Structural connectivity, group-average DBS80 matrix (Roffet et al. 2025) restricted to the 62 cortical regions (variable used: `SC_dk62HARDI`, 62 × 62) |
| `TS_prepro_{TASK}_dk62.mat` | Preprocessed time series — **MATLAB cell array** (variable: `ts_task_prepro`, shape `(1, nsub)`, each element `(62, T_sub)`) |
| `Freqs_{TASK}_TS_prepro_dk62.mat` | Frequency parameters (variables: `f_diff_group` [62], `f_diff_sub` [nsub, 62]) |

Where `{TASK}` ∈ {`W`, `N1`, `N2`, `N3`} (Wake, NREM1, NREM2, NREM3)

**Note on TS format:** The time series are stored as MATLAB cell arrays because not all subjects have the same number of timepoints. The `load_task_data()` function converts these to a Python list of 2D arrays for processing.

### Generated Output Files

**Group-level:**
```
Hopf_Params_Group_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_nstarts_[{N_STARTS}]_loss_[{LOSS_TYPE}]_dk62.mat
```

**Subject-level:**
```
Hopf_Params_Sub_{NNN}_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_Freqs_[{group|subject}]_nstarts_[{N_STARTS_SUB}]_loss_[{LOSS_TYPE}]_dk62.mat
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.20 | Numerical computations |
| scipy | ≥1.7 | Lyapunov solver, matrix exponential, I/O |

See `requirements.txt` for exact version requirements.

---

## References

1. **Deco, G., et al.** (2017). "The dynamic brain: From spiking neurons to neural masses and cortical fields." *PLoS Computational Biology*.
2. **Stuart-Landau model** for oscillatory systems near Hopf bifurcation.
3. The fitting pipeline is adapted from the HCP version of this project (`../../../neuro_HCP/00_HCP_TS_and_Hopf_parameters/`).
4. **Desikan, R. S., et al.** (2006). "An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest." *NeuroImage* (Desikan–Killiany atlas; DK62 = its 62 cortical regions as used in DBS80).