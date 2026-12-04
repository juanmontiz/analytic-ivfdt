# HCP Effective Connectivity Fitting (Hopf Model)

## Overview

This Python package implements **group-level and subject-level fitting of effective connectivity (Ceff)** for Human Connectome Project (HCP) fMRI data using a **Stuart-Landau (Hopf) model** with the **DK62 atlas** (Desikan-Killiany 62-region parcellation). The methodology estimates directed coupling strengths between brain regions that best reproduce empirical functional connectivity and temporal dynamics.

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
    - [Ceff_fitting_group_HCP_v6.py](#ceff_fitting_group_hcp_v6py)
    - [Ceff_fitting_subject_HCP_v6.py](#ceff_fitting_subject_hcp_v6py)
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

---

## Package Structure

```
2_Ceff_fitting_Python_HCP_dk62/
├── README.md                                   # This documentation file
├── requirements.txt                            # Python dependencies
├── hopf_int.py                                 # Hopf model integration core
├── hopf_linfit_Ceff_sigma_v5.py                # Fitting algorithm implementation
├── Ceff_fitting_group_HCP_v6.py                # Group-level fitting script
├── Ceff_fitting_subject_HCP_v6.py              # Subject-level fitting script
├── z_Compare_Ceff_Matlab_vs_Python/
│   └── z_compare_ceff.ipynb                    # Jupyter notebook for comparison
└── z_Compare_Versions/
    └── compare_versions.ipynb                  # Jupyter notebook for version comparison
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

Implements the iterative fitting algorithm for estimating effective connectivity and noise parameters.

#### Functions

##### `hopf_linfit_Ceff_sigma(...)`

Main fitting function that estimates Ceff (and optionally sigma) by minimizing the difference between empirical and simulated FC and time-lagged covariance.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tsdata` | np.ndarray | — | Time series data [n_subjects × n_parcels × n_timepoints] |
| `C` | np.ndarray | — | Initial connectivity matrix (structural or group Ceff) |
| `NPARCELS` | int | — | Number of brain parcels/regions |
| `TR` | float | — | Repetition time in seconds |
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

**Returns:**
- `Ceff_new` (np.ndarray): Fitted effective connectivity matrix [N × N]
- `sigma_new` (np.ndarray): Fitted noise parameters [N]
- `FCemp` (np.ndarray): Empirical functional connectivity [N × N]
- `FCsim` (np.ndarray): Simulated functional connectivity at convergence [N × N]
- `error_iter` (list): Total error history per check iteration
- `error_iter_FC` (list): FC error component history
- `error_iter_COVtau` (list): COVτ error component history

**Algorithm Steps:**
1. **Preprocessing:** Remove first/last 10 timepoints, compute empirical FC and COVτ
2. **Iterative fitting:**
   - Simulate FC and COVτ using current Ceff (via `hopf_int`)
   - Compute time-lagged covariance using matrix exponential
   - Calculate error metrics
   - Update Ceff using gradient descent
   - Check convergence criteria
3. **Termination:** Return when converged or max iterations reached

---

##### `cov_matrix(X)`

Computes the sample covariance matrix from time series data.

**Parameters:**
- `X` (np.ndarray): Time series [T × N]

**Returns:**
- `C` (np.ndarray): Covariance matrix [N × N]

---

##### `cross_cov_at_lag(x, y, lag)`

Computes cross-covariance between two signals at a specified lag.

**Parameters:**
- `x` (np.ndarray): First signal [T]
- `y` (np.ndarray): Second signal [T]
- `lag` (int): Time lag (positive = y leads x)

**Returns:**
- `cov` (float): Cross-covariance value

**Formula:**
$$\text{cov}(x, y, \tau) = \frac{1}{T}\sum_{t=1}^{T-\tau}(x_t - \mu_x)(y_{t+\tau} - \mu_y)$$

---

### `Ceff_fitting_group_HCP_v6.py`

**Purpose:** Fits group-level effective connectivity by averaging across all subjects.

**Workflow:**
1. Loads structural connectivity matrix and normalizes it
2. For each HCP task:
   - Loads preprocessed time series and frequency parameters
   - For each normalization setting (True/False):
     - Calls `hopf_linfit_Ceff_sigma` with all subjects' data
     - Saves fitted Ceff and diagnostics to MAT file

**Output Variables (MAT file):**
- `Ceff_group`: Fitted effective connectivity [N × N]
- `FCemp_group`: Empirical functional connectivity [N × N]
- `FCsim_group`: Simulated functional connectivity [N × N]
- `error_iter_group`: Convergence history (total error)
- `error_iter_FC_group`: FC error component history
- `error_iter_COVtau_group`: COVτ error component history
- `f_diff_group`: Frequency parameters used
- `a_group`: Bifurcation parameters [N]
- `sigma_group`: Noise parameters [N]

---

### `Ceff_fitting_subject_HCP_v6.py`

**Purpose:** Fits subject-specific effective connectivity, initialized from group-level Ceff.

**Workflow:**
1. Loads structural connectivity matrix
2. For each HCP task:
   - Loads group-level Ceff as seed
   - For each normalization setting and frequency source (group/subject):
     - For each subject:
       - Extracts individual time series
       - Calls `hopf_linfit_Ceff_sigma` with subject data
       - Saves fitted parameters to individual MAT file

**Output Variables (MAT file):**
- `Ceff_sub`: Subject-specific effective connectivity [N × N]
- `FCemp_sub`: Subject's empirical functional connectivity [N × N]
- `FCsim_sub`: Simulated functional connectivity [N × N]
- `error_iter_sub`: Convergence history (padded to 300 with NaN)
- `error_iter_FC_sub`: FC error component history
- `error_iter_COVtau_sub`: COVτ error component history
- `f_diff_sub`: Frequency parameters used
- `a_sub`: Bifurcation parameters [N]
- `sigma_sub`: Noise parameters [N]
- `subject_id`: Subject identifier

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
OPENBLAS_NUM_THREADS=1 python Ceff_fitting_group_HCP_v6.py
```

This will generate files like:
- `Hopf_Params_Group_EMOTION_Ceffnorm_[1]_Tau_[2]_DK62.mat`
- `Hopf_Params_Group_EMOTION_Ceffnorm_[0]_Tau_[2]_DK62.mat`

### Step 2: Subject-Level Fitting

After group-level fitting completes, run subject-level fitting:

```bash
python Ceff_fitting_subject_HCP_v6.py
```

This will generate individual MAT files for each subject, task, and parameter combination.

---

## Input/Output Files

### Required Input Files

| File Pattern | Description |
|--------------|-------------|
| `_SC_DK62_nosubcort.mat` | Structural connectivity matrix (variable: `SC`) |
| `TS_prepro_{TASK}_DK62.mat` | Preprocessed time series (variable: `ts_task_prepro`, optional: `subject_ids`) |
| `Freqs_{TASK}_TS_prepro_DK62.mat` | Frequency parameters (variables: `f_diff_group`, optional: `f_diff_sub`) |

Where `{TASK}` ∈ {EMOTION, GAMBLING, LANGUAGE, MOTOR, RELATIONAL, REST1, SOCIAL, WM}

### Generated Output Files

**Group-level:**
```
Hopf_Params_Group_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_DK62.mat
```

**Subject-level:**
```
Hopf_Params_Sub_{NNN}_{TASK}_Ceffnorm_[{0|1}]_Tau_[{Tau}]_Freqs_[{group|subject}]_DK62.mat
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
3. **Human Connectome Project** (HCP) data and preprocessing pipelines.
4. **Desikan, R.S., et al.** (2006). "An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest." *NeuroImage*.
