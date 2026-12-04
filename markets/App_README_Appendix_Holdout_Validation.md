# Held-Out Validation (Secondary GoF)

This document describes the methodology implemented in
`4e_window_validation.py` and reported by
`IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Holdout_Validation.ipynb`
(figures via `app_plot_holdout_validation_evolution.py`, summary stats
and markdown report via `app_holdout_validation_appendix.py`). The
notebook is standalone: it does not rerun the OU fit, it only reads the
`validation_*` arrays already saved into the sliding-window `.npz` by
`IVFDT_Markets_Standard_OU_windows_overlapping.ipynb`.

**This is secondary GoF evidence.** The primary, scored evidence used in the
manuscript is the in-sample Tier-1 FC/COVτ pattern-and-amplitude match
(`4a_gof_primary_tier1.py`; see `4_README_Goodness_of_Fit.md` Section 13),
which asks whether the fitted $(\Gamma, Q, V_\infty)$ reproduce the *same*
data's covariance structure. This appendix instead asks whether the fit
generalizes to data it never saw — a complementary question, kept separate
so the two forms of evidence are never conflated into one score.

---

## Methodology

For each sliding window, `window_validation.validate_ou_window()`:

1. Splits the window's rows chronologically 80/20 (`train_fraction=0.8`,
   no shuffling).
2. If a `preprocess_callback` is supplied, refits causal preprocessing
   (de-mean, detrend, band-pass) on the train split only, and applies it to
   both splits — no leakage from test into train.
3. Refits the OU/GD model itself via `fit_callback` on the train split only,
   returning $(\Phi, \Gamma, Q, V_\infty)$.
4. Scores the untouched test split five ways:

### One-step forecast accuracy
Predict each test row from the previous (train-mean-centered) state via
$\Phi$; report global $R^2$, RMSE, MAE.

### Skill vs. baselines
$$
\text{skill} = 1 - \frac{\mathrm{mse}_{\mathrm{OU}}}{\mathrm{mse}_{\mathrm{baseline}}}
$$
against persistence ("next = previous") and train-mean ("next = long-run
mean"); positive means the OU fit beats the naive baseline out-of-sample.

### Probabilistic fit
Gaussian NLL of the one-step residuals using the train-only model-implied
innovation covariance $\Sigma_\varepsilon = V_\infty - \Phi V_\infty \Phi^\top$
(checked positive-definite via Cholesky first; non-PD windows are marked
unavailable, not silently skipped).

### Multi-horizon forecasts ($h=1,3,6,12$)
Forecast via $\Phi^h$, RMSE and skill vs. horizon-matched persistence —
checks the fit still predicts well several steps ahead, not just one. This
is the cleanest generalization signal in this appendix: skill grows with
horizon when the fit captures genuine mean-reversion rather than noise.

### Cross-node lagged covariance (lags 3, 6, 12)
Compares empirical off-diagonal lagged cross-covariance in held-out test
data,
$$
\hat{C}_k^{\text{emp,test}} = \frac{1}{T_{\text{test}}-k}\sum_{t=k}^{T_{\text{test}}-1}
\mathbf{x}_t\,\mathbf{x}_{t-k}^\top,
$$
against the model-implied one, $\Phi^k V_\infty$ — Pearson $r$ and relative
Frobenius error over off-diagonal entries. The only check here that tests
the fitted *cross-node coupling* structure, not just each node's own
marginal dynamics.

### Stability
Eigenvalues of the train-only $\Gamma$; flags windows with a non-mean-reverting
fit (real part $\leq 0$) as `unstable`.

A window's full chain (split → preprocess refit → OU/GD refit → covariance
check) must all succeed for it to count as `ok` (`validation_status`); every
statistic in the appendix report is averaged over `ok` windows only.

---

## Report structure

`holdout_validation_appendix.compute_summary_stats()` aggregates, over `ok`
windows: mean/median one-step $R^2$, mean skill vs. each baseline and the
fraction of windows with positive skill, per-horizon mean/median skill and
fraction positive, per-lag mean/median covariance correlation, and the
fraction of stable fits. `write_markdown_report()` writes these alongside
the three companion figures into
`<run OUT_DIR>/Appendix_Holdout_Validation/heldout_validation_appendix_report.md`:

1. **One-step skill vs. time** (`holdout_validation_skill_evolution.png`) —
   held-out $R^2$ and skill vs. persistence/train-mean, per window.
2. **Multi-horizon skill vs. time** (`holdout_validation_horizon_evolution.png`)
   — skill vs. horizon-matched persistence, $h=1,3,6,12$.
3. **Cross-node lagged-covariance correlation vs. time**
   (`holdout_validation_covariance_lag_evolution.png`) — empirical vs.
   model-implied lagged covariance, lags 3, 6, 12.

**How to read it:** skill vs. persistence at $h=1$ is expected to be weak or
negative for near-random-walk-like monthly return series — persistence is a
hard baseline at 1-step granularity. The informative result is skill vs.
persistence at $h\geq3$ turning consistently positive, which is the direct
answer to "how do you know the fit isn't overfit?" The lagged-covariance
check is the noisiest of the three and should be reported as such rather
than as a strong positive result.

The full per-window numeric table (all `validation_*` fields, one row per
window) is written separately by `results_writer.write_window_validation_summary()`
to `<run OUT_DIR>/heldout_validation_summary.md` — this appendix's report is
a plotted/aggregated companion to that table, not a replacement for it.
