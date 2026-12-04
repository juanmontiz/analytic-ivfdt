"""Tier-1 GoF checks.

These assert *relationships*, not absolute numbers, so they survive a refit.

The values pinned here previously came from the MATLAB-era fits and went stale
when the pipeline moved to the Python multistart fits on 2026-09-08
(`r_FC_legacy` 0.8715063794378115 -> 0.8697548435467655), leaving the suite red.
Re-pinning to the current numbers would only move the problem: the tau=3 refit
changes them again, in three restart variants (nstarts = 1, 10, 20) whose
numbers all differ. A test rewritten every time the fits are regenerated tests
nothing.

The old test was stale in a second, quieter way. It asserted that `r_COVtau` and
`r_COVtau_legacy` must DIFFER, that difference being "the actual harmonization
finding". That stopped being true on 2026-09-03, when the full-off-diagonal
convention was promoted into the primary pipeline: `gof_tier1_neuro`'s role
changed from "shows the corrected number differs from the legacy one" to
"confirms the primary pipeline's saved output matches an independent from-raw
recompute" (see that module's own docstring). Agreement is now the success
condition, so this file asserts agreement.
"""
import importlib.util
from pathlib import Path

import numpy as np

from fdt.config import FIT_TAU, INDEP_TAU

MODULE_PATH = Path(__file__).parents[1] / "03a_gof_tier1_audit" / "gof_tier1_neuro.py"
SPEC = importlib.util.spec_from_file_location("gof_tier1_neuro", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gof_tier1_neuro = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gof_tier1_neuro)


def test_saved_pipeline_output_matches_an_independent_recompute():
    """The check this module exists to perform, post-2026-09-03.

    `*_legacy` is read from the primary pipeline's saved artifact;
    the unsuffixed value is recomputed from the raw .mat with the shared
    `fdt.gof_metrics` full-off-diagonal mask. They must agree -- a disagreement
    means the saved artifact and the live code have drifted apart.
    """
    result = gof_tier1_neuro.compute_tier1_neuro("REST1")

    assert np.isclose(result["r_FC"], result["r_FC_legacy"], rtol=1e-9)
    assert np.isclose(result["r_COVtau"], result["r_COVtau_legacy"], rtol=1e-9)


def test_rest1_values_are_in_range_and_correctly_configured():
    result = gof_tier1_neuro.compute_tier1_neuro("REST1")

    # In-sample: both targets were optimised by the fit, so both should be high.
    for key in ("r_FC", "r_COVtau", "r_FC_legacy", "r_COVtau_legacy"):
        assert 0.5 < result[key] < 1.0, f"{key} = {result[key]}"

    # The independent lag is genuinely out-of-sample: a real correlation.
    # It is NOT required to stay below r_COVtau: lag 1 sits between the two
    # fitted anchors (FC at lag 0 and COVtau at FIT_TAU), closer to FC, so at
    # FIT_TAU=3 it can score higher than the harder, more decorrelated fitted
    # lag (REST1: 0.819 vs 0.808). That is expected, not a fit failure.
    assert 0.0 < result["r_COVtau_indep"] < 1.0

    assert result["n_subjects"] == 968
    assert result["task"] == "REST1"
    # Follows the single definition in fdt.config, so moving the pipeline to
    # tau=3 does not require editing this test.
    assert result["tau"] == FIT_TAU
    # The held-out lag is fixed at 1 (fdt.config.INDEP_TAU) rather than tracking
    # FIT_TAU, so tau=2 and tau=3 fits are scored on the same lag and stay
    # comparable. Asserted against the constant, not a literal, and paired with
    # the != check: a held-out lag equal to the fitted one would be in-sample
    # while still reporting a number.
    assert result["tau_indep"] == INDEP_TAU
    assert result["tau_indep"] != result["tau"]


def test_all_eight_tasks_load_without_error():
    for task in gof_tier1_neuro.TASKS:
        result = gof_tier1_neuro.compute_tier1_neuro(task)
        assert result["n_subjects"] > 0
        assert np.isfinite(result["r_FC"])
        assert np.isfinite(result["r_COVtau"])
