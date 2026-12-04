"""
Settings that must be identical across all pipeline stages (WakeSleep, AAL90).

Only values that several stages have to agree on live here: which fit is read
(FIT_TAU, FIT_NSTARTS, FIT_LOSS -> FIT_TAG), the held-out lag (INDEP_TAU), and
where things are (PROJECT_ROOT, DATA_ROOT). Everything stage-specific is set in
each notebook's or script's own configuration cell.

Every value can be overridden without editing this file:
    export FDT_FIT_TAU=3  FDT_FIT_NSTARTS=10  FDT_FIT_LOSS=mse_norm
    export FDT_DATA_ROOT=...  FDT_PROJECT_ROOT=...

`PYTHONPATH=src python3 -m fdt.config` (from the project root) prints what resolves.
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ["DATA_ROOT", "PROJECT_ROOT", "FIT_TAU", "INDEP_TAU", "FIT_NSTARTS",
           "FIT_LOSS", "FIT_TAG", "SUBTREES", "data_path", "describe",
           "require_file"]

# Repository root. Anchor stage paths on this, never on Path('.') -- a
# cwd-relative path silently writes to the wrong tree. Derived from this file's
# location (src/ is put on sys.path by each notebook/script; no install).
PROJECT_ROOT: Path = Path(
    os.environ.get("FDT_PROJECT_ROOT", Path(__file__).resolve().parents[2])
).expanduser()

# Time series, frequencies and fits. Unlike HCP, they live inside the project.
DATA_ROOT: Path = Path(os.environ.get(
    "FDT_DATA_ROOT", PROJECT_ROOT / "00_TS_and_Hopf_parameters_WakeSleep_AAL90"
)).expanduser()

# Lag (in TRs, TR = 2 s) the Ceff fit targets: the `Tau_[N]` filename tag.
FIT_TAU: int = int(os.environ.get("FDT_FIT_TAU", 1))

# Out-of-sample lag for `03_gof_independent_lag/`: must differ from FIT_TAU.
# 2 TR (4 s) is a lag no WakeSleep fit targets (fits exist at tau = 1 and 3).
INDEP_TAU: int = int(os.environ.get("FDT_INDEP_TAU", 2))

if INDEP_TAU == FIT_TAU:
    raise ValueError(
        f"INDEP_TAU ({INDEP_TAU}) equals FIT_TAU ({FIT_TAU}): the independent-lag "
        "check would be in-sample. Set FDT_INDEP_TAU to a different lag."
    )
if INDEP_TAU < 1:
    raise ValueError(f"INDEP_TAU must be >= 1, got {INDEP_TAU}")

# Fit generation. Filenames look like
#   Hopf_Params_Subjects_{W|N3}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_AAL90.mat
FIT_NSTARTS: int = int(os.environ.get("FDT_FIT_NSTARTS", 20))
FIT_LOSS: str = os.environ.get("FDT_FIT_LOSS", "mse_norm")
FIT_TAG: str = f"nstarts_[{FIT_NSTARTS}]_loss_[{FIT_LOSS}]"

# Logical name -> path relative to DATA_ROOT. tau = 1 fits sit at the top of
# the Ceff folder; other lags in tau_{N}_{N*TR}s/ (e.g. tau_3_6s).
_CEFF = "2_Ceff_fitting_Python_WakeSleep_AAL90"
SUBTREES: dict[str, str] = {
    "raw_ts": "0_TS_raw_WakeSleep_AAL90",        # raw parcellated BOLD, SC
    "freqs":  "1_Freqs_Python_WakeSleep_AAL90",  # preprocessed BOLD, freqs, SC
    "ceff":   _CEFF if FIT_TAU == 1 else f"{_CEFF}/tau_{FIT_TAU}_{2 * FIT_TAU}s",
}


def require_file(path, produced_by: str):
    """Return `path`, or raise naming the stage that produces it and the tags in force."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found in {path.parent}.\n"
            f"Run {produced_by} first (current tags: Tau_[{FIT_TAU}], {FIT_TAG})."
        )
    return path


def data_path(subtree: str, *parts: str) -> Path:
    """Absolute path inside a known data subtree (KeyError on a typo)."""
    if subtree not in SUBTREES:
        raise KeyError(f"Unknown data subtree {subtree!r}. Known: {sorted(SUBTREES)}")
    return DATA_ROOT / SUBTREES[subtree] / Path(*parts)


def describe() -> str:
    """Human-readable report of the configured values and what resolves."""
    src = "FDT_DATA_ROOT" if "FDT_DATA_ROOT" in os.environ else "default"
    tau_src = "FDT_FIT_TAU" if "FDT_FIT_TAU" in os.environ else "default"
    lines = [f"PROJECT_ROOT = {PROJECT_ROOT}",
             f"FIT_TAU = {FIT_TAU}   (from {tau_src})",
             f"FIT_TAG = {FIT_TAG}",
             f"INDEP_TAU = {INDEP_TAU}   (fit lag {FIT_TAU}, must differ)",
             f"DATA_ROOT = {DATA_ROOT}   (from {src})",
             f"  exists: {DATA_ROOT.is_dir()}"]
    for name, rel in SUBTREES.items():
        p = DATA_ROOT / rel
        n = len(list(p.glob("*.mat"))) if p.is_dir() else 0
        lines.append(f"  {name:<12} {'ok ' if p.is_dir() else 'MISSING'} "
                     f"{rel}  ({n} .mat)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
