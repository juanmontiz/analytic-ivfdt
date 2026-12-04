"""
Verify that the stage notebooks resolve the same absolute data paths after they
are moved into per-stage directories.

Why this exists
---------------
Reorganising the tree cannot change a computed number -- it can only change
*which file gets read and which gets written*. That is the whole risk surface of
the move, and it is a silent one: the notebooks anchored their paths on
`Path('.')`, which never raises when it is wrong. Launched from a stage
subdirectory it quietly builds a fresh output tree one level down, leaves the
real outputs stale, and every cell still runs green.

So the move is gated on paths, not on results: dump each notebook's anchor
paths, resolved as Jupyter would resolve them (cwd = the notebook's own
directory), and require the set to be unchanged.

Usage
-----
    python tools/check_stage_paths.py --dump  > before.json   # pre-move
    python tools/check_stage_paths.py --check before.json     # post-move

Author: Juan Manuel Monti
Date: 2026
"""
from __future__ import annotations

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break


import argparse
import ast
import json
import re
import sys
from pathlib import Path

from fdt.config import PROJECT_ROOT, FIT_TAU, FIT_TAG, INDEP_TAU

#: Assignment targets that anchor a notebook's paths. Everything else in the
#: notebooks derives from these, so they are the only lines the move touches.
ANCHORS = {"BASE_DIR", "PARAM_DIR", "RESULTS_DIR", "PLOTS_DIR", "HOPF_DIR",
           "METRICS_DIR", "OUT_DIR"}

#: Tag variables the notebooks interpolate into their output paths. Collected
#: alongside the anchors so an f-string destination such as
#: `OUT_DIR = PROJECT_ROOT / '07a_.../output' / f'Ceff{CEFF_NORM_TAG}_Tau{TAU_TAG}...'`
#: resolves instead of being silently skipped -- 07a's only output path was an
#: f-string, so it was invisible to this check until 2026-09-10.
TAGS = {"CEFF_NORM_TAG", "CEFF_NORMALIZATION", "TAU_TAG", "TAU_LABEL",
        "FREQS_TAG", "FIT_TAG", "PARCELLATION", "GCONST"}

NOTEBOOKS = [
    "04_compute_metrics",
    "05_IV-FDT_metrics",
    "07_J_flux",
    "07a_J_flux_parcel_consistency_check",
    "08_influence_susceptibility",
    "09_classification",
]


def find_notebook(stem: str) -> Path:
    """Locate a stage notebook whether it sits at the root or in its own dir."""
    flat = PROJECT_ROOT / f"{stem}.ipynb"
    if flat.exists():
        return flat
    hits = sorted(PROJECT_ROOT.glob(f"*/{stem}.ipynb"))
    if not hits:
        raise SystemExit(f"notebook not found: {stem}.ipynb")
    if len(hits) > 1:
        raise SystemExit(f"{stem}.ipynb found in several places: {hits}")
    return hits[0]


def anchor_paths(nb_path: Path) -> dict[str, str]:
    """Resolve each anchor assignment, with cwd = the notebook's directory.

    The right-hand sides are evaluated rather than pattern-matched so that a
    rewrite which *looks* different but resolves identically still passes.
    """
    nb = json.loads(nb_path.read_text())
    cwd = nb_path.parent
    env = {"Path": Path, "PROJECT_ROOT": PROJECT_ROOT,
           "FIT_TAU": FIT_TAU, "FIT_TAG": FIT_TAG, "INDEP_TAU": INDEP_TAU}
    out: dict[str, str] = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).split("\n"):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            try:
                node = ast.parse(stripped).body[0]
            except SyntaxError:
                continue
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if target.id in TAGS:                 # collected, not reported
                try:
                    env[target.id] = eval(
                        compile(ast.Expression(node.value), "<tag>", "eval"), dict(env))
                except Exception:
                    pass
                continue
            if target.id not in ANCHORS:
                continue
            # Only the first (anchoring) assignment counts; later ones are the
            # smoke-test re-bindings, which are relative to the anchor already.
            if target.id in out:
                continue
            try:
                value = eval(compile(ast.Expression(node.value), "<anchor>", "eval"), env)  # noqa: S307
            except Exception:
                continue
            p = Path(value)
            resolved = p if p.is_absolute() else (cwd / p).resolve()
            out[target.id] = str(resolved)
            # Feed it back so paths derived from it (HOPF_DIR = BASE_DIR / ...)
            # also evaluate, widening what the gate covers.
            env[target.id] = resolved
    return out


# --------------------------------------------------------------------------- #
# cwd-relative audit
# --------------------------------------------------------------------------- #
#: Patterns that resolve against the *current working directory*. Harmless while
#: a notebook sits at the repo root, wrong the moment it does not. The anchor
#: check above only sees assignments, so a bare relative path handed straight to
#: a loader (`load_yeo7_mapping(csv_path='dk62_labels_YEO7.csv')`) slips past it
#: -- that one really did survive the move and raised FileNotFoundError.
CWD_RELATIVE = [
    (re.compile(r"Path\(\s*['\"]\.['\"]\s*\)"), "Path('.') -- resolves against the cwd"),
    (re.compile(r"csv_path\s*=\s*f?['\"](?!/)"), "cwd-relative csv_path= argument"),
    (re.compile(r"=\s*f?['\"]\./"), "assignment to a './' literal"),
]


def audit_relative() -> int:
    """Flag cwd-relative path usage in the stage notebooks. Returns a count."""
    found = 0
    for stem in NOTEBOOKS:
        nb_path = find_notebook(stem)
        nb = json.loads(nb_path.read_text())
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            for line in "".join(cell["source"]).split("\n"):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                for pattern, why in CWD_RELATIVE:
                    if pattern.search(stripped):
                        print(f"  CWD-RELATIVE {stem}: {why}\n          {stripped[:96]}")
                        found += 1
    return found


def audit_syntax() -> int:
    """Compile every code cell. Returns a count of cells that do not parse.

    This exists because it was missed once. Rewriting a notebook's imports
    inserted `from fdt.config import ...` *inside* an open `from fdt.yeo7 import (`
    block in two notebooks, and every other check still passed: the JSON was
    valid, nbformat validated it, the path anchors resolved, and the
    import-precedes-use check was satisfied -- because none of them ever handed
    the cell source to the parser. The break only surfaced on execution.
    """
    found = 0
    for stem in NOTEBOOKS:
        nb_path = find_notebook(stem)
        nb = json.loads(nb_path.read_text())
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if src.lstrip().startswith(("%", "!")):   # IPython magics, not Python
                continue
            try:
                compile(src, f"<{stem} cell {i}>", "exec")
            except SyntaxError as exc:
                print(f"  SYNTAX  {stem} cell {i}: line {exc.lineno}: {exc.msg}")
                found += 1
    return found


def collect() -> dict[str, dict[str, str]]:
    return {stem: anchor_paths(find_notebook(stem)) for stem in NOTEBOOKS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dump", action="store_true", help="print resolved anchors as JSON")
    g.add_argument("--check", metavar="BASELINE.json", help="compare against a dump")
    g.add_argument("--audit", action="store_true",
                   help="flag cwd-relative paths, and cells that do not parse")
    args = ap.parse_args()

    if args.audit:
        n_rel = audit_relative()
        n_syn = audit_syntax()
        print(f"\n{'FAIL' if (n_rel or n_syn) else 'PASS'} -- "
              f"{n_rel} cwd-relative path(s), {n_syn} cell(s) that do not parse")
        return 1 if (n_rel or n_syn) else 0

    current = collect()
    if args.dump:
        print(json.dumps(current, indent=2, sort_keys=True))
        return 0

    baseline = json.loads(Path(args.check).read_text())
    bad = 0
    for stem in NOTEBOOKS:
        was, now = baseline.get(stem, {}), current.get(stem, {})
        for key in sorted(set(was) | set(now)):
            a, b = was.get(key), now.get(key)
            if a == b:
                print(f"  ok    {stem:<38} {key:<12} {b}")
            else:
                print(f"  DIFF  {stem:<38} {key:<12}\n          was: {a}\n          now: {b}")
                bad += 1
    print(f"\n{'FAIL' if bad else 'PASS'} -- {bad} anchor(s) changed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
