import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "7_results_writer.py"
SPEC = importlib.util.spec_from_file_location("results_writer", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
results_writer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(results_writer)


def test_causal_train_fitted_preprocessing_is_available(tmp_path):
    results_writer.write_window_validation_summary(
        {
            "window-1": {
                "status": "ok",
                "preprocessing_status": "causal_train_fitted_v1",
            }
        },
        ["node"],
        ["window-1"],
        tmp_path,
    )

    summary = (tmp_path / "heldout_validation_summary.md").read_text()

    assert "- Preprocessing unavailable: 0/1" in summary
