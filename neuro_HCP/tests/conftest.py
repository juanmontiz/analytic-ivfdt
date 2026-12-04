"""Skip, rather than fail, the tests that need saved pipeline outputs.

Some tests compare against fitted parameters or stage outputs that are not part of the
repository (they are produced by running the pipeline, or obtained from the Zenodo
derived-data deposit; see the top-level README). On a fresh clone those tests raise
FileNotFoundError; this hook reports them as skipped, with the missing path as reason.
"""
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(FileNotFoundError):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"data not available: {call.excinfo.value}")
