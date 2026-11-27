"""Shared fixtures. Data tests rebuild the panel in memory from data/raw.

The raw data is confidential and never in git. On a machine without it, the
data tests are skipped with an explicit message; run `pytest --require-data`
to turn that skip into a failure (e.g. before submitting).
"""

import pytest  # test framework

import config  # raw file paths


def pytest_addoption(parser):
    """Add the --require-data command-line flag."""
    parser.addoption("--require-data", action="store_true", default=False,
                     help="fail instead of skipping when the raw data is missing from data/raw")


def missing_raw_files():
    """Names of the files in config.RAW_FILES that are not on disk."""
    missing = []
    for name in config.RAW_FILES:
        if not config.RAW_FILES[name].exists():
            missing.append(name)
    return missing


@pytest.fixture(scope="session")
def built(request):
    """Panel, BOM indices, BOM costs and units built from data/raw with the current code (once per run)."""
    missing = missing_raw_files()
    if len(missing) > 0:
        message = f"raw data missing in data/raw ({', '.join(missing)}): see README, section Data"
        if request.config.getoption("--require-data"):
            pytest.fail(message)
        pytest.skip(message)
    from src.data import build_panel  # imported here so the unit tests never need the data
    log = []
    panel = build_panel.build_panel(log)
    indices, costs = build_panel.build_bom_indices(panel, log)
    units = build_panel.units_table(panel)
    return {"panel": panel, "bom_index": indices, "bom_costs": costs, "units": units}
