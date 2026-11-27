"""Unit tests of the data-layer guards and helpers (no data needed)."""

import pandas as pd  # timestamps
import pytest  # test framework

from src.checks import to_month_start  # date alignment used by every loader
from src.data import load_steel  # steel loader and its sheet allow-list


def test_steel_loader_refuses_sheets_outside_the_allow_list():
    # Only the allow-listed sheets may ever be read.
    for sheet_name in ["Sheet1", "Hidden sheet", "Any other sheet"]:
        with pytest.raises(PermissionError):
            load_steel.read_allowed_sheet(sheet_name)


def test_to_month_start_aligns_any_day_of_the_month():
    for value in ["2026-05-05", "2026-05-15", "2026-05-31"]:
        assert to_month_start(value) == pd.Timestamp("2026-05-01")


def test_rows_priced_on_the_same_series_are_added_up():
    # rows priced on the same series share one price key; one cost column per key would keep only the last
    from src.data.load_bom import merge_same_key
    rows = [  # invented rows of a 500 kg product
        {"label": "PE", "key": "Commodity plastic", "level_series": "PLASTIC_COMMODITY", "share": 0.004, "mass_kg": 2.0, "kind": "priced"},
        {"label": "Copper", "key": "Copper", "level_series": "D01", "share": 0.1, "mass_kg": 50.0, "kind": "priced"},
        {"label": "PVC", "key": "Commodity plastic", "level_series": "PLASTIC_COMMODITY", "share": 0.002, "mass_kg": 1.0, "kind": "priced"},
        {"label": "PP", "key": "Commodity plastic", "level_series": "PLASTIC_COMMODITY", "share": 0.002, "mass_kg": 1.0, "kind": "priced"},
    ]
    merged = merge_same_key(rows)
    assert [c["key"] for c in merged] == ["Commodity plastic", "Copper"]
    assert abs(merged[0]["mass_kg"] - 4.0) < 1e-12
    assert abs(merged[0]["share"] - 0.008) < 1e-12
    assert abs(sum(c["mass_kg"] for c in merged) - sum(c["mass_kg"] for c in rows)) < 1e-12  # no mass lost
