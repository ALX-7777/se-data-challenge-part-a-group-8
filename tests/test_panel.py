"""Checks on the panel and BOM indices built from data/raw (skipped only when the data is absent)."""

import pandas as pd  # timestamps

import config  # targets and base year
from src import forecast_table  # official forecast table
from src.backtest import harness  # backtest code (targets, BOM recomputation)
from src.data import build_long_panel  # long-history panel
from src.checks import months_between, to_month_start  # month arithmetic
from src.models.registry import MODELS  # models in the table


def test_index_is_unique_month_start(built):
    panel = built["panel"]
    assert panel.index.is_unique
    for month in panel.index:
        assert month.day == 1


def test_every_column_has_a_unit(built):
    units = built["units"]
    undocumented = units[units["unit"] == "?"]
    assert len(undocumented) == 0, list(undocumented["series_id"])


def test_all_targets_present_and_positive(built):
    panel = built["panel"]
    for series_id in config.MATERIAL_TARGETS:
        series = panel[series_id].dropna()
        assert len(series) > 100, series_id
        assert (series > 0).all(), series_id


def test_epoxy_typo_removed(built):
    panel = built["panel"]
    may = pd.Timestamp("2026-05-01")
    assert pd.isna(panel.loc[may, "EPOXY_ECH"])
    assert pd.isna(panel.loc[may, "EPOXY"])


def test_bom_index_base_year_is_100(built):
    indices = built["bom_index"]
    for column in indices.columns:
        base = indices[column][indices.index.year == config.INDEX_BASE_YEAR].mean()
        assert abs(base - 100.0) < 1e-6, column


def test_long_panel_keeps_every_challenge_value(built):
    # older months are only added in front; from 2016-11 the values are the challenge's (build_long_panel checks it too)
    long_panel = build_long_panel.build_long_panel(built["panel"], [])
    recent = long_panel.loc[long_panel.index >= build_long_panel.PANEL_START, list(built["panel"].columns)]
    pd.testing.assert_frame_equal(recent, built["panel"], check_freq=False)
    assert long_panel.index.max() <= to_month_start(config.ORIGIN)


def test_bom_costs_add_up_to_the_index(built):
    for product_id in built["bom_costs"]:
        costs = built["bom_costs"][product_id]
        total = costs.sum(axis=1)
        index = total / total[total.index.year == config.INDEX_BASE_YEAR].mean() * 100.0
        column = f"{product_id}|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}"
        assert (index - built["bom_index"][column].loc[index.index]).abs().max() < 1e-9, product_id


def test_backtest_recomputes_the_same_bom_index(built):
    # The backtest rebuilds the BOM index from the prices known at each origin: same formula as build_panel.
    components = harness.load_bom_components()
    histories = harness.target_histories(built["panel"], to_month_start(config.ORIGIN), components, series_ids=[])
    for product_id in components:
        column = built["bom_index"][f"{product_id}|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}"].dropna()
        assert (histories[product_id] - column).abs().max() < 1e-9, product_id


LIGHT_MODELS = ["random_walk", "drift", "mean_change", "momentum", "pass_through", "random_walk_long", "lme_forward"]


def test_forecast_table_covers_every_target_and_horizon(built):
    # light models only: Chronos and LightGBM are slow and tested in tests/test_models.py
    models = {}
    for name in LIGHT_MODELS:
        models[name] = MODELS[name]
    table = forecast_table.build_forecast_table(built["panel"], harness.load_bom_components(), models=models)
    origin = to_month_start(config.ORIGIN)
    for series_id in harness.material_ids() + list(config.PRODUCT_IDS.values()):
        expected = {"random_walk", "drift", "mean_change", "momentum"}  # apply to every series
        if series_id in config.PASS_THROUGH_DRIVERS:
            expected.add("pass_through")
        if series_id in config.LME_FORWARD:
            expected.add("lme_forward")
        for h in config.HORIZONS:
            rows = table[(table["series"] == series_id) & (table["horizon"] == h)]
            assert expected <= set(rows["model"]), (series_id, h)
            assert rows["model"].is_unique, (series_id, h)
    assert (table["p10"] <= table["p50"]).all() and (table["p50"] <= table["p90"]).all()
    assert table["actual"].isna().all()
    for _, row in table.iterrows():
        assert row["target_month"] == origin + pd.DateOffset(months=row["horizon"])
        assert row["steps"] == row["horizon"] + months_between(row["last_known"], origin)
