"""Leakage tests: nothing dated after the origin may reach a model."""

import numpy as np  # synthetic data
import pandas as pd  # time series
import pytest  # test framework

import config  # origin and paths
from src.backtest import vintage  # what was known at each origin
from src import bom  # cost index
from src.backtest.harness import backtest_series, bom_actuals_as_at, run_backtest  # rolling-origin loops
from src.checks import assert_no_future  # guards under test


def monthly_series(n_months, start="2016-11-01"):
    """Synthetic positive monthly series for tests that do not need real data."""
    index = pd.date_range(start, periods=n_months, freq="MS")
    values = 100 * np.exp(np.cumsum(np.full(n_months, 0.01)))
    return pd.Series(values, index=index)


def synthetic_panel():
    """Two series up to the official origin; B is published one month late (like CRU stainless)."""
    series = monthly_series(119)  # 2016-11 -> 2026-09
    panel = pd.DataFrame({"A": series, "B": series * 2})
    panel.loc[panel.index[-1], "B"] = np.nan
    return panel


def flat_model(context):
    """Forecast = last value, no band."""
    last = float(context.history.iloc[-1])
    return {0.1: last, 0.5: last, 0.9: last}


HEAVY_MODELS = ["chronos_bolt", "lightgbm", "lightgbm_macro", "lightgbm_month_end"]  # slow: own leakage tests in test_models.py (not lightgbm_macro)


def synthetic_long_panel(panel):
    """The synthetic panel with older months in front (2010 onwards), like the long panel."""
    index = pd.date_range("2010-01-01", panel.index.max(), freq="MS")
    older = pd.Series(80 * np.exp(np.cumsum(np.full(len(index), 0.004))), index=index)
    long_panel = panel.reindex(index)
    early = long_panel.index < panel.index.min()
    for column in ["A", "B"]:
        scale = float(panel[column].iloc[0] / older[panel.index.min()])
        long_panel.loc[early, column] = older[early] * scale
    return long_panel


SYNTHETIC_BOM = {"BOM_B": [
    {"label": "B", "key": "B", "level_series": "B", "share": 0.8, "mass_kg": 8.0, "kind": "priced"},
    {"label": "Other", "key": "FLAT", "level_series": None, "share": 0.2, "mass_kg": 2.0, "kind": "flat"},
]}


# 1. The guards themselves --------------------------------------------------------
def test_assert_no_future_raises_on_later_rows():
    series = monthly_series(130)  # runs past 2026-09
    with pytest.raises(ValueError):
        assert_no_future(series, "2026-09")


def test_assert_no_future_ignores_empty_future_rows():
    series = monthly_series(130)
    series[series.index > pd.Timestamp("2026-09-01")] = np.nan
    assert_no_future(series, "2026-09")


# 2. The backtest never shows the future to a model -------------------------------
def test_known_panel_hides_unpublished_months():
    panel = synthetic_panel()
    lags = vintage.publication_lags(panel, "2026-09")
    assert lags == {"A": 0, "B": 1}
    known = vintage.as_known_at(panel, "2022-05", lags)
    assert known.index.max() == pd.Timestamp("2022-05-01")
    assert known["A"].last_valid_index() == pd.Timestamp("2022-05-01")
    assert known["B"].last_valid_index() == pd.Timestamp("2022-04-01")


def test_backtest_models_only_see_what_was_known():
    seen = []

    def spy_model(context):
        """Record what the model received and return a flat forecast."""
        seen.append(context)
        return flat_model(context)

    run_backtest(synthetic_panel(), models={"spy": spy_model}, horizons=[3, 6, 9], min_train=36, series_ids=["A", "B"])
    assert len(seen) > 0
    for context in seen:
        lag = 1 if context.series_id == "B" else 0
        last_published = context.origin - pd.DateOffset(months=lag)
        assert context.history.index.max() == last_published
        assert context.known.index.max() <= context.origin
        assert context.known["B"].last_valid_index() <= context.origin - pd.DateOffset(months=1)
        assert context.steps == context.horizon + lag  # B is forecast one more month ahead


def test_backtest_training_window_ends_at_origin():
    # backtest_series (used by src/forecast.py): training and context end at the origin
    seen = []

    def spy_model(train_log, h, origin, context=None):
        """Record the last training / context dates and return a flat forecast."""
        seen.append((train_log.index.max(), origin))
        if context is not None:
            seen.append((context.dropna(how="all").index.max(), origin))
        last = float(train_log.iloc[-1])
        return {0.1: last, 0.5: last, 0.9: last}

    context_panel = pd.DataFrame({"energy": monthly_series(80)})  # runs past the series on purpose
    backtest_series(monthly_series(60), "synthetic", {"spy": spy_model}, [3, 6, 9], 36, context_panel)
    assert len(seen) > 0
    for last_train_date, origin in seen:
        assert last_train_date <= origin


# 3. The real panel respects the origin cut (built from data/raw) ------------------
def test_panel_has_no_row_after_origin(built):
    if not config.ALLOW_POST_ORIGIN_DATA:
        assert_no_future(built["panel"], config.ORIGIN, "panel")
        assert_no_future(built["bom_index"], config.ORIGIN, "BOM indices")


def test_bom_backtest_starts_after_the_base_year():
    # BOM indices start at the end of the base year: the display base (base-year average = 100) needs the whole year.
    origins = []

    def spy_model(context):
        if context.series_id == "BOM_B":
            origins.append(context.origin)
        return flat_model(context)

    run_backtest(synthetic_panel(), bom_components=SYNTHETIC_BOM, models={"spy": spy_model}, horizons=[3], min_train=36, series_ids=["A"])
    assert min(origins) == pd.Timestamp(f"{config.INDEX_BASE_YEAR}-12-01")


def test_bom_history_uses_only_published_prices():
    # At each origin, B (one month late) is carried forward: the BOM value at the origin uses B one month earlier.
    last_values = {}

    def spy_model(context):
        if context.series_id == "BOM_B":
            last_values[context.origin] = float(np.exp(context.history.iloc[-1]))
        return flat_model(context)

    panel = synthetic_panel()
    forecasts = run_backtest(panel, bom_components=SYNTHETIC_BOM, models={"spy": spy_model}, horizons=[3], min_train=36, series_ids=["A"])
    origin = pd.Timestamp("2023-06-01")
    known = vintage.as_known_at(panel, origin, vintage.publication_lags(panel))
    # real values on the same basis as the history at this origin (flat mass valued at the origin's prices)
    same_basis = bom_actuals_as_at(panel, known, SYNTHETIC_BOM["BOM_B"])
    assert last_values[origin] < same_basis.loc[origin]  # B grows: the value known at the origin (B carried forward) is lower
    history, _ = bom.bom_index(known, SYNTHETIC_BOM["BOM_B"])
    published = origin - pd.DateOffset(months=1)  # every price of this month was out at the origin
    assert np.isclose(history.loc[published], same_basis.loc[published])  # history and outcomes share one basis
    assert forecasts[forecasts["series"] == "BOM_B"]["target_month"].max() <= pd.Timestamp("2026-08-01")  # 2026-09 not fully priced


def test_changing_the_future_never_changes_past_forecasts(monkeypatch):
    # End-to-end check for every model, including the regressions: rewrite all data after a cut-off
    # date; forecasts made at origins up to that date must not move.
    from src.models import regimes
    from src.models.registry import MODELS
    monkeypatch.setattr(regimes, "MARKET_PRICES", ["A", "B"])  # the market-price models run on the synthetic series too
    models = {}
    for name in MODELS:
        if name not in HEAVY_MODELS:  # slow: test_models.py tests chronos_bolt, lightgbm and lightgbm_month_end
            models[name] = MODELS[name]
    panel = synthetic_panel()
    long_panel = synthetic_long_panel(panel)
    cut_off = pd.Timestamp("2023-12-01")
    rewritten = panel.copy()
    rewritten.loc[rewritten.index > cut_off] *= 1.5
    long_rewritten = long_panel.copy()
    long_rewritten.loc[long_rewritten.index > cut_off] *= 1.5
    before = run_backtest(panel, models=models, horizons=[3, 6, 9], min_train=36, series_ids=["A", "B"], long_panel=long_panel)
    after = run_backtest(rewritten, models=models, horizons=[3, 6, 9], min_train=36, series_ids=["A", "B"], long_panel=long_rewritten)
    columns = ["series", "model", "horizon", "origin", "p10", "p50", "p90"]
    before = before[before["origin"] <= cut_off][columns].reset_index(drop=True)
    after = after[after["origin"] <= cut_off][columns].reset_index(drop=True)
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after)
