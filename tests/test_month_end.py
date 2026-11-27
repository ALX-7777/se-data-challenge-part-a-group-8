"""Tests of the month-end ratios, the daily download cut, and the timing-of-information models.

Synthetic data only (no download, no confidential file).
"""

import numpy as np  # synthetic data
import pandas as pd  # time series

import config  # mappings patched in the tests
from src.backtest import vintage  # what is known at an origin
from src.backtest.harness import run_backtest  # rolling-origin loop
from src.data import fetch_daily, month_end  # download cut, ratios
from src.models import market, regression  # models under test
from src.models.context import ForecastContext  # what a model receives
from tests.test_no_leakage import SYNTHETIC_BOM, synthetic_panel  # shared synthetic data


def test_month_end_ratio_is_last_price_over_monthly_mean():
    days = pd.bdate_range("2026-01-01", "2026-02-28")
    daily = pd.Series(np.arange(len(days), dtype=float) + 100.0, index=days)
    ratio = month_end.month_end_ratio(daily)
    january = daily[daily.index.month == 1]
    assert abs(ratio.loc["2026-01-01"] - january.iloc[-1] / january.mean()) < 1e-12
    thin = daily[(daily.index.month == 1) | (daily.index <= "2026-02-05")]  # February: 4 days only
    assert np.isnan(month_end.month_end_ratio(thin).loc["2026-02-01"])


def test_daily_download_drops_days_after_the_origin_month():
    days = pd.date_range("2026-09-25", "2026-10-05")
    kept, dropped = fetch_daily.cut_at_origin(pd.Series(1.0, index=days))
    assert kept.index.max() == pd.Timestamp("2026-09-30")
    assert dropped == 5


def test_westmetall_table_parsing():
    html = ("<table><tr><th>date</th><th>cash</th></tr>"
            "<tr><td>30. September 2026</td><td>10,123.50</td><td>10,100.00</td><td>1,000</td></tr>"
            "<tr><td>01. October 2026</td><td>10,200.00</td><td>10,180.00</td><td>1,000</td></tr></table>")
    prices = fetch_daily.parse_westmetall(html)
    assert prices.loc["2026-09-30"] == 10123.5
    assert len(prices) == 2  # the cut happens after parsing, in cut_at_origin


def gap_panel():
    """The synthetic panel with month-end ratio columns (ratios around 1)."""
    panel = synthetic_panel()
    wave = 1.0 + 0.02 * np.sin(np.arange(len(panel)))
    panel["GAP_A"] = wave
    panel["GAP_B"] = wave[::-1]
    return panel


def test_rw_month_end_starts_from_where_the_month_ended(monkeypatch):
    monkeypatch.setattr(config, "MONTH_END_GAPS", {"A": "GAP_A"})
    panel = gap_panel()
    origin = panel.index[-1]
    history = np.log(panel["A"])
    context = ForecastContext(series_id="A", origin=origin, horizon=3, history=history, known=panel)
    forecast = market.rw_month_end(context)
    assert abs(forecast[0.5] - (history.iloc[-1] + np.log(panel["GAP_A"].iloc[-1]))) < 1e-9
    monkeypatch.setattr(config, "MONTH_END_GAPS", {})
    assert market.rw_month_end(context) is None  # no daily prices: abstains


def test_cost_index_correction_weights_each_ratio_by_its_cost(monkeypatch):
    monkeypatch.setattr(config, "MONTH_END_GAPS", {"B": "GAP_B"})
    panel = gap_panel().iloc[:-1]  # B is complete up to here
    context = ForecastContext(series_id="BOM_B", origin=panel.index[-1], horizon=3,
                              history=np.log(panel["A"]), known=panel, components=SYNTHETIC_BOM["BOM_B"])
    gap = market.cost_index_log_gap(context)
    from src import bom
    _, costs = bom.bom_index(panel, SYNTHETIC_BOM["BOM_B"], method=config.FLAT_COST_METHOD)
    month = panel.index[-1]
    share_b = costs.loc[month, "B"] / costs.loc[month].sum()
    expected = np.log(1.0 + share_b * (panel.loc[month, "GAP_B"] - 1.0))  # the flat part keeps a ratio of 1
    assert abs(gap.loc[month] - expected) < 1e-12


def test_stainless_nowcast_reads_the_driver_months_already_known(monkeypatch):
    # Y's monthly change = 0.6 x X's change one month earlier; Y is published one month late
    rng = np.random.default_rng(2)
    index = pd.date_range("2010-01-01", "2026-09-01", freq="MS")
    x_change = rng.normal(0, 0.05, len(index))
    y_change = np.zeros(len(index))
    y_change[1:] = 0.6 * x_change[:-1]
    panel = pd.DataFrame({"X": 100 * np.exp(np.cumsum(x_change)), "Y": 100 * np.exp(np.cumsum(y_change))}, index=index)
    panel.loc[index[-1], "Y"] = np.nan
    monkeypatch.setattr(config, "NOWCAST_DRIVERS", {"Y": "X"})
    origin = index[-1]
    history = np.log(panel["Y"].dropna())
    context = ForecastContext(series_id="Y", origin=origin, horizon=3, history=history, known=panel)
    forecast = regression.stainless_nowcast(context)
    # the months after Y's last observation: X moved at T-1 and T, both known at T
    expected = 0.6 * (x_change[-2] + x_change[-1])
    assert abs((forecast[0.5] - history.iloc[-1]) - expected) < 1e-3


def test_changing_the_future_never_changes_past_month_end_forecasts(monkeypatch):
    # rewrite every value after a date, ratios and BOM prices included: earlier forecasts must not move
    monkeypatch.setattr(config, "MONTH_END_GAPS", {"A": "GAP_A", "B": "GAP_B"})
    monkeypatch.setattr(config, "NOWCAST_DRIVERS", {"B": "A"})
    monkeypatch.setattr(config, "PASS_THROUGH_DRIVERS", {"B": ["A"]})
    from src.models.registry import MODELS
    models = {"random_walk": MODELS["random_walk"], "rw_month_end": market.rw_month_end,
              "pass_through_plus": regression.pass_through_plus, "stainless_nowcast": regression.stainless_nowcast}
    panel = gap_panel()
    cut_off = pd.Timestamp("2023-12-01")
    rewritten = panel.copy()
    rewritten.loc[rewritten.index > cut_off] *= 1.5
    results = []
    for data in [panel, rewritten]:
        forecasts = run_backtest(data, bom_components=SYNTHETIC_BOM, models=models, horizons=[3, 6, 9],
                                 min_train=36, series_ids=["A", "B"])
        columns = ["series", "model", "horizon", "origin", "p10", "p50", "p90"]
        results.append(forecasts[forecasts["origin"] <= cut_off][columns].reset_index(drop=True))
    produced = set(zip(results[0]["series"], results[0]["model"]))
    for expected in [("A", "rw_month_end"), ("B", "pass_through_plus"), ("B", "stainless_nowcast"), ("BOM_B", "rw_month_end")]:
        assert expected in produced  # every new model really ran before the cut-off
    pd.testing.assert_frame_equal(results[0], results[1])


def test_month_end_ratios_are_hidden_after_the_origin_like_any_series():
    panel = gap_panel()
    lags = vintage.publication_lags(panel)
    known = vintage.as_known_at(panel, pd.Timestamp("2022-05-01"), lags)
    assert known["GAP_A"].last_valid_index() == pd.Timestamp("2022-05-01")
