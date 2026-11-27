"""Tests of the model combination and of the regime / moving-average models. Synthetic data only."""

import numpy as np  # synthetic data
import pandas as pd  # time series

import config  # final-model mapping (patched)

from src import combination  # model combination
from src.backtest import metrics, vintage  # pinball reference, publication lags
from src.backtest.harness import run_backtest  # rolling-origin loop
from src.models import regimes  # volatility regimes and mean reversion
from src.models.context import ForecastContext  # what a model receives
from tests.test_no_leakage import HEAVY_MODELS, synthetic_long_panel, synthetic_panel  # shared synthetic data


def synthetic_record():
    """One target, horizon 3: the random walk misses by 10 %, 'good' is exact, 'bad' misses by 30 %."""
    rows = []
    for origin in pd.date_range("2019-10-01", "2026-06-01", freq="MS"):
        for model_name, factor in [("random_walk", 1.1), ("good", 1.0), ("bad", 1.3)]:
            p50 = 100.0 * factor
            rows.append({
                "series": "X", "model": model_name, "horizon": 3, "origin": origin,
                "target_month": origin + pd.DateOffset(months=3), "actual": 100.0,
                "p10": p50 * 0.95, "p50": p50, "p90": p50 * 1.05,
                "last_known": origin, "last_value": 100.0, "steps": 3,
            })
    return pd.DataFrame(rows)


def test_pinball_matches_the_metrics_module():
    record = synthetic_record().head(30)
    for i, (_, row) in enumerate(record.iterrows()):
        expected = metrics.score_one(row["actual"], {0.1: row["p10"], 0.5: row["p50"], 0.9: row["p90"]})["pinball"]
        assert abs(combination.pinball(record)[i] - expected) < 1e-12


def test_combination_waits_for_published_errors():
    # 'good' enters only once 24 of its errors are published: target month <= origin - lag.
    # First target 2020-01, so the 24th is 2021-12: usable at origin 2021-12 (lag 0) or 2022-01 (lag 1).
    record = synthetic_record()
    for lag, first_active in [(0, "2021-12-01"), (1, "2022-01-01")]:
        rows, weights = combination.combine(record, record, {"X": lag})
        rows = pd.DataFrame(rows).set_index("origin")
        active = rows[abs(rows["p50"] - 110.0) > 1e-9]
        assert active.index.min() == pd.Timestamp(first_active)
        assert np.allclose(active["p50"], np.sqrt(100.0 * 110.0))  # good + random walk, equal weights (log scale)
        used = pd.DataFrame(weights)
        assert (used[used["model"] == "bad"]["weight"] == 0).all()  # never beat the random walk


def test_changing_the_future_never_changes_past_combinations(monkeypatch):
    from src.models.registry import MODELS
    monkeypatch.setattr(regimes, "MARKET_PRICES", ["A", "B"])  # the market-price models run on the synthetic series too
    models = {}
    for name in MODELS:
        if name not in HEAVY_MODELS:
            models[name] = MODELS[name]
    panel = synthetic_panel()
    cut_off = pd.Timestamp("2023-12-01")
    rewritten = panel.copy()
    rewritten.loc[rewritten.index > cut_off] *= 1.5
    lags = combination.target_lags(vintage.publication_lags(panel), ["A", "B"])
    combined = []
    for data in [panel, rewritten]:
        forecasts = run_backtest(data, models=models, horizons=[3, 6, 9], min_train=36, series_ids=["A", "B"],
                                 long_panel=synthetic_long_panel(data))
        rows, _ = combination.combine_all(forecasts, forecasts, lags)
        rows = pd.DataFrame(rows)
        columns = ["series", "model", "horizon", "origin", "p10", "p50", "p90"]
        combined.append(rows[rows["origin"] <= cut_off][columns].reset_index(drop=True))
    assert len(combined[0]) > 0
    pd.testing.assert_frame_equal(combined[0], combined[1])


def context_for(log_history, origin):
    """A forecast context for a single synthetic series, posing as a market price (copper in EUR)."""
    known = pd.DataFrame({"D01": np.exp(log_history)})
    return ForecastContext(series_id="D01", origin=origin, horizon=3, history=log_history, known=known)


def test_vol_regime_band_is_wider_in_a_turbulent_regime():
    # 24 calm months (1 % a month), then 24 turbulent months (8 %), and so on
    rng = np.random.default_rng(0)
    index = pd.date_range("1992-01-01", periods=384, freq="MS")
    sigma = np.where((np.arange(384) // 24) % 2 == 0, 0.01, 0.08)
    log_history = pd.Series(np.log(100) + np.cumsum(rng.normal(0, sigma)), index=index)
    calm_end = index[24 * 15 - 1]       # last month of block 14 (even: calm)
    turbulent_end = index[24 * 14 - 1]  # last month of block 13 (odd: turbulent)
    calm = regimes.rw_vol_regime(context_for(log_history.loc[:calm_end], calm_end))
    turbulent = regimes.rw_vol_regime(context_for(log_history.loc[:turbulent_end], turbulent_end))
    assert turbulent[0.9] - turbulent[0.1] > 3 * (calm[0.9] - calm[0.1])
    assert calm[0.5] == float(log_history.loc[calm_end])  # P50 = last value


def test_moving_mean_learns_mean_reversion():
    # log price reverts to its mean: after a jump far above it, the P50 must point down
    rng = np.random.default_rng(1)
    index = pd.date_range("1992-01-01", periods=360, freq="MS")
    values = np.zeros(360)
    for t in range(1, 360):
        values[t] = 0.8 * values[t - 1] + rng.normal(0, 0.05)
    values[-1] = 0.4  # far above the long-run mean (0)
    log_history = pd.Series(np.log(100) + values, index=index)
    forecast = regimes.moving_mean(context_for(log_history, index[-1]))
    assert forecast[0.5] < float(log_history.iloc[-1]) - 0.1


def test_final_takes_the_chosen_model_and_falls_back_to_the_random_walk(monkeypatch):
    record = synthetic_record()  # one series "X", horizon 3: random_walk (p50 110), good (100), bad (130)
    monkeypatch.setattr(config, "FINAL_MODELS", {"X": {3: "good"}})
    missing = record[(record["model"] == "good") & (record["origin"] == pd.Timestamp("2020-01-01"))].index
    rows, used = combination.final_rows(record.drop(missing))
    rows = pd.DataFrame(rows).set_index("origin")
    assert (rows["model"] == "final").all()
    assert abs(rows.loc["2021-01-01", "p50"] - 100.0) < 1e-9  # the chosen model
    assert abs(rows.loc["2020-01-01", "p50"] - 110.0) < 1e-9  # it abstained here: the random walk
    assert used.set_index("origin").loc["2020-01-01", "used"] == "random_walk"
    monkeypatch.setattr(config, "FINAL_MODELS", {"X": {6: "good"}})  # nothing chosen for 3 months: the default
    _, used = combination.final_rows(record)
    assert set(used["used"]) == {"random_walk"}
