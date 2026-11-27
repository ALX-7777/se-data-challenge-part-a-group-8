"""Unit tests of the forecasting models (synthetic data, no real data needed)."""

import numpy as np  # synthetic data
import pandas as pd  # time series
import pytest  # skip when an optional package is missing

import config  # driver mapping (patched in tests)
from src.backtest.harness import run_backtest  # rolling-origin loop
from src.data import build_long_panel  # splice of older data
from src.models import foundation, gradient_boosting, regression  # models under test
from src.models.context import ForecastContext  # what a model receives
from src.models.registry import MODELS  # all models
from tests.test_no_leakage import synthetic_long_panel, synthetic_panel  # shared synthetic data


def test_leave_one_out_shortcut_equals_refitting():
    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    target = rng.normal(size=30)
    penalty = np.eye(4) * 5.0
    penalty[0, 0] = 0.0
    _, loo = regression.ridge_loo(design, target, penalty)
    for i in range(30):
        keep = np.arange(30) != i
        coefficients = np.linalg.solve(design[keep].T @ design[keep] + penalty, design[keep].T @ target[keep])
        assert abs((target[i] - design[i] @ coefficients) - loo[i]) < 1e-10


def lagged_pair_panel():
    """X is a random walk; Y copies X one month later (an index following its market)."""
    rng = np.random.default_rng(1)
    index = pd.date_range("2016-11-01", periods=119, freq="MS")  # -> 2026-09
    x = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.05, len(index)))), index=index)
    return pd.DataFrame({"X": x, "Y": x.shift(1)})


def test_pass_through_learns_a_one_month_delay(monkeypatch):
    # Y(t+3) - Y(t) = X moves of t, t+1 and t+2: the move of month t is already known at t.
    monkeypatch.setattr(config, "PASS_THROUGH_DRIVERS", {"Y": ["X"]})
    models = {"random_walk": MODELS["random_walk"], "pass_through": MODELS["pass_through"]}
    forecasts = run_backtest(lagged_pair_panel(), models=models, horizons=[3], min_train=36, series_ids=["X", "Y"])
    y = forecasts[forecasts["series"] == "Y"]
    errors = {}
    for model_name in models:
        rows = y[y["model"] == model_name]
        errors[model_name] = (rows["actual"] - rows["p50"]).abs().mean()
    assert errors["pass_through"] < 0.9 * errors["random_walk"]
    # X has no driver: pass_through abstains, no row is written
    assert len(forecasts[(forecasts["series"] == "X") & (forecasts["model"] == "pass_through")]) == 0


# Long history, LightGBM, Chronos ---------------------------------------------
def test_splice_rescales_older_months_without_a_jump():
    index = pd.date_range("2010-01-01", "2026-09-01", freq="MS")
    true = pd.Series(100 * np.exp(np.cumsum(np.full(len(index), 0.01))), index=index)
    long_panel = pd.DataFrame({"X": true.where(true.index >= build_long_panel.PANEL_START)})
    other_source = true * 0.98  # same moves, level 2 % lower
    row = build_long_panel.splice(long_panel, "X", other_source, "test", [])
    assert row["rescaled"]
    assert np.allclose(long_panel["X"], true)  # rescaled to the challenge level: no jump at the splice


def test_long_history_falls_back_to_the_normal_history():
    panel = synthetic_panel()
    history = np.log(panel["A"].dropna())
    plain = ForecastContext("A", panel.index[-1], 3, history, panel)
    assert plain.long_history.equals(history)
    longer = ForecastContext("A", panel.index[-1], 3, history, panel, synthetic_long_panel(panel))
    assert len(longer.long_history) > len(history)
    assert longer.long_history.index[-1] == history.index[-1]


def future_rewrite_check(models, horizons):
    """Run the backtest twice, the second time with every value after a cut-off rewritten.

    Returns the forecasts of both runs at origins up to the cut-off: they must be equal.
    """
    panel = synthetic_panel()
    long_panel = synthetic_long_panel(panel)
    cut_off = pd.Timestamp("2023-12-01")
    rewritten = panel.copy()
    rewritten.loc[rewritten.index > cut_off] *= 1.5
    long_rewritten = long_panel.copy()
    long_rewritten.loc[long_rewritten.index > cut_off] *= 1.5
    columns = ["series", "model", "horizon", "origin", "p10", "p50", "p90"]
    runs = []
    for one_panel, one_long in [(panel, long_panel), (rewritten, long_rewritten)]:
        forecasts = run_backtest(one_panel, models=models, horizons=horizons, min_train=36, series_ids=["A", "B"], long_panel=one_long)
        runs.append(forecasts[forecasts["origin"] <= cut_off][columns].reset_index(drop=True))
    return runs[0], runs[1]


def test_lightgbm_forecasts_do_not_depend_on_the_future(monkeypatch):
    monkeypatch.setattr(gradient_boosting, "GLOBAL_SERIES", ["A", "B"])
    monkeypatch.setattr(gradient_boosting, "N_TREES", 20)  # small and fast for the test
    before, after = future_rewrite_check({"lightgbm": MODELS["lightgbm"]}, [3])
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after)


def test_chronos_forecasts_do_not_depend_on_the_future(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")

    class FakePipeline:
        """Stands in for the pretrained model: depends on the whole input, so a leak would show."""
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            last = float(inputs[-1])
            mean = float(inputs.mean())
            step = [last * 0.9, (last + mean) / 2, last * 1.1]
            return torch.tensor([[step] * prediction_length], dtype=torch.float64), None

    monkeypatch.setattr(foundation, "_state", {"pipeline": FakePipeline(), "cache": {}, "new_entries": 0})
    monkeypatch.setattr(foundation, "CACHE_PATH", tmp_path / "chronos_cache.parquet")
    before, after = future_rewrite_check({"chronos_bolt": MODELS["chronos_bolt"]}, [3, 6])
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after)


def test_lightgbm_month_end_forecasts_do_not_depend_on_the_future(monkeypatch):
    # the month-end variant reads the month-end ratios and learns from the month-end start
    monkeypatch.setattr(gradient_boosting, "GLOBAL_SERIES", ["A", "B"])
    monkeypatch.setattr(gradient_boosting, "N_TREES", 20)
    monkeypatch.setattr(config, "MONTH_END_GAPS", {"A": "A"})  # any positive column works as a ratio in a test
    before, after = future_rewrite_check({"lightgbm_month_end": gradient_boosting.lightgbm_month_end}, [3])
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after)
