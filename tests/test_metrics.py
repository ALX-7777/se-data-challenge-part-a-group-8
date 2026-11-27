"""Unit tests for metrics and baselines (no data needed)."""

import numpy as np  # synthetic data
import pandas as pd  # time series
import pytest  # approx comparisons

from src.backtest import metrics  # metrics under test
from src.backtest.baselines import BASELINES, h_month_changes  # baselines under test


def test_pinball_loss_values():
    assert metrics.pinball_loss(10.0, 8.0, 0.9) == pytest.approx(1.8)
    assert metrics.pinball_loss(10.0, 12.0, 0.9) == pytest.approx(0.2)
    assert metrics.pinball_loss(10.0, 10.0, 0.5) == 0.0


def test_coverage_and_ape():
    score = metrics.score_one(100.0, {0.1: 90.0, 0.5: 95.0, 0.9: 110.0})
    assert score["covered"] == 1.0
    assert score["ape"] == pytest.approx(0.05)
    score = metrics.score_one(100.0, {0.1: 101.0, 0.5: 105.0, 0.9: 110.0})
    assert score["covered"] == 0.0


def test_h_month_changes():
    series = pd.Series(np.log([1.0, 2.0, 4.0, 8.0]))
    changes = h_month_changes(series, 2)
    assert changes == pytest.approx([np.log(4.0), np.log(4.0)])


def test_baselines_return_ordered_quantiles():
    index = pd.date_range("2016-11-01", periods=48, freq="MS")
    rng = np.random.default_rng(0)
    train = pd.Series(np.cumsum(rng.normal(0, 0.05, 48)), index=index)
    for name in BASELINES:
        forecast = BASELINES[name](train, 6, index[-1])
        assert forecast[0.1] <= forecast[0.9], name


def test_random_walk_median_is_last_value():
    index = pd.date_range("2016-11-01", periods=48, freq="MS")
    train = pd.Series(np.linspace(0, 1, 48), index=index)
    forecast = BASELINES["random_walk"](train, 3, index[-1])
    assert forecast[0.5] == pytest.approx(1.0)
