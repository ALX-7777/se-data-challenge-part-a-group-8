"""Tests for the accuracy checks: bootstrap, Diebold-Mariano, clustering of misses (no data needed)."""

import numpy as np  # synthetic errors
import pandas as pd  # tables

from src import accuracy_tests  # checks


def paired_table(model_errors, benchmark_errors, series="D01"):
    origins = pd.date_range("2019-10-01", periods=len(model_errors), freq="MS")
    return pd.DataFrame({"series": series, "horizon": 3, "origin": origins, "group": "market prices",
                         "error_model": model_errors, "error_benchmark": benchmark_errors})


def test_block_weights_draw_as_many_origins_as_there_are():
    rng = np.random.default_rng(0)
    weights = accuracy_tests.block_weights(80, 12, rng)
    assert weights.sum() == 80 and len(weights) == 80


def test_bootstrap_of_identical_models_is_exactly_one():
    errors = np.abs(np.random.default_rng(1).normal(size=60))
    summary = accuracy_tests.bootstrap_ratios(paired_table(errors, errors), resamples=50).iloc[0]
    assert summary["ratio"] == 1.0 and summary["low_5pct"] == 1.0 and summary["high_95pct"] == 1.0


def test_diebold_mariano_sees_a_clearly_better_model():
    rng = np.random.default_rng(2)
    benchmark = np.abs(rng.normal(size=80)) + 1.0
    statistic, p_better = accuracy_tests.diebold_mariano(benchmark * 0.7 - benchmark, 3)
    assert statistic < 0 and p_better < 0.01
    _, p_better = accuracy_tests.diebold_mariano(rng.normal(size=80), 3)  # no difference on average
    assert 0.01 < p_better < 0.99


def test_independence_test_flags_clustered_misses():
    clustered = np.array(([0] * 15 + [1] * 5) * 5)
    pi01, pi11, p_value = accuracy_tests.independence_test(*accuracy_tests.transition_counts(clustered))
    assert pi11 > pi01 and p_value < 0.01
    scattered = (np.random.default_rng(3).random(200) < 0.2).astype(int)
    _, _, p_value = accuracy_tests.independence_test(*accuracy_tests.transition_counts(scattered))
    assert p_value > 0.01
