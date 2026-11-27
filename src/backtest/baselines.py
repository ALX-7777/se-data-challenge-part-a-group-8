"""Naive baseline forecasters.

Every baseline has the same signature (src/models/registry.py adapts it to model(context)
with univariate, src/models/context.py):
    model(train_log, h, origin, context=None) -> {0.1: value, 0.5: value, 0.9: value}
where `train_log` is the log-price history up to the origin (no later data),
`h` is the number of months between the last observation and the target month,
`context` is the full panel cut at the origin (for exogenous features such as
energy prices; may be None), and the returned values are on the log scale.
"""

import numpy as np  # quantiles and means

import config  # quantile levels


def h_month_changes(train_log, h):
    """Overlapping h-month log changes inside the training window (both ends <= origin)."""
    values = train_log.to_numpy()
    changes = []
    for start in range(len(values) - h):
        changes.append(values[start + h] - values[start])
    return np.array(changes)


def empirical_quantiles(changes):
    """Return {q: quantile of changes} for the configured quantile levels."""
    result = {}
    for q in config.QUANTILES:
        result[q] = float(np.quantile(changes, q))
    return result


def random_walk(train_log, h, origin, context=None):
    """P50 = last value. Band = past h-month changes, centred on their median."""
    last = float(train_log.iloc[-1])
    changes = h_month_changes(train_log, h)
    quantiles = empirical_quantiles(changes - np.median(changes))
    forecast = {}
    for q in quantiles:
        forecast[q] = last + quantiles[q]
    return forecast


def drift(train_log, h, origin, context=None):
    """P50 = last value + h x average monthly change over the whole window.

    Band = past h-month changes centred on their median, shifted by the drift.
    """
    last = float(train_log.iloc[-1])
    first = float(train_log.iloc[0])
    monthly_drift = (last - first) / (len(train_log) - 1)
    changes = h_month_changes(train_log, h)
    quantiles = empirical_quantiles(changes - np.median(changes))
    forecast = {}
    for q in quantiles:
        forecast[q] = last + h * monthly_drift + quantiles[q]
    return forecast


def mean_change(train_log, h, origin, context=None):
    """P50 = last value + mean of past h-month changes. Band = raw empirical quantiles."""
    last = float(train_log.iloc[-1])
    changes = h_month_changes(train_log, h)
    quantiles = empirical_quantiles(changes)
    forecast = {}
    for q in quantiles:
        forecast[q] = last + quantiles[q]
    forecast[0.5] = last + float(np.mean(changes))
    return forecast


BASELINES = {
    "random_walk": random_walk,
    "drift": drift,
    "mean_change": mean_change,
}
