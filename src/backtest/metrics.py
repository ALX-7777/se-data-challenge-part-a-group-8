"""Forecast accuracy metrics, computed on the price scale (not on logs)."""

import numpy as np  # arithmetic on arrays


def pinball_loss(actual, predicted, quantile):
    """Quantile (pinball) loss for one forecast."""
    error = actual - predicted
    if error >= 0:
        return quantile * error
    return (quantile - 1.0) * error


def score_one(actual, forecast):
    """Return a dict of per-forecast scores given {q: price} and the actual price."""
    p10 = forecast[0.1]
    p50 = forecast[0.5]
    p90 = forecast[0.9]
    pinball_total = 0.0
    for q in [0.1, 0.5, 0.9]:
        pinball_total = pinball_total + pinball_loss(actual, forecast[q], q)
    return {
        "abs_error": abs(actual - p50),
        "ape": abs(actual - p50) / abs(actual),
        "pinball": pinball_total / 3.0,
        "covered": 1.0 if p10 <= actual <= p90 else 0.0,
    }


def summarise(scores, reference_scores):
    """Aggregate per-forecast scores of one model vs the random-walk reference.

    rel_mae_rw is the mean absolute error relative to the random walk on the
    same origins (1.0 = as good as the random walk, < 1 = better). Same idea as
    MASE, but scaled by the random walk's out-of-sample error.
    """
    abs_errors = []
    apes = []
    pinballs = []
    covered = []
    for row in scores:
        abs_errors.append(row["abs_error"])
        apes.append(row["ape"])
        pinballs.append(row["pinball"])
        covered.append(row["covered"])
    reference_mae = 0.0
    reference_pinball = 0.0
    for row in reference_scores:
        reference_mae = reference_mae + row["abs_error"]
        reference_pinball = reference_pinball + row["pinball"]
    reference_mae = reference_mae / len(reference_scores)
    reference_pinball = reference_pinball / len(reference_scores)
    return {
        "n": len(scores),
        "mape_pct": float(np.mean(apes) * 100),
        "rel_mae_rw": float(np.mean(abs_errors) / reference_mae),
        "pinball_rel_rw": float(np.mean(pinballs) / reference_pinball),
        "coverage_pct": float(np.mean(covered) * 100),
    }
