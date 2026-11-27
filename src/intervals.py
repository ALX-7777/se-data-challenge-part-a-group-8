"""Price ranges: calibrated P10 / P90 around any model's P50.

Five methods, compared walk-forward on the backtest:
    model               the model's own P10 / P90 (baselines: past h-month changes)
    conformal_weighted  quantiles of the model's past log errors, recent errors
                        weigh more (half-life config.INTERVAL_HALF_LIFE months)
    conformal_vol       past log errors divided by the volatility at their origin,
                        re-scaled by today's volatility (EWMA, RiskMetrics) ->
                        bands widen automatically when markets get wild
    conformal_weighted_centred, conformal_vol_centred
                        the same on errors minus their median: they calibrate the spread,
                        not the past bias (signed errors carried the 2022 crash into the
                        later bands); the volatility is floored at its median
                        to date (smooth indices had almost none before 2021)

No leakage: at origin T, only errors whose target month is <= T are used
(an error is only known once its target month has been observed).

Stress band (decision tool): the 2021-22 shock repeats. The band is widened to
the series' own moves over the same horizon during that shock (config.STRESS_WINDOW).
"""

import numpy as np  # quantiles, logs, weights
import pandas as pd  # tables and dates

import config  # interval settings and quantile levels
from src.checks import months_between  # month arithmetic

LOW = 0.1
HIGH = 0.9


# 1. Building blocks ----------------------------------------------------------------
def ewma_volatility(levels, lam=None):
    """Monthly EWMA volatility of log-returns; the value at t uses returns up to t only."""
    if lam is None:
        lam = config.EWMA_LAMBDA
    returns = np.log(levels.dropna()).diff().dropna()
    variance = float(returns.iloc[:12].var())
    sigma = {}
    for month in returns.index:
        variance = lam * variance + (1.0 - lam) * float(returns[month]) ** 2
        sigma[month] = np.sqrt(variance)
    return pd.Series(sigma)


def weighted_quantile(values, weights, q):
    """Quantile of `values` where each value counts with its weight."""
    order = np.argsort(values)
    sorted_values = np.asarray(values)[order]
    sorted_weights = np.asarray(weights)[order]
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    cumulative = cumulative / np.sum(sorted_weights)
    return float(np.interp(q, cumulative, sorted_values))


def log_pinball(actual_log, forecast_log):
    """Mean pinball loss over P10 / P50 / P90 on the log scale (comparable across series)."""
    total = 0.0
    for q in [LOW, 0.5, HIGH]:
        error = actual_log - forecast_log[q]
        if error >= 0:
            total = total + q * error
        else:
            total = total + (q - 1.0) * error
    return total / 3.0


# 2. One calibration -----------------------------------------------------------------
def calibrated_offsets(pool, method, origin, sigma):
    """Return (low offset, high offset) in log units to add to log P50.

    `pool` holds past backtest rows of the same series and horizon whose target
    month is <= origin, with columns origin, target_month, actual, p50.
    `sigma` is the EWMA volatility series of the same series.
    """
    errors = np.log(pool["actual"].to_numpy()) - np.log(pool["p50"].to_numpy())

    if method in ("conformal_weighted", "conformal_weighted_centred"):
        weights = []
        for target_month in pool["target_month"]:
            age = months_between(target_month, origin)
            weights.append(0.5 ** (age / config.INTERVAL_HALF_LIFE))
        centre = 0.0
        if method == "conformal_weighted_centred":
            centre = weighted_quantile(errors, weights, 0.5)
        return weighted_quantile(errors, weights, LOW) - centre, weighted_quantile(errors, weights, HIGH) - centre

    if method in ("conformal_vol", "conformal_vol_centred"):
        known_sigma = sigma[sigma.index <= origin]
        floor = 0.0
        if method == "conformal_vol_centred":
            floor = float(known_sigma.median())  # smooth indices: almost no volatility before 2021
        scaled = []
        for position in range(len(pool)):
            row_origin = pool["origin"].iloc[position]
            row_sigma = sigma.get(row_origin, np.nan)
            if np.isnan(row_sigma):
                continue
            row_sigma = max(row_sigma, floor)
            if row_sigma > 0:
                scaled.append(errors[position] / row_sigma)
        scaled = np.asarray(scaled)
        if method == "conformal_vol_centred":
            scaled = scaled - np.median(scaled)
        today_sigma = max(float(known_sigma.iloc[-1]), floor)
        return float(np.quantile(scaled, LOW)) * today_sigma, float(np.quantile(scaled, HIGH)) * today_sigma

    raise ValueError(f"Unknown interval method: {method}")


def apply_offsets(p50, low_offset, high_offset):
    """Turn log offsets into ordered P10 / P50 / P90 prices around p50."""
    p10 = p50 * np.exp(low_offset)
    p90 = p50 * np.exp(high_offset)
    return min(p10, p50), p50, max(p90, p50)


# 3. Walk-forward evaluation -----------------------------------------------------------
def evaluate_methods(backtest, levels_by_series, methods=None):
    """Score interval methods walk-forward on the backtest of the chosen models.

    `backtest` has columns series, horizon, origin, target_month, actual, p10, p50, p90.
    `methods` defaults to the candidates and the challengers (config.INTERVAL_METHODS +
    config.INTERVAL_CHALLENGERS). Returns one row per (series, horizon, origin, method) where
    every method could be calibrated (at least config.INTERVAL_MIN_CALIBRATION past errors).
    """
    if methods is None:
        methods = config.INTERVAL_METHODS + config.INTERVAL_CHALLENGERS
    rows = []
    for (series_id, h), group in backtest.groupby(["series", "horizon"], sort=False):
        group = group.sort_values("origin").reset_index(drop=True)
        sigma = ewma_volatility(levels_by_series[series_id])
        for position in range(len(group)):
            row = group.iloc[position]
            pool = group[group["target_month"] <= row["origin"]]
            if len(pool) < config.INTERVAL_MIN_CALIBRATION:
                continue
            actual_log = np.log(row["actual"])
            for method in methods:
                if method == "model":
                    p10, p50, p90 = row["p10"], row["p50"], row["p90"]
                else:
                    low, high = calibrated_offsets(pool, method, row["origin"], sigma)
                    p10, p50, p90 = apply_offsets(row["p50"], low, high)
                forecast_log = {LOW: np.log(p10), 0.5: np.log(p50), HIGH: np.log(p90)}
                rows.append({
                    "series": series_id, "horizon": h, "origin": row["origin"], "method": method,
                    "target_month": row["target_month"],
                    "covered": 1.0 if p10 <= row["actual"] <= p90 else 0.0,
                    "above_p90": 1.0 if row["actual"] > p90 else 0.0,  # costs ended above the band
                    "below_p10": 1.0 if row["actual"] < p10 else 0.0,
                    "log_pinball": log_pinball(actual_log, forecast_log),
                    "width_pct": (p90 / p10 - 1.0) * 100,
                })
    return pd.DataFrame(rows)


def exceedance(rows):
    """Share (%) of real values above P90 and below P10 (target 10 % each) for backtest rows with their own band."""
    above = (rows["actual"] > rows["p90"]).mean() * 100
    below = (rows["actual"] < rows["p10"]).mean() * 100
    return float(above), float(below)


def choose_methods(evaluation):
    """Pick, per horizon, the candidate method (config.INTERVAL_METHODS) with the lowest mean log pinball loss."""
    if config.INTERVAL_METHOD_OVERRIDE is not None:
        chosen = {}
        for h in evaluation["horizon"].unique():
            chosen[int(h)] = config.INTERVAL_METHOD_OVERRIDE
        return chosen
    candidates = evaluation[evaluation["method"].isin(config.INTERVAL_METHODS)]
    summary = candidates.groupby(["horizon", "method"])["log_pinball"].mean()
    chosen = {}
    for h in evaluation["horizon"].unique():
        chosen[int(h)] = summary.loc[h].idxmin()
    return chosen


def summary_table(evaluation, chosen):
    """Coverage, width and pinball per horizon x method, with the chosen one flagged."""
    rows = []
    for (h, method), group in evaluation.groupby(["horizon", "method"]):
        rows.append({
            "horizon": int(h), "method": method, "n": len(group),
            "coverage_pct": group["covered"].mean() * 100,
            "above_p90_pct": group["above_p90"].mean() * 100,
            "below_p10_pct": group["below_p10"].mean() * 100,
            "median_width_pct": group["width_pct"].median(),
            "log_pinball_x1000": group["log_pinball"].mean() * 1000,
            "chosen": "yes" if chosen.get(int(h)) == method else ("challenger" if method in config.INTERVAL_CHALLENGERS else ""),
        })
    return pd.DataFrame(rows)


# 4. Final interval at the official origin -------------------------------------------
def final_interval(backtest_rows, p50, method, origin, levels):
    """Calibrated (p10, p50, p90) at the official origin for one series and horizon.

    `backtest_rows` are the chosen model's backtest rows for that series and
    (effective) horizon. If too few errors exist, the model's own band is kept.
    """
    pool = backtest_rows[backtest_rows["target_month"] <= origin]
    if method == "model" or len(pool) < config.INTERVAL_MIN_CALIBRATION:
        return None
    sigma = ewma_volatility(levels)
    low, high = calibrated_offsets(pool, method, origin, sigma)
    return apply_offsets(p50, low, high)


# 5. Stress band: the 2021-22 shock repeats ----------------------------------
def shock_moves(levels, steps, origin, window=None):
    """Log changes of a series over `steps` months, for the moves that ended in the stress window.

    Moves are indexed by their end month; none ends after the origin (no future data).
    """
    if window is None:
        window = config.STRESS_WINDOW
    first = pd.Timestamp(window[0])
    last = min(pd.Timestamp(window[1]), origin)
    log_levels = np.log(levels.dropna())
    moves = (log_levels - log_levels.shift(steps, freq="MS")).dropna()  # by calendar month, robust to gaps
    return moves[(moves.index >= first) & (moves.index <= last)]


def stress_interval(p10, p50, p90, levels, steps, origin):
    """(p10, p50, p90) widened to the shock: the wider of the given band and P50 x the shock's 10th / 90th moves.

    The P50 is unchanged. With fewer than config.STRESS_MIN_MOVES moves in the window, the band is unchanged.
    """
    moves = shock_moves(levels, steps, origin)
    if len(moves) < config.STRESS_MIN_MOVES:
        return p10, p50, p90
    shock_p10 = p50 * float(np.exp(np.quantile(moves, LOW)))
    shock_p90 = p50 * float(np.exp(np.quantile(moves, HIGH)))
    return min(p10, shock_p10), p50, max(p90, shock_p90)
