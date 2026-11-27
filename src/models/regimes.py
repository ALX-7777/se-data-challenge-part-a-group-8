"""Volatility regimes and mean reversion to a moving average.

Two ideas for market prices, where the random walk is hard to beat:

1. Volatility regimes (rw_vol_regime). Calm and turbulent periods do not have
   the same ranges: the naive bands covered about 45 % of the real values in
   2020-22 and about 90 % in 2023-26 (target 80 %, reports/backtest.md). This
   model keeps the random walk's P50 but builds its band only from the past
   periods that started in the same volatility regime as today: the low,
   middle or high third of the 6-month volatility (thirds of the history
   known at the origin).

2. Mean reversion to a moving average (moving_mean). When a price is far
   above its 1-year or 3-year average, does it come back, or does the trend go
   on? A direct regression of the next s-month change on the price's distance
   to its 12- and 36-month averages, refitted at every origin. The sign is
   free (reversion or trend) and the ridge penalty pulls it towards zero, i.e.
   towards the random walk. No intercept: the model adds no average trend
   (the drift baseline lost to the random walk).

Both apply to market prices only (metals and CRU steel): they need the long
history (metals from 1992, stainless from 2008, CRU coil from 2012) to see
enough calm and turbulent periods. A first run on every series also gave no
gain on the price indices, epoxy and BOM indices, whose short histories made
the regime bands erratic.
Settings fixed a priori, not tuned on the backtest.
"""

import numpy as np  # arrays, quantiles
import pandas as pd  # monthly index, rolling windows

import config  # quantiles
from src.models.regression import RIDGE_PSEUDO_OBS, change_ahead, ridge_loo, standardise  # shared with the pass-through model

VOL_MONTHS = 6            # volatility = standard deviation of the last 6 monthly log changes
N_REGIMES = 3             # low / middle / high third
MIN_SAME_REGIME = 24      # fewer past changes in today's regime: the band uses all past changes
AVERAGE_MONTHS = [12, 36]  # moving averages: 1 year and 3 years
MIN_SAMPLES = 24          # fewer training samples: the model abstains
MARKET_PRICES = [s for s in config.MATERIAL_TARGETS if s not in config.PRICE_INDEX_TARGETS]


def monthly_log(log_history):
    """Log prices on a regular monthly index (inside gaps interpolated, both neighbours known)."""
    index = pd.date_range(log_history.index[0], log_history.index[-1], freq="MS")
    return log_history.reindex(index).interpolate(limit_area="inside")


def volatility_regimes(y):
    """Regime of every month (0 = low, 1 = middle, 2 = high third of the 6-month volatility; -1 = unknown).

    The thirds are cut on the volatility of the history given (known at the origin).
    """
    volatility = y.diff().rolling(VOL_MONTHS, min_periods=VOL_MONTHS).std().to_numpy()
    known = volatility[~np.isnan(volatility)]
    if len(known) == 0:
        return np.full(len(y), -1)
    edges = np.quantile(known, [k / N_REGIMES for k in range(1, N_REGIMES)])
    regimes = np.digitize(volatility, edges)
    regimes[np.isnan(volatility)] = -1
    return regimes


def rw_vol_regime(context):
    """Random walk whose band comes from past periods in today's volatility regime (low / middle / high third)."""
    if context.series_id not in MARKET_PRICES:
        return None
    y = monthly_log(context.long_history)
    regimes = volatility_regimes(y)
    today = regimes[-1]
    if today < 0:
        return None
    changes = change_ahead(y.to_numpy(), context.steps)
    known = ~np.isnan(changes) & (regimes >= 0)
    same = known & (regimes == today)
    if same.sum() >= MIN_SAME_REGIME:
        sample = changes[same]
    elif known.sum() >= MIN_SAME_REGIME:
        sample = changes[known]
    else:
        return None
    centred = sample - np.median(sample)  # P50 = last value, as the random walk
    last = float(context.history.iloc[-1])
    forecast = {}
    for q in config.QUANTILES:
        forecast[q] = last + float(np.quantile(centred, q))
    return forecast


def moving_mean(context):
    """Mean reversion or trend: next s-month change regressed on the distance to the 12- and 36-month averages."""
    if context.series_id not in MARKET_PRICES:
        return None
    y = monthly_log(context.long_history)
    levels = np.exp(y)
    columns = []
    for months in AVERAGE_MONTHS:
        average = levels.rolling(months, min_periods=months).mean()
        columns.append((y - np.log(average)).to_numpy())
    features = np.column_stack(columns)
    target = change_ahead(y.to_numpy(), context.steps)
    usable = ~np.isnan(features).any(axis=1) & ~np.isnan(target)
    now = features[-1]
    if np.isnan(now).any() or usable.sum() < MIN_SAMPLES:
        return None
    values = features[usable]
    mean, scale = standardise(values)  # a constant feature (rounding noise only) is left unscaled
    design = (values - mean) / scale  # centred: at its usual distance to the averages, no change is predicted
    penalty = np.eye(design.shape[1]) * RIDGE_PSEUDO_OBS
    coefficients, loo_residuals = ridge_loo(design, target[usable], penalty)
    point = float(((now - mean) / scale) @ coefficients)
    errors = loo_residuals - np.median(loo_residuals)  # band around the P50, as the random walk
    last = float(context.history.iloc[-1])
    forecast = {}
    for q in config.QUANTILES:
        forecast[q] = last + point + float(np.quantile(errors, q))
    return forecast
