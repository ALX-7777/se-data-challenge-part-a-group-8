"""Direct regressions on recent price moves: own momentum and market pass-through.

A producer price index is a smoothed, delayed version of market prices: the EU
steel index follows the CRU coil price about one month later. So
the next months of an index are partly predictable from the recent moves of
its market driver and of the index itself.

The catch-up of an index on its market is mostly done within 1-3 months, so
the regression predicts the change over the next min(s, 3) months only, and
the forecast stays flat after that (random walk):
    y(t+m) - y(t) = a + b . features(t) + error,   m = min(s, 3), y = log price
features(t) = the series' own change over the last 1 and 3 months, plus, for
pass_through, the same changes of its market driver (config.PASS_THROUGH_DRIVERS).
(A first version fitted one regression per horizon up to 9 months: it
extrapolated the 2021 surge into the 2022 reversal and lost to the random walk
at 6-9 months.)

It is refitted at every origin on the data known then, with a light ridge
penalty: when the history is short, the coefficients are pulled towards zero,
i.e. towards the random walk plus the average trend. P10 / P50 / P90 = fitted
change + quantiles of the past errors over the full s months, where each
month's fitted change comes from a fit that left that month out.
"""

import numpy as np  # linear algebra

import config  # quantiles and drivers

CHANGE_MONTHS = [1, 3]       # features: log change over the last month and the last 3 months
CATCH_UP_MONTHS = 3          # predictable part: next 3 months at most, then random walk (economic prior)
RIDGE_PSEUDO_OBS = 5.0       # ridge penalty, in pseudo-observations of "no effect" (fixed a priori, not tuned)
MIN_SAMPLES = 12             # fewer training samples: the model abstains (returns None)


# 1. Building blocks ----------------------------------------------------------------
def on_monthly_index(log_series, index):
    """A log price series on a regular monthly index.

    Gaps inside the observed range are filled by linear interpolation (both
    neighbours are known, so nothing comes from the future); months after the
    last observation stay empty.
    """
    return log_series.reindex(index).interpolate(limit_area="inside")


def recent_changes(values):
    """n x len(CHANGE_MONTHS) array: log change over each CHANGE_MONTHS, dated at the end month."""
    changes = np.full((len(values), len(CHANGE_MONTHS)), np.nan)
    for column, months in enumerate(CHANGE_MONTHS):
        changes[months:, column] = values[months:] - values[:-months]
    return changes


def change_ahead(values, steps):
    """values[t + steps] - values[t], dated at t (NaN when t + steps is past the end)."""
    change = np.full(len(values), np.nan)
    change[:-steps] = values[steps:] - values[:-steps]
    return change


def data_view(context, long_history=False):
    """(known panel, log history) to fit on: the long panel when asked and it has older months, else the challenge panel."""
    if long_history and context.long_known is not None and context.series_id in context.long_known.columns:
        return context.long_known, context.long_history
    return context.known, context.history


def feature_block(context, drivers, long_history=False):
    """(own log prices, feature matrix) on the monthly index of the known panel (or of the long panel).

    Computed once per series and origin and shared by the horizons (context.cache).
    """
    key = ("regression_features", context.series_id, tuple(drivers), long_history)
    if context.cache is not None and key in context.cache:
        return context.cache[key]
    known, history = data_view(context, long_history)
    index = known.index
    if len(index) != (index[-1].year - index[0].year) * 12 + index[-1].month - index[0].month + 1:
        raise ValueError("The known panel must have one row per month")
    own = on_monthly_index(history, index).to_numpy()
    blocks = [recent_changes(own)]
    for driver in drivers:
        blocks.append(recent_changes(on_monthly_index(np.log(known[driver]), index).to_numpy()))
    result = (own, np.column_stack(blocks))
    if context.cache is not None:
        context.cache[key] = result
    return result


def ridge_loo(design, target, penalty):
    """Ridge fit and leave-one-out residuals.

    design: n x k matrix (first column = intercept), penalty: k x k matrix.
    Returns (coefficients, leave-one-out residuals). The leave-one-out residual
    of row i is residual_i / (1 - leverage_i): exact for ridge regression, no refit needed.
    """
    inverse = np.linalg.inv(design.T @ design + penalty)
    coefficients = inverse @ design.T @ target
    residuals = target - design @ coefficients
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    return coefficients, residuals / (1.0 - leverage)


CATCH_UP_MONTHS_GAP = 12  # pass_through_plus: how far the index is behind its driver over 12 months


def plus_features(known, drivers, own):
    """Extra inputs of pass_through_plus, dated at each month.

    - the driver's month-end ratio (log): where the market ended the month, vs its average;
    - the 12-month catch-up gap: the driver's 12-month log change minus the index's.
    """
    index = known.index
    columns = []
    for driver in drivers:
        gap_column = config.MONTH_END_GAPS.get(driver)
        if gap_column is not None and gap_column in known.columns:
            columns.append(np.log(known[gap_column]).to_numpy())
        market = on_monthly_index(np.log(known[driver]), index).to_numpy()
        gap = np.full(len(own), np.nan)
        months = CATCH_UP_MONTHS_GAP
        gap[months:] = (market[months:] - market[:-months]) - (own[months:] - own[:-months])
        columns.append(gap)
    return np.column_stack(columns)


def standardise(values):
    """Column means and standard deviations (a constant column keeps a scale of 1)."""
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


# 2. The direct forecast ----------------------------------------------------------------
def direct_forecast(context, drivers, plus=False, long_history=False, flat=False):
    """Quantile forecast {q: log value} from the direct regression, or None if not enough data.

    long_history: fit on the long panel (older public months) when the series has them.
    flat: the P50 after 3 months is exactly the 3-month P50, as the design says.
        Without it, the median of the full-horizon errors is added to the P50, which moves it
        after 3 months. The band still comes from the full-horizon errors, around that P50.
        Up to 3 months both versions are identical.
    """
    known, history = data_view(context, long_history)
    own, features = feature_block(context, drivers, long_history)
    if plus:
        features = np.column_stack([features, plus_features(known, drivers, own)])
    steps = context.steps
    fit_steps = min(steps, CATCH_UP_MONTHS)
    # both changes are known only when the end month is observed (<= last observation)
    fit_change = change_ahead(own, fit_steps)    # what the regression predicts
    full_change = change_ahead(own, steps)       # what the band must cover
    usable = ~np.isnan(features).any(axis=1) & ~np.isnan(fit_change)
    now = features[known.index.get_loc(history.index[-1])]  # at the last observed month
    if np.isnan(now).any() or usable.sum() < MIN_SAMPLES:
        return None
    values = features[usable]

    # standardise the features so the ridge penalty treats them alike
    mean, scale = standardise(values)
    design = np.column_stack([np.ones(len(values)), (values - mean) / scale])
    penalty = np.eye(design.shape[1]) * RIDGE_PSEUDO_OBS
    penalty[0, 0] = 0.0  # the intercept (average trend) is not shrunk
    coefficients, loo_residuals = ridge_loo(design, fit_change[usable], penalty)
    point = coefficients[0] + ((now - mean) / scale) @ coefficients[1:]
    # each month's prediction from a fit without that month
    held_out_prediction = fit_change[usable] - loo_residuals

    # band: past errors over the full s months, each prediction made without the month it predicts
    has_full = ~np.isnan(full_change[usable])
    if has_full.sum() < MIN_SAMPLES:
        return None
    errors = full_change[usable][has_full] - held_out_prediction[has_full]
    last = float(context.history.iloc[-1])
    forecast = {}
    if flat:
        # P50 = the forecast over the fitted (at most 3-month) catch-up, the same at every longer horizon
        centre = float(np.median(fit_change[usable] - held_out_prediction))
        for q in config.QUANTILES:
            forecast[q] = last + point + centre + float(np.quantile(errors, q) - np.median(errors))
        return forecast
    for q in config.QUANTILES:
        forecast[q] = last + point + float(np.quantile(errors, q))
    return forecast


# 3. Models ---------------------------------------------------------------------------------
def momentum(context):
    """Own momentum: next 3-month change regressed on the series' own last 1- and 3-month changes, flat after."""
    return direct_forecast(context, [])


def pass_through(context):
    """Market pass-through: own momentum + the market driver's last 1- and 3-month changes, flat after 3 months."""
    if context.series_id not in config.PASS_THROUGH_DRIVERS:
        return None
    return direct_forecast(context, config.PASS_THROUGH_DRIVERS[context.series_id])


ENERGY_DRIVER = "ED01"  # Brent in EUR: leads the steel and aluminium indices by r = 0.35-0.39 at 3 months


def pass_through_energy(context):
    """Pass-through + Brent's last 1- and 3-month changes (energy cost), for the indices whose driver is not oil."""
    if context.series_id not in config.PRICE_INDEX_TARGETS or context.series_id not in config.PASS_THROUGH_DRIVERS:
        return None
    drivers = config.PASS_THROUGH_DRIVERS[context.series_id]
    if ENERGY_DRIVER in drivers or "E02" in drivers:
        return None  # plastics: oil is already the driver
    return direct_forecast(context, drivers + [ENERGY_DRIVER])


def pass_through_plus(context):
    """Pass-through + where the driver ended the month + the 12-month catch-up gap, flat after 3 months."""
    if context.series_id not in config.PASS_THROUGH_DRIVERS:
        return None
    return direct_forecast(context, config.PASS_THROUGH_DRIVERS[context.series_id], plus=True)


def pass_through_plus_long(context):
    """pass_through_plus trained on the long public history (Eurostat from 2000, US from 1990), P50 held flat after 3 months."""
    if context.series_id not in config.PASS_THROUGH_DRIVERS:
        return None
    return direct_forecast(context, config.PASS_THROUGH_DRIVERS[context.series_id], plus=True,
                           long_history=True, flat=True)


# 4. Nowcast of a series published late ------------------------------
NOWCAST_LAGS = [1, 2]      # the driver's changes 1 and 2 months earlier (stainless: alloy surcharge)
NOWCAST_MIN_SAMPLES = 24   # fewer training months or past errors: the model abstains


def lagged(values, months):
    """values shifted forward by `months` (value of month t - months, dated at t)."""
    out = np.full(len(values), np.nan)
    out[months:] = values[:-months]
    return out


def nowcast_path(start, known_until, steps, own_change, driver_change, coefficients):
    """Log change over `steps` months after month `start`, month by month.

    Each month's change = b1 x driver change 1 month before + b2 x 2 months before
    + c x own previous change. A driver change after `known_until` is not known: 0.
    """
    total = 0.0
    previous = own_change[start]
    for k in range(1, steps + 1):
        month = start + k
        step = coefficients[-1] * previous
        for position, months in enumerate(NOWCAST_LAGS):
            source = month - months
            if source <= known_until:
                step = step + coefficients[position] * driver_change[source]
        total = total + step
        previous = step
    return total


def stainless_nowcast(context):
    """Stainless from nickel: the alloy surcharge follows nickel 1-2 months later, and L02 is published a month late."""
    driver = config.NOWCAST_DRIVERS.get(context.series_id)
    if driver is None:
        return None
    known = context.known
    if context.long_known is not None and driver in context.long_known.columns:
        known = context.long_known
    index = known.index
    own = on_monthly_index(context.long_history, index).to_numpy()
    market = on_monthly_index(np.log(known[driver]), index).to_numpy()
    own_change = np.full(len(own), np.nan)
    own_change[1:] = own[1:] - own[:-1]
    driver_change = np.full(len(market), np.nan)
    driver_change[1:] = market[1:] - market[:-1]

    # fit: own change of month t on the driver's changes 1-2 months before and its own previous change
    columns = []
    for months in NOWCAST_LAGS:
        columns.append(lagged(driver_change, months))
    columns.append(lagged(own_change, 1))
    design = np.column_stack(columns)
    usable = ~np.isnan(design).any(axis=1) & ~np.isnan(own_change)
    if usable.sum() < NOWCAST_MIN_SAMPLES:
        return None
    x = design[usable]
    coefficients = np.linalg.solve(x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ own_change[usable])  # no intercept

    last = index.get_loc(context.history.index[-1])
    lag = context.steps - context.horizon  # months between the last observation and the origin
    steps = context.steps
    point = nowcast_path(last, last + lag, steps, own_change, driver_change, coefficients)

    # band: the same rule from every past month, with the driver known `lag` months after it
    errors = []
    for start in range(len(own) - steps):
        if start + steps > last:
            break
        needed = [own_change[start], own[start], own[start + steps]]
        for k in range(1, steps + 1):
            for months in NOWCAST_LAGS:
                if start + k - months <= start + lag:
                    needed.append(driver_change[start + k - months])
        if np.isnan(needed).any():
            continue
        predicted = nowcast_path(start, start + lag, steps, own_change, driver_change, coefficients)
        errors.append(own[start + steps] - own[start] - predicted)
    if len(errors) < NOWCAST_MIN_SAMPLES:
        return None
    errors = np.array(errors)
    errors = errors - np.median(errors)
    level = float(context.history.iloc[-1])
    forecast = {}
    for q in config.QUANTILES:
        forecast[q] = level + point + float(np.quantile(errors, q))
    return forecast
