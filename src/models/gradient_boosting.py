"""LightGBM quantile model: one global model for all material series, retrained at every origin.

Instead of one model per series, a single model learns from every material
series at once (18 series, metals back to 1992 thanks to the long panel), so it
can learn patterns such as "after a large 12-month rally, the next months are
weaker" from many markets and crises. One model per horizon and per quantile
(P10, P50, P90), with the quantile (pinball) loss, retrained at every origin on
the data known then. Settings are fixed a priori (small, slow-learning trees),
not tuned on the backtest.

Inputs at the last observed month of each series (all known at the origin):
- the series' own log changes over 1, 3, 6 and 12 months, its distance to its
  12- and 36-month average, its volatility over 6 and 24 months;
- whether it is a producer price index, and the 1- and 3-month changes of its
  market driver (config.PASS_THROUGH_DRIVERS) when it has one;
- common market drivers: Brent in EUR, EUR/USD, TTF gas (3-month changes);
- copper and aluminium: the LME 3-month/cash carry and the 3-month change of LME stocks;
- lightgbm_macro only: US industrial production, broad dollar index and US
  10-year yield (external public data).
Label: log change of the series over `steps` months (horizon + publication lag).
"""

import numpy as np  # logs
import pandas as pd  # feature tables

import config  # series lists, drivers, quantiles
from src.checks import months_between  # publication lag at the origin

GLOBAL_SERIES = list(config.MATERIAL_TARGETS) + config.EXTRA_BACKTEST_SERIES
COMMON_DRIVERS = {"brent": "ED01", "eurusd": "S06", "ttf_gas": "E05"}
LME_INPUTS = {
    "D01": ("LME_CU_CASH_EUR", "LME_CU_3M_EUR", "LME_CU_STOCK"), "S01": ("LME_CU_CASH_EUR", "LME_CU_3M_EUR", "LME_CU_STOCK"),
    "D02": ("LME_AL_CASH_EUR", "LME_AL_3M_EUR", "LME_AL_STOCK"), "S02": ("LME_AL_CASH_EUR", "LME_AL_3M_EUR", "LME_AL_STOCK"),
}
MACRO_LOG_INPUTS = {"us_industrial_production": "X_US_INDPRO", "usd_broad_index": "X_USD_BROAD"}
MACRO_POINT_INPUTS = {"us_10y_yield": "X_US_10Y"}  # a yield: change in points, not in log
MIN_ROWS = 100  # fewer training rows: the model abstains
N_TREES = 200
PARAMS = {  # LightGBM native names; fixed a priori, deterministic
    "objective": "quantile", "learning_rate": 0.03, "num_leaves": 8, "min_data_in_leaf": 40,
    "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "lambda_l2": 1.0,
    "seed": 0, "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1,
}


# 1. Inputs ---------------------------------------------------------------------------------
def log_on_index(known, column, index):
    """Log of a panel column on the monthly index (inside gaps interpolated), NaN if absent."""
    if column not in known.columns:
        return pd.Series(np.nan, index=index)
    return np.log(known[column]).reindex(index).interpolate(limit_area="inside")


def month_end_gap(known, series_id, index):
    """log(last price of the month / monthly mean) of a series, or NaN where it has none."""
    column = config.MONTH_END_GAPS.get(series_id)
    if column is None or column not in known.columns:
        return pd.Series(np.nan, index=index)
    return np.log(known[column]).reindex(index)


def month_end_inputs(known, series_id, index, y):
    """Month-end inputs: own and driver month-end ratios, and the 12-month catch-up gap of an index."""
    inputs = {"own_month_end_gap": month_end_gap(known, series_id, index)}
    driver_gap = pd.Series(np.nan, index=index)
    catch_up = pd.Series(np.nan, index=index)
    if series_id in config.PASS_THROUGH_DRIVERS:
        driver_id = config.PASS_THROUGH_DRIVERS[series_id][0]
        driver_gap = month_end_gap(known, driver_id, index)
        driver = log_on_index(known, driver_id, index)
        catch_up = (driver - driver.shift(12)) - (y - y.shift(12))
    inputs["driver_month_end_gap"] = driver_gap
    inputs["catch_up_gap_12m"] = catch_up
    return inputs


def series_inputs(known, series_id, index, with_macro, with_month_end=False):
    """(log prices, input table) of one series, every month dated at the month it describes."""
    y = log_on_index(known, series_id, index)
    monthly = y.diff()
    inputs = {
        "own_change_1m": y - y.shift(1), "own_change_3m": y - y.shift(3),
        "own_change_6m": y - y.shift(6), "own_change_12m": y - y.shift(12),
        "own_vs_mean_12m": y - y.rolling(12).mean(), "own_vs_mean_36m": y - y.rolling(36).mean(),
        "own_volatility_6m": monthly.rolling(6).std(), "own_volatility_24m": monthly.rolling(24).std(),
        "is_price_index": pd.Series(float(series_id in config.PRICE_INDEX_TARGETS), index=index),
    }
    driver = pd.Series(np.nan, index=index)
    if series_id in config.PASS_THROUGH_DRIVERS:
        driver = log_on_index(known, config.PASS_THROUGH_DRIVERS[series_id][0], index)
    inputs["driver_change_1m"] = driver - driver.shift(1)
    inputs["driver_change_3m"] = driver - driver.shift(3)
    for name in COMMON_DRIVERS:
        common = log_on_index(known, COMMON_DRIVERS[name], index)
        inputs[f"{name}_change_3m"] = common - common.shift(3)
    carry = pd.Series(np.nan, index=index)
    stock_change = pd.Series(np.nan, index=index)
    if series_id in LME_INPUTS:
        cash, forward, stock = LME_INPUTS[series_id]
        carry = log_on_index(known, forward, index) - log_on_index(known, cash, index)
        stocks = log_on_index(known, stock, index)
        stock_change = stocks - stocks.shift(3)
    inputs["lme_carry"] = carry
    inputs["lme_stock_change_3m"] = stock_change
    if with_macro:
        for name in MACRO_LOG_INPUTS:
            macro = log_on_index(known, MACRO_LOG_INPUTS[name], index)
            inputs[f"{name}_change_3m"] = macro - macro.shift(3)
            inputs[f"{name}_change_12m"] = macro - macro.shift(12)
        for name in MACRO_POINT_INPUTS:
            column = MACRO_POINT_INPUTS[name]
            level = known[column].reindex(index) if column in known.columns else pd.Series(np.nan, index=index)
            inputs[f"{name}_change_3m"] = level - level.shift(3)
    if with_month_end:
        inputs.update(month_end_inputs(known, series_id, index, y))
    return y, pd.DataFrame(inputs, index=index)


def label_offset(series_id, inputs):
    """What the label is measured from: the month-end start where the series has one, else 0."""
    if "own_month_end_gap" in inputs.columns and series_id in config.MONTH_END_GAPS:
        return inputs["own_month_end_gap"]  # NaN before daily prices exist: those months are not used
    return pd.Series(0.0, index=inputs.index)


# 2. Training at one origin -------------------------------------------------------------
def train_and_predict(context, with_macro, horizon, with_month_end=False):
    """{series_id: [P10, P50, P90 log changes]} for every global series, from models fitted at this origin.

    with_month_end: the month-end variant. It also sees the month-end ratios and the catch-up gap,
    and learns the change FROM the month-end start (what is left after the structural rule).
    """
    import lightgbm  # MIT licence, imported only when the model runs

    known = context.long_known if context.long_known is not None else context.known
    index = known.index
    key = ("lightgbm_inputs", with_macro, with_month_end)  # the inputs do not depend on the horizon
    if context.cache is not None and key in context.cache:
        per_series = context.cache[key]
    else:
        per_series = {}
        for series_id in GLOBAL_SERIES:
            if series_id in known.columns:
                per_series[series_id] = series_inputs(known, series_id, index, with_macro, with_month_end)
        if context.cache is not None:
            context.cache[key] = per_series
    train_inputs = []
    train_labels = []
    now_inputs = {}
    now_offsets = {}
    for series_id in per_series:
        y, inputs = per_series[series_id]
        last = y.last_valid_index()
        if last is None:
            continue
        steps = horizon + months_between(last, context.origin)  # horizon + publication lag
        inputs = inputs.assign(steps=float(steps))
        offset = label_offset(series_id, inputs)
        label = y.shift(-steps) - y - offset  # known only when the end month is observed
        usable = label.notna() & y.notna()
        train_inputs.append(inputs[usable])
        train_labels.append(label[usable])
        if not np.isnan(offset.loc[last]):
            now_inputs[series_id] = inputs.loc[[last]]
            now_offsets[series_id] = float(offset.loc[last])
    if len(train_inputs) == 0:
        return {}
    features = pd.concat(train_inputs)
    labels = pd.concat(train_labels)
    if len(features) < MIN_ROWS:
        return {}
    fitted = {}
    for q in config.QUANTILES:
        params = dict(PARAMS)
        params["alpha"] = q
        fitted[q] = lightgbm.train(params, lightgbm.Dataset(features, label=labels), num_boost_round=N_TREES)
    predictions = {}
    for series_id in now_inputs:
        values = []
        for q in config.QUANTILES:
            values.append(now_offsets[series_id] + float(fitted[q].predict(now_inputs[series_id])[0]))
        predictions[series_id] = sorted(values)
    return predictions


# 3. Models ---------------------------------------------------------------------------------
def make_model(with_macro, with_month_end=False):
    """A model(context) that trains the global model once per origin and horizon (context.cache)."""
    def model(context):
        if context.series_id not in GLOBAL_SERIES:
            return None
        key = ("lightgbm", with_macro, with_month_end, context.horizon)
        if context.cache is not None and key in context.cache:
            predictions = context.cache[key]
        else:
            predictions = train_and_predict(context, with_macro, context.horizon, with_month_end)
            if context.cache is not None:
                context.cache[key] = predictions
        if context.series_id not in predictions:
            return None
        last = float(context.history.iloc[-1])
        forecast = {}
        for position, q in enumerate(config.QUANTILES):
            forecast[q] = last + predictions[context.series_id][position]
        return forecast
    return model


lightgbm_global = make_model(with_macro=False)
lightgbm_global.__doc__ = "LightGBM quantile model, one global model across series (own history, drivers, LME), retrained at every origin."
lightgbm_macro = make_model(with_macro=True)
lightgbm_macro.__doc__ = "Same LightGBM model + US macro inputs (industrial production, dollar index, 10-year yield)."
lightgbm_month_end = make_model(with_macro=False, with_month_end=True)
lightgbm_month_end.__doc__ = ("The same LightGBM model, also given the month-end ratios and the catch-up gap, learning "
                              "the change from the month-end start (machine learning on top of the structural rule).")
