"""Models for market prices: long-history ranges and the LME 3-month price.

Market prices (copper, aluminium, nickel, CRU steel...) behave like random
walks: last month's move says nothing about the next one. Two
ways to do better than the naive random walk:
1. Better ranges. The naive band uses the past changes of the challenge window
   only (2016 onwards, a calm start). With the long history (metals from 1992,
   stainless from 2008, CRU coil from 2012), the band has seen 2008, 2011, 2015.
2. Market information. The LME 3-month price is the price agreed today for
   delivery in 3 months: the market's own forecast for copper and aluminium.
"""

import numpy as np  # logs and quantiles

import config  # quantiles and LME mapping
from src import bom  # cost of a bill of materials, for the cost indices
from src.backtest import baselines  # random walk band

MIN_ERRORS = 24  # past errors needed to build the lme_forward and rw_month_end bands


def random_walk_long(context):
    """Random walk whose band comes from the long history (metals 1992+, stainless 2008+, CRU coil 2012+)."""
    long_history = context.long_history
    if len(long_history) <= len(context.history):
        return None  # no older data: identical to random_walk
    return baselines.random_walk(long_history, context.steps, context.origin)


def lme_forward(context):
    """P50 = last value x LME 3-month / cash price (market-implied); band = past errors of that rule."""
    if context.series_id not in config.LME_FORWARD:
        return None
    cash_id, forward_id = config.LME_FORWARD[context.series_id]
    known = context.known if context.long_known is None else context.long_known
    carry = np.log(known[forward_id]) - np.log(known[cash_id])  # log(3-month / cash), month by month
    anchor = context.history.index[-1]
    if anchor not in carry.index or np.isnan(carry.loc[anchor]):
        return None
    # Only a 3-month price is available: its carry is extended linearly to 6 and 9 months (assumption).
    expected = carry * context.steps / 3.0
    target = context.long_history.reindex(carry.index)
    errors = ((target.shift(-context.steps) - target) - expected).dropna()  # realised change - market-implied change
    if len(errors) < MIN_ERRORS:
        return None
    errors = errors - errors.median()  # centred: the P50 stays on the market forward
    point = float(context.history.iloc[-1]) + float(expected.loc[anchor])
    forecast = {}
    for q in config.QUANTILES:
        forecast[q] = point + float(np.quantile(errors, q))
    return forecast


# Start from where the month ended ---------------------------------
def month_end_log_gap(context, series_id):
    """log(last price of the month / monthly mean) of a series, month by month, or None.

    Taken from the long panel when it has the ratio column (older months), else
    from the panel; both are cut at the origin like every other column.
    """
    column = config.MONTH_END_GAPS.get(series_id)
    if column is None:
        return None
    for known in [context.long_known, context.known]:
        if known is not None and column in known.columns:
            return np.log(known[column])
    return None


def cost_index_log_gap(context):
    """Month-end correction of a cost index: each material's ratio, weighted by its share of the cost.

    Materials without a month-end ratio (stainless, plastics, the unpriced part)
    keep a ratio of 1. Returns log(corrected cost / cost), month by month, or None.
    """
    _, costs = bom.bom_index(context.known, context.components, method=config.FLAT_COST_METHOD)
    corrected = costs.copy()
    found = False
    for component in context.components:
        if component["kind"] != "priced":
            continue
        column = config.MONTH_END_GAPS.get(component["level_series"])
        if column is None or column not in context.known.columns:
            continue
        ratio = context.known[column].reindex(costs.index).fillna(1.0)
        corrected[component["key"]] = corrected[component["key"]] * ratio
        found = True
    if not found:
        return None
    gap = np.log(corrected.sum(axis=1) / costs.sum(axis=1))
    return gap.reindex(context.known.index)


def rw_month_end(context):
    """Random walk from where the month ended: P50 = last monthly average x (last price of the month / its mean)."""
    if context.components is not None:
        gap = cost_index_log_gap(context)
        history = context.history
    else:
        gap = month_end_log_gap(context, context.series_id)
        history = context.long_history
    if gap is None:
        return None
    anchor = context.history.index[-1]
    if anchor not in gap.index or np.isnan(gap.loc[anchor]):
        return None
    target = history.reindex(gap.index)
    errors = ((target.shift(-context.steps) - target) - gap).dropna()  # past errors of this rule
    if len(errors) < MIN_ERRORS:
        return None
    errors = errors - errors.median()  # centred: the P50 stays on the month-end price
    point = float(context.history.iloc[-1]) + float(gap.loc[anchor])
    forecast = {}
    for q in config.QUANTILES:
        forecast[q] = point + float(np.quantile(errors, q))
    return forecast
