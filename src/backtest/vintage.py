"""What was known at each forecast origin (the "ragged edge").

Series are published with different delays. At the official origin (2026-09),
CRU stainless (L02) stops in 2026-08 and the Russian crude-import series (E20,
E21, ED06) in 2026-07. The backtest replays those delays at every past origin,
so a model only ever sees what it would have seen on that date.

We have no archive of past releases, so revisions are not replayed: a
producer price index is seen with its final, revised values.
"""

import numpy as np  # missing values
import pandas as pd  # time series

import config  # official origin
from src.checks import months_between, to_month_start  # month arithmetic


def publication_lags(panel, origin=None):
    """Return {series: publication lag in months}, measured at the official origin.

    lag = months between the origin and the series' last observation:
    0 = the origin month is known, 1 = published one month late, etc.
    Empty columns get no lag (they are never known).
    """
    if origin is None:
        origin = config.ORIGIN
    origin = to_month_start(origin)
    lags = {}
    for column in panel.columns:
        last = panel[column].last_valid_index()
        if last is None:
            continue
        lags[column] = max(0, months_between(last, origin))
    return lags


def as_known_at(panel, origin, lags):
    """Return the panel as it was known at `origin`.

    Rows after the origin are dropped, and each series is hidden after
    origin minus its publication lag. Only the series in `lags` are kept.
    """
    origin = to_month_start(origin)
    known = panel.loc[panel.index <= origin, list(lags)].copy()
    for column in lags:
        if lags[column] > 0:
            last_known = origin - pd.DateOffset(months=lags[column])
            known.loc[known.index > last_known, column] = np.nan
    return known
