"""What a forecasting model receives: everything known at the origin, nothing later.

Every model has the same signature:
    model(context) -> {0.1: value, 0.5: value, 0.9: value}
with values on the log scale. The backtest and the official forecast build the
context in the same way (src/backtest/harness.py), so a model cannot tell a
backtest origin from the official one.
"""

from dataclasses import dataclass, field  # simple read-only record
from functools import cached_property  # compute derived values once per context

import numpy as np  # logs
import pandas as pd  # timestamps and series

from src.checks import months_between  # month arithmetic


@dataclass(frozen=True)
class ForecastContext:
    """One forecast to make.

    series_id  target series, e.g. "S07" or "RM6_NE_IQI_433520"
    origin     forecast date T (month start)
    horizon    months after the origin (3, 6 or 9)
    history    log of the target, observed months only, all <= T
    known      every panel series as known at T (price levels): nothing after T,
               and a series published late stops earlier (NaN until published)
    long_known the long-history panel as known at T (older months from public
               data and older licensed files; same values as `known` from 2016-11),
               or None when it is not built
    cache      scratch dict shared by all contexts of one origin (every series and
               horizon), so a model can reuse work, e.g. train one global model
               per origin; created fresh for every origin, so nothing leaks
               between origins. Keys must name the series when the work is per series.
    components the bill-of-materials components when the target is a cost index
               (masses and price series, no date), else None
    """

    series_id: str
    origin: pd.Timestamp
    horizon: int
    history: pd.Series
    known: pd.DataFrame
    long_known: pd.DataFrame = None
    cache: dict = field(default=None, compare=False, repr=False)
    components: list = field(default=None, compare=False, repr=False)

    @cached_property
    def long_history(self):
        """Log of the target over the long history known at T (the normal history if there is no older data)."""
        if self.long_known is None or self.series_id not in self.long_known.columns:
            return self.history
        levels = self.long_known[self.series_id].dropna()
        if len(levels) <= len(self.history):
            return self.history
        return np.log(levels)

    @cached_property
    def target_month(self):
        """Month being forecast: origin + horizon."""
        return self.origin + pd.DateOffset(months=self.horizon)

    @cached_property
    def steps(self):
        """Months from the target's last observation to the target month.

        Equals the horizon, plus the publication lag for a series published
        late: CRU stainless (L02) at the official origin is 4, 7 and 10 steps.
        """
        return months_between(self.history.index[-1], self.target_month)


def univariate(function):
    """Turn a model(train_log, h, origin) that only uses its own history into a model(context).

    h is the number of steps from the last observation to the target month.
    """
    def model(context):
        return function(context.history, context.steps, context.origin)
    model.__name__ = function.__name__
    model.__doc__ = function.__doc__
    return model
