"""Guards that protect the forecast from look-ahead leakage."""

import pandas as pd  # timestamps and DataFrame / Series handling


def to_month_start(value):
    """Return the first day of the month of a date-like value as a Timestamp."""
    stamp = pd.Timestamp(value)
    return pd.Timestamp(year=stamp.year, month=stamp.month, day=1)


def months_between(start, end):
    """Number of whole months from `start` to `end` (e.g. 2026-08 -> 2026-12 = 4)."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    return (end.year - start.year) * 12 + (end.month - start.month)


def assert_no_future(data, origin, label="data"):
    """Raise ValueError if any row of `data` is dated after the origin month.

    `data` is a Series or DataFrame indexed by month-start timestamps. Rows that
    are entirely missing are ignored, because an empty future row carries no
    information.
    """
    origin_month = to_month_start(origin)
    if isinstance(data, pd.DataFrame):
        non_empty = data.dropna(how="all")
    else:
        non_empty = data.dropna()
    if len(non_empty) == 0:
        return
    last_date = non_empty.index.max()
    if last_date > origin_month:
        message = (
            f"Leakage in {label}: last observed date {last_date:%Y-%m} "
            f"is after the origin {origin_month:%Y-%m}"
        )
        raise ValueError(message)


def months_before(origin, n_months):
    """Month-start timestamp n_months before the origin month."""
    return to_month_start(origin) - pd.DateOffset(months=n_months)


def real_time_view(panel, origin, lags):
    """Return the panel as it was published at the origin.

    Rows after the origin are dropped. For every column with a publication lag L
    in `lags` ({column: months}), values dated after origin - L are set to NaN,
    because they were not yet released at the origin.
    """
    origin_month = to_month_start(origin)
    view = panel.loc[:origin_month].copy()
    for column in lags:
        if column not in view.columns or lags[column] <= 0:
            continue
        cutoff = months_before(origin_month, lags[column])
        view.loc[view.index > cutoff, column] = float("nan")
    return view


def assert_published(data, origin, lags, label="data"):
    """Raise ValueError if a column holds a value that was not yet published at the origin."""
    for column in lags:
        if column not in data.columns:
            continue
        values = data[column].dropna()
        if len(values) == 0:
            continue
        cutoff = months_before(origin, lags[column])
        if values.index.max() > cutoff:
            raise ValueError(f"Leakage in {label}: {column} has {values.index.max():%Y-%m}, published only after {to_month_start(origin):%Y-%m}")
