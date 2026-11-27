"""Month-end ratios: where each month ended, relative to its average.

Our metal, coil and energy series are monthly AVERAGES. If the daily price is a
random walk, the change of a monthly average is correlated with the next one
(+0.25), and the best forecast of every future monthly average is the LAST daily
price of the month, not the month's average (Working, 1960). The ratio
    last daily price of month m / mean of the daily prices of month m
is that correction. It uses days of month m only, so it is known at the end of
month m, exactly like the average itself.

Sources: daily prices downloaded by src/data/fetch_daily.py (config.DAILY_SERIES)
and the weekly CRU quotes of the licensed sheet we already read. Columns whose
daily file is missing are skipped (the models that need them then abstain).
"""

import numpy as np  # missing values
import pandas as pd  # daily and monthly series

import config  # ratio definitions, minimum days
from src.data import load_steel  # weekly CRU coil quotes
from src.data.fetch_daily import daily_path  # where the daily downloads are


def month_end_ratio(daily):
    """Monthly ratio last value / mean of the month (month-start index).

    Months with fewer than config.MIN_DAYS_PER_MONTH values get no ratio (NaN).
    """
    daily = daily.dropna()
    month = daily.index.to_period("M").to_timestamp()
    grouped = daily.groupby(month)
    ratio = grouped.last() / grouped.mean()
    ratio[grouped.count() < config.MIN_DAYS_PER_MONTH] = np.nan
    ratio.index.name = "month"
    return ratio


def read_daily(name):
    """One downloaded daily series, or None if the file is missing."""
    path = daily_path(name)
    if not path.exists():
        return None
    table = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return table["price"]


def ratios_from_daily(log):
    """{column: monthly ratio} for config.MONTH_END_FROM_DAILY (EUR columns use the daily EUR/USD)."""
    result = {}
    eurusd = read_daily("EURUSD")
    for column in config.MONTH_END_FROM_DAILY:
        name, in_eur = config.MONTH_END_FROM_DAILY[column]
        daily = read_daily(name)
        if daily is None or (in_eur and eurusd is None):
            log.append(("transform", f"{column}: daily prices missing (run python -m src.data.fetch_daily): column skipped."))
            continue
        if in_eur:
            daily = (daily / eurusd.reindex(daily.index)).dropna()  # EUR = USD / (USD per EUR), same day
        result[column] = month_end_ratio(daily)
    return result


def month_end_ratios(log):
    """DataFrame of every month-end ratio column (month-start index, full history available)."""
    columns = ratios_from_daily(log)
    columns.update(load_steel.load_cru_month_end(log))
    frame = pd.DataFrame(columns).sort_index()
    frame.index.name = "month"
    if len(frame.columns) > 0:
        log.append(("transform", f"Month-end ratios (last price of the month / monthly mean): {', '.join(frame.columns)}."))
    return frame
