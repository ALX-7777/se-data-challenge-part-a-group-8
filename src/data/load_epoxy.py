"""Loader for the epoxy resin cost build-up (benzene, acetone, ECH, other, epoxy)."""

import numpy as np  # NaN for values we discard
import pandas as pd  # read the Excel file

import config  # file path
from src.checks import to_month_start  # align dates to month start


def load_epoxy(log):
    """Return epoxy and its inputs in EUR/t, one row per month start.

    Dates fall on days 1-5 of each month and are moved to month start.
    ECH for May 2026 is a x10 typo (a tenth of its neighbours); it is set to missing.
    The epoxy price of that month is built from ECH and drops with it, so it is
    set to missing as well.
    """
    # 1. Read the file (first column = date, second column empty)
    raw = pd.read_excel(config.RAW_FILES["epoxy"], header=0)
    names = {
        raw.columns[2]: "EPOXY_BENZENE",
        raw.columns[3]: "EPOXY_ACETONE",
        raw.columns[4]: "EPOXY_ECH",
        raw.columns[5]: "EPOXY_OTHER",
        raw.columns[6]: "EPOXY",
    }

    # 2. Align dates to month start
    rows = {}
    for _, row in raw.iterrows():
        if pd.isna(row.iloc[0]):
            continue
        month = to_month_start(row.iloc[0])
        values = {}
        for source_name in names:
            values[names[source_name]] = float(row[source_name])
        rows[month] = values
    frame = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    frame.index.name = "month"
    log.append(("epoxy", f"Dates on days 1-5 moved to month start; {len(frame)} months, {frame.index.min():%Y-%m} -> {frame.index.max():%Y-%m}."))

    # 3. Fix the known typo
    typo_month = pd.Timestamp("2026-05-01")
    if typo_month in frame.index:
        old_ech = frame.loc[typo_month, "EPOXY_ECH"]
        old_epoxy = frame.loc[typo_month, "EPOXY"]
        frame.loc[typo_month, "EPOXY_ECH"] = np.nan
        frame.loc[typo_month, "EPOXY"] = np.nan
        log.append(("epoxy", f"2026-05 ECH = {old_ech:.1f} looks like a x10 typo (a tenth of its neighbours) -> set to missing."))
        log.append(("epoxy", f"2026-05 EPOXY = {old_epoxy:.0f} is pulled down by the same typo -> set to missing."))
    return frame
