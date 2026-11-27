"""Loader for the LME copper / aluminium workbook (EUR prices and stocks)."""

import pandas as pd  # read the Excel sheet

import config  # file path
from src.checks import to_month_start  # align dates to month start


def load_lme(log):
    """Return LME cash / 3-month prices in EUR/t and LME stocks, completed months only.

    The header sits on row 5 of 'Monthly Prices'. The last row (Nov 2026) is a
    month-to-date value and is always dropped.
    """
    # 1. Read the sheet
    raw = pd.read_excel(config.RAW_FILES["lme"], sheet_name="Monthly Prices", header=4)

    # 2. Keep completed months only
    completed = raw[raw["Period status"] == "Completed month"]
    dropped = len(raw) - len(completed)
    log.append(("lme", f"Dropped {dropped} month-to-date row(s) (Nov 2026)."))

    # 3. Rename the columns we keep
    keep = {
        "Cu cash EUR/t": "LME_CU_CASH_EUR",
        "Cu 3m EUR/t": "LME_CU_3M_EUR",
        "Al cash EUR/t": "LME_AL_CASH_EUR",
        "Al 3m EUR/t": "LME_AL_3M_EUR",
        "Cu avg stocks t": "LME_CU_STOCK",
        "Al avg stocks t": "LME_AL_STOCK",
    }
    months = []
    for value in completed["Month"]:
        months.append(to_month_start(value))
    frame = pd.DataFrame(index=pd.DatetimeIndex(months, name="month"))
    for source_name in keep:
        frame[keep[source_name]] = pd.to_numeric(completed[source_name], errors="coerce").to_numpy()
    log.append(("lme", f"LME EUR prices and stocks, {frame.index.min():%Y-%m} -> {frame.index.max():%Y-%m}."))
    return frame.sort_index()
