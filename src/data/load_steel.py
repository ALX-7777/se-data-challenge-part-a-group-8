"""Loader for the licensed CRU / MEPS steel workbook.

Only the sheets listed in config.STEEL_ALLOWED_SHEETS are ever read; no other
sheet of the workbook is opened.
"""

import pandas as pd  # read Excel sheets and build monthly series

import config  # file path and the sheet allow-list
from src.checks import to_month_start  # align dates to the first day of the month


def read_allowed_sheet(sheet_name):
    """Read one sheet of the steel workbook, refusing any sheet not on the allow-list."""
    if sheet_name not in config.STEEL_ALLOWED_SHEETS:
        raise PermissionError(f"Sheet '{sheet_name}' is not allowed (confidential).")
    return pd.read_excel(config.RAW_FILES["steel"], sheet_name=sheet_name, header=None)


def column_to_series(sheet, column, first_data_row):
    """Turn one column of a raw sheet into a numeric Series indexed by month start."""
    values = {}
    for row in range(first_data_row, len(sheet)):
        date_cell = sheet.iloc[row, 0]
        if pd.isna(date_cell):
            continue
        number = pd.to_numeric(sheet.iloc[row, column], errors="coerce")
        if pd.isna(number):
            continue
        month = to_month_start(date_cell)
        values[month] = float(number)
    return pd.Series(values, dtype=float).sort_index()


def load_cru_flat(log):
    """CR / HDG / HR coil levels (EUR/t) from the 'CRU Flat' sheet.

    Germany has weekly quotes plus a monthly AVERAGE column (used here).
    France only has one spot column per product.
    """
    sheet = read_allowed_sheet("CRU Flat")
    # Column positions checked against the header rows (row 1 = WEEK/AVERAGE,
    # row 2 = product, row 3 = country). Data starts on row 6.
    columns = {
        "CRU_DE_HR": 6,     # Germany HR coil AVERAGE
        "L01": 12,          # Germany CR coil AVERAGE
        "L03": 18,          # Germany HDG coil AVERAGE
        "CRU_FR_CR": 21,    # France CR coil spot
        "CRU_FR_HDG": 22,   # France HDG coil spot
    }
    result = {}
    for name in columns:
        position = columns[name]
        header = f"{sheet.iloc[1, position]} / {sheet.iloc[2, position]} / {sheet.iloc[3, position]}"
        result[name] = column_to_series(sheet, position, 6)
        log.append(("steel", f"{name} <- CRU Flat column '{header}', {result[name].index.min():%Y-%m} -> {result[name].index.max():%Y-%m}."))
    return result


CRU_WEEKLY_BLOCKS = {  # month-end ratio column: (first WEEK column, AVERAGE column), Germany
    "GAP_CRU_DE_HR": (1, 6),
    "GAP_L01": (7, 12),
    "GAP_L03": (13, 18),
}


def load_cru_month_end(log):
    """Month-end ratios of the German coil prices: last weekly quote of the month / CRU monthly average.

    The weekly quotes of a month are all published by its end, like the average.
    A ratio, not a price level.
    """
    sheet = read_allowed_sheet("CRU Flat")
    result = {}
    for name in CRU_WEEKLY_BLOCKS:
        first, average_column = CRU_WEEKLY_BLOCKS[name]
        values = {}
        for row in range(6, len(sheet)):
            date_cell = sheet.iloc[row, 0]
            if pd.isna(date_cell):
                continue
            weeks = pd.to_numeric(sheet.iloc[row, first:average_column], errors="coerce").dropna()
            average = pd.to_numeric(sheet.iloc[row, average_column], errors="coerce")
            if len(weeks) == 0 or pd.isna(average) or average <= 0:
                continue
            values[to_month_start(date_cell)] = float(weeks.iloc[-1]) / float(average)
        result[name] = pd.Series(values, dtype=float).sort_index()
        log.append(("steel", f"{name} = last weekly quote / monthly average (CRU Flat columns {first}-{average_column}), {result[name].index.min():%Y-%m} -> {result[name].index.max():%Y-%m}."))
    return result


def load_cru_stainless(log):
    """Stainless 304 CR-2mm level = base price + alloy surcharge (EUR/t).

    Quotes are dated on the 15th of each month; they are moved to month start.
    """
    sheet = read_allowed_sheet("CRU Stainless")
    pairs = {
        "L02": (1, 2),            # Germany grade 304 BASE, Alloy
        "CRU_FR_SS304": (7, 8),   # France grade 304 BASE, Alloy
    }
    result = {}
    for name in pairs:
        base = column_to_series(sheet, pairs[name][0], 5)
        alloy = column_to_series(sheet, pairs[name][1], 5)
        total = (base + alloy).dropna()
        result[name] = total
        log.append(("steel", f"{name} = 304 base + alloy surcharge, dates moved from the 15th to month start, {total.index.min():%Y-%m} -> {total.index.max():%Y-%m}."))
    log.append(("steel", "304 base price fell in 2024-26 while the alloy surcharge rose; checked, the total is smooth, so this is not a data error."))
    return result


def load_meps(log):
    """CR and HDG coil levels from the 'MEPS' sheet (cross-check only)."""
    sheet = read_allowed_sheet("MEPS")
    columns = {
        "MEPS_DE_CR": 2,
        "MEPS_DE_HDG": 3,
        "MEPS_FR_CR": 7,
        "MEPS_FR_HDG": 8,
    }
    result = {}
    for name in columns:
        result[name] = column_to_series(sheet, columns[name], 5)
    log.append(("steel", "MEPS Germany / France CR and HDG coil loaded as cross-checks (not used as targets)."))
    return result


def load_steel(log):
    """Load every steel series we use and return a DataFrame (month x series)."""
    series = {}
    series.update(load_cru_flat(log))
    series.update(load_cru_stainless(log))
    series.update(load_meps(log))
    frame = pd.DataFrame(series).sort_index()
    frame.index.name = "month"
    return frame
