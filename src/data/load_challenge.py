"""Loaders for the official challenge CSVs (raw-material and energy prices)."""

import pandas as pd  # read CSVs and handle the monthly time index

import config  # file paths


def read_wide_csv(path):
    """Read a challenge 'wide' CSV and return a DataFrame indexed by month start."""
    frame = pd.read_csv(path, parse_dates=["month"])
    frame = frame.set_index("month").sort_index()
    return frame


def load_rm_prices(log):
    """Load S01-S13 and D01-D02 from rm_prices_monthly_wide.csv.

    The calendar columns are dropped, and so are the licensed L01-L08 columns,
    which are empty on purpose (L01-L03 are refilled later from the CRU sheets).
    """
    # 1. Read the file
    frame = read_wide_csv(config.RAW_FILES["rm_wide"])

    # 2. Drop calendar helpers and the empty licensed columns
    to_drop = []
    for column in frame.columns:
        if column in ["year", "month_num"] or column.startswith("L"):
            to_drop.append(column)
    frame = frame.drop(columns=to_drop)
    log.append(("rm_prices", f"Dropped columns {to_drop} (calendar helpers and empty licensed L-series)."))

    # 3. Record coverage
    for column in frame.columns:
        series = frame[column]
        first = series.first_valid_index()
        last = series.last_valid_index()
        missing = int(series.loc[first:last].isna().sum())
        log.append(("rm_prices", f"{column}: {first:%Y-%m} -> {last:%Y-%m}, {missing} gaps inside the range."))
    return frame


def load_energy_prices(log):
    """Load the energy series E01-E24 and ED01-ED06 (leading indicators)."""
    frame = read_wide_csv(config.RAW_FILES["energy_wide"])
    for column in frame.columns:
        series = frame[column]
        first = series.first_valid_index()
        last = series.last_valid_index()
        missing = int(series.loc[first:last].isna().sum())
        if missing > 0:
            log.append(("energy", f"{column}: {missing} gaps between {first:%Y-%m} and {last:%Y-%m}."))
    log.append(("energy", f"Loaded {len(frame.columns)} energy series; E20, E21 and ED06 end in 2026-07 (Eurostat lag)."))
    return frame


def load_units():
    """Return a dict {series_id: (description, unit, source)} from both challenge catalogs."""
    units = {}

    # 1. Raw-material catalog
    rm_catalog = pd.read_csv(config.RAW_FILES["rm_catalog"])
    for _, row in rm_catalog.iterrows():
        units[row["series_id"]] = (row["series_name"], row["unit"], row["provider"])

    # 2. Energy catalog
    energy_catalog = pd.read_csv(config.RAW_FILES["energy_catalog"])
    for _, row in energy_catalog.iterrows():
        units[row["series_id"]] = (row["series_name"], row["unit"], row["provider"])
    return units
