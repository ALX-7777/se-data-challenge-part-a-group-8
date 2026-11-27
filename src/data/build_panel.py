"""Build the clean monthly panel, the BOM indices and the data quality log.

Run with:  python -m src.data.build_panel
Outputs (gitignored, contain licensed values):
    data/processed/panel.parquet       one row per month, one column per series
    data/processed/bom_index.parquet   BOM cost indices (main + sensitivities)
    data/processed/bom_costs_<product>.parquet   EUR cost of each material per product unit (main BOM)
    data/processed/series_units.csv    id, description, unit, source
Output (kept local, gitignored: it quotes BOM masses and a few licensed values):
    reports/data_quality_log.md
"""

import numpy as np  # log-returns and robust statistics
import pandas as pd  # panel assembly

import config  # paths, origin, flags and assumptions
from src import bom  # BOM cost index
from src.checks import assert_no_future, to_month_start  # leakage guard
from src.data import load_bom  # BOM components (two versions)
from src.data import load_challenge  # official RM and energy CSVs
from src.data import load_epoxy  # epoxy cost build-up
from src.data import load_lme  # LME EUR prices and stocks
from src.data import load_steel  # CRU / MEPS steel levels
from src.data import month_end  # month-end ratios (last price of the month / monthly mean)

PANEL_START = pd.Timestamp("2016-11-01")  # first month of the official challenge data


# 1. Assembly -----------------------------------------------------------------
def add_derived_series(panel, log):
    """Add EUR conversions of USD prices, the assumed plastic levels and the epoxy / brass price proxies (EPOXY_LINKED, BRASS_PROXY)."""
    conversions = {"S03_EUR": "S03", "S04_EUR": "S04", "S05_EUR": "S05"}
    for new_name in conversions:
        panel[new_name] = panel[conversions[new_name]] / panel["S06"]
    log.append(("transform", "S03/S04/S05 converted to EUR with S06 (USD per EUR): EUR = USD / S06."))

    s11 = panel["S11"]
    s11_base = s11[s11.index.year == config.INDEX_BASE_YEAR].mean()
    for plastic in config.PLASTIC_LEVEL_2021_EUR_T:
        level_2021 = config.PLASTIC_LEVEL_2021_EUR_T[plastic]
        panel[f"PLASTIC_{plastic}"] = level_2021 * s11 / s11_base
        log.append(("transform", f"PLASTIC_{plastic} = assumed {level_2021:.0f} EUR/t (2021 avg) x S11 / S11 2021 avg. ASSUMPTION: no free EUR/t source for {plastic}."))

    # 20 Nov BOM: epoxy and brass
    epoxy = panel["EPOXY"]
    first = epoxy.first_valid_index()
    linked = epoxy.copy()
    before = panel.index < first
    linked[before] = epoxy[first] * s11[before] / s11[first]
    panel["EPOXY_LINKED"] = linked
    log.append(("transform", f"EPOXY_LINKED = client epoxy price; before {first:%Y-%m} (its first month) it follows S11 from that month's level. ASSUMPTION for the BOM history only."))
    share = config.BRASS_COPPER_SHARE
    panel["BRASS_PROXY"] = share * panel["D01"] + (1.0 - share) * panel["S05_EUR"]
    log.append(("transform", f"BRASS_PROXY = {share:.2f} x D01 + {1 - share:.2f} x S05_EUR (CuZn37). ASSUMPTION: no brass series supplied."))
    return panel


def cut_at_origin(panel, log):
    """Drop every row after the origin unless ALLOW_POST_ORIGIN_DATA is True."""
    origin = to_month_start(config.ORIGIN)
    if config.ALLOW_POST_ORIGIN_DATA:
        log.append(("cut", f"ALLOW_POST_ORIGIN_DATA=True: data after {origin:%Y-%m} is KEPT."))
        return panel
    n_rows = int((panel.index > origin).sum())
    panel = panel[panel.index <= origin]
    assert_no_future(panel, origin, "panel")
    log.append(("cut", f"Panel cut at origin {origin:%Y-%m}: {n_rows} later month(s) removed (FX/energy Oct 2026, CRU Flat Oct 2026, MEPS Oct 2026, LME Oct 2026, epoxy Oct 2026)."))
    return panel


def build_panel(log):
    """Load every source, join them on month start and apply the origin cut."""
    frames = [
        load_challenge.load_rm_prices(log),
        load_challenge.load_energy_prices(log),
        load_steel.load_steel(log),
        load_lme.load_lme(log),
        load_epoxy.load_epoxy(log),
    ]
    panel = pd.concat(frames, axis=1, sort=True)
    panel.index.name = "month"
    if panel.index.has_duplicates:
        raise ValueError("Duplicate months in the panel")

    n_before = int((panel.index < PANEL_START).sum())
    panel = panel[panel.index >= PANEL_START]
    log.append(("cut", f"Panel starts {PANEL_START:%Y-%m} (challenge window); {n_before} earlier months of CRU/MEPS/LME history dropped (still in the raw files)."))

    panel = add_derived_series(panel, log)
    ratios = month_end.month_end_ratios(log)
    for column in ratios.columns:
        panel[column] = ratios[column].reindex(panel.index)
    panel = cut_at_origin(panel, log)
    return panel


# 2. Quality checks ---------------------------------------------------------------
def check_missing(panel, log):
    """Log gaps inside each series' observed range and ragged edges at the origin."""
    origin = to_month_start(config.ORIGIN)
    for column in panel.columns:
        series = panel[column]
        first = series.first_valid_index()
        last = series.last_valid_index()
        if first is None:
            log.append(("missing", f"{column}: empty."))
            continue
        gaps = int(series.loc[first:last].isna().sum())
        if gaps > 0:
            missing_months = []
            for month in series.loc[first:last][series.loc[first:last].isna()].index:
                missing_months.append(f"{month:%Y-%m}")
            log.append(("missing", f"{column}: {gaps} internal gap(s): {', '.join(missing_months)}. Left as NaN (no interpolation in the panel)."))
        if last < origin:
            log.append(("missing", f"{column}: ends {last:%Y-%m}, before the origin (ragged edge)."))
        if first > PANEL_START:
            log.append(("missing", f"{column}: starts {first:%Y-%m}."))


def check_outliers(panel, log, threshold=5.0):
    """Flag monthly log-returns with a robust z-score above the threshold.

    Robust z = (r - median) / (1.4826 x MAD). Flags are reported, not removed:
    most are real market events (COVID, 2022 energy shock, nickel squeeze).
    """
    for column in panel.columns:
        # derived series repeat the outliers of their parent series
        is_plastic_level = column.startswith("PLASTIC_")
        is_eur_conversion = column.startswith("S0") and column.endswith("_EUR")
        is_month_end_ratio = column.startswith("GAP_")  # a ratio around 1, not a price
        if is_plastic_level or is_eur_conversion or is_month_end_ratio:
            continue
        series = panel[column].dropna()
        if len(series) < 24 or (series <= 0).any():
            continue
        returns = np.log(series).diff().dropna()
        median = returns.median()
        mad = (returns - median).abs().median()
        if mad == 0:
            continue
        robust_z = (returns - median) / (1.4826 * mad)
        flagged = robust_z[robust_z.abs() > threshold]
        for month in flagged.index:
            log.append(("outlier", f"{column} {month:%Y-%m}: log-return {returns[month]:+.1%} (robust z {robust_z[month]:+.1f}). Kept."))


def cross_checks(panel, log):
    """Compare overlapping sources (LME vs D01, MEPS vs CRU)."""
    pairs = [
        ("LME_CU_CASH_EUR", "D01", "copper EUR/t"),
        ("LME_AL_CASH_EUR", "D02", "aluminium EUR/t"),
        ("MEPS_DE_CR", "L01", "German CR coil"),
        ("MEPS_DE_HDG", "L03", "German HDG coil"),
    ]
    for first_name, second_name, label in pairs:
        both = panel[[first_name, second_name]].dropna()
        relative = (both[first_name] / both[second_name] - 1.0).abs()
        returns_first = np.log(both[first_name]).diff()
        returns_second = np.log(both[second_name]).diff()
        correlation = returns_first.corr(returns_second)
        log.append(("crosscheck", f"{first_name} vs {second_name} ({label}): median |level diff| {relative.median():.2%}, monthly return correlation {correlation:.2f}, n={len(both)}."))


def flag_provisional(panel, log):
    """Log the last months of revisable series (config.PROVISIONAL_MONTHS) and the publication lags."""
    for column in config.PROVISIONAL_MONTHS:
        values = panel[column].dropna()
        n_months = config.PROVISIONAL_MONTHS[column]
        months = []
        for month in values.index[-n_months:]:
            months.append(f"{month:%Y-%m}")
        log.append(("provisional", f"{column}: {', '.join(months)} provisional (revised in later releases). Kept for the official forecast; "
                                   "a forecast without them is reported in reports/price_ranges.md."))
    lagged = []
    for column in config.PUBLICATION_LAG_MONTHS:
        lagged.append(f"{column} ({config.PUBLICATION_LAG_MONTHS[column]})")
    log.append(("provisional", f"Publication lag in months, applied to model features (APPLY_PUBLICATION_LAG = {config.APPLY_PUBLICATION_LAG}): "
                               f"{', '.join(lagged)}. Market prices (LME, IMF, ECB FX, CRU / MEPS, Ember) are known at month end."))


# 3. BOM indices ------------------------------------------------------------------
def build_bom_indices(panel, log):
    """Return a DataFrame with the main BOM indices and their sensitivities."""
    load_bom.compare_bom_versions(log)
    indices = {}
    main_costs = {}
    for version in config.BOM_VERSIONS:
        products = load_bom.build_components(version, log)
        for product_id in products:
            components = products[product_id]
            for method in ["flat", "renormalise"]:
                use_log = None
                if version == config.BOM_VERSION and method == config.FLAT_COST_METHOD:
                    use_log = log
                index, costs = bom.bom_index(panel, components, method=method, log=use_log)
                indices[f"{product_id}|{version}|{method}"] = index
                if use_log is not None:
                    main_costs[product_id] = costs
    frame = pd.DataFrame(indices)
    frame.index.name = "month"
    log.append(("bom", f"BOM indices built: cost = mass x EUR/t (cost-weighted), EUR values and the flat EUR/kg taken at {config.COST_BASE_MONTH}; "
                      f"history displayed with {config.INDEX_BASE_YEAR} average = 100; main = BOM {config.BOM_VERSION} + method '{config.FLAT_COST_METHOD}'."))
    return frame, main_costs


# 4. Outputs ----------------------------------------------------------------------
def units_table(panel):
    """Return a DataFrame id / description / unit / source for every panel column."""
    known = load_challenge.load_units()
    known.update(config.EXTRA_SERIES_INFO)
    rows = []
    for column in panel.columns:
        if column in known:
            description, unit, source = known[column]
        else:
            description, unit, source = ("UNDOCUMENTED", "?", "?")
        rows.append({"series_id": column, "description": description, "unit": unit, "source": source})
    return pd.DataFrame(rows)


def write_quality_log(log, units):
    """Write reports/data_quality_log.md from the collected log entries."""
    sections = {
        "rm_prices": "Raw-material CSV",
        "energy": "Energy CSV",
        "steel": "CRU / MEPS steel workbook (licensed)",
        "lme": "LME workbook",
        "epoxy": "Epoxy workbook",
        "transform": "Unit conversions and derived series",
        "cut": "Date window and origin cut",
        "missing": "Missing values and ragged edges",
        "provisional": "Provisional observations and publication lags",
        "outlier": "Outliers (robust z > 5 on monthly log-returns, kept)",
        "crosscheck": "Cross-checks between sources",
        "bom": "BOM",
    }
    lines = [
        "# Data quality log",
        "",
        "Generated by `python -m src.data.build_panel`. Do not edit by hand.",
        "",
        f"- Origin: **{config.ORIGIN}**, ALLOW_POST_ORIGIN_DATA = {config.ALLOW_POST_ORIGIN_DATA}",
        f"- BOM version: **{config.BOM_VERSION}**, unpriced mass method: **{config.FLAT_COST_METHOD}**",
        "- Only the allowed sheets of the steel workbook are read (allow-list in `config.STEEL_ALLOWED_SHEETS`).",
        "- Keep this file local: it quotes BOM masses and a few licensed values.",
        "",
    ]
    for key in sections:
        entries = []
        for section, message in log:
            if section == key:
                entries.append(message)
        if len(entries) == 0:
            continue
        lines.append(f"## {sections[key]}")
        lines.append("")
        for message in entries:
            lines.append(f"- {message}")
        lines.append("")

    lines.append("## Series and units")
    lines.append("")
    lines.append("| id | description | unit | source |")
    lines.append("|---|---|---|---|")
    for _, row in units.iterrows():
        lines.append(f"| {row['series_id']} | {row['description']} | {row['unit']} | {row['source']} |")
    lines.append("")
    path = config.REPORTS / "data_quality_log.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    """Build everything and save it."""
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    log = []

    panel = build_panel(log)
    check_missing(panel, log)
    check_outliers(panel, log)
    cross_checks(panel, log)
    flag_provisional(panel, log)
    bom_indices, main_costs = build_bom_indices(panel, log)

    units = units_table(panel)
    panel.to_parquet(config.DATA_PROCESSED / "panel.parquet")
    bom_indices.to_parquet(config.DATA_PROCESSED / "bom_index.parquet")
    for product_id in main_costs:
        main_costs[product_id].to_parquet(config.DATA_PROCESSED / f"bom_costs_{product_id}.parquet")
    units.to_csv(config.DATA_PROCESSED / "series_units.csv", index=False)
    path = write_quality_log(log, units)

    print(f"Panel: {panel.shape[0]} months x {panel.shape[1]} series, {panel.index.min():%Y-%m} -> {panel.index.max():%Y-%m}")
    print(f"BOM indices: {list(bom_indices.columns)}")
    print(f"Quality log: {path} ({len(log)} entries)")


if __name__ == "__main__":
    main()
