"""Long-history panel: the challenge panel extended backwards with older months.

Run with:  python -m src.data.build_long_panel
           (after python -m src.data.build_panel and python -m src.data.fetch_external)
Outputs:   data/processed/panel_long.parquet (gitignored: contains licensed values)
           reports/external_data_log.md (no price level)

Where the older months come from:
- public series downloaded from FRED and Eurostat (config.EXTERNAL_SERIES): IMF
  metal and energy prices from 1992, EUR/USD from 1999, US producer price
  indices, the five EU producer price indices of the challenge (Eurostat);
- the older part of the licensed files we already have: CRU coil prices from
  2012, CRU stainless from 2008, MEPS from 2012, LME from 2016-01;
- the month-end ratios, computed as in the panel from the daily prices (from
  2008) and the weekly CRU quotes (from 2012); ratios are never rescaled.

Rules:
- From the first month of the challenge panel (2016-11) on, every value is
  exactly the challenge panel's: older data only adds earlier months.
- Each older series is compared with the challenge values on the months both
  cover. If the levels differ (other source, later revisions), the older months
  are rescaled by the median ratio on that overlap, so there is no jump.
- Derived series (copper in EUR, ...) are recomputed on the older months with
  the same formulas as build_panel.
- Same origin cut as the main panel.
"""

import numpy as np  # log changes
import pandas as pd  # panel assembly

import config  # paths, origin, external series
from src.checks import assert_no_future, to_month_start  # leakage guard
from src.data import load_lme  # LME history (from 2016-01)
from src.data import load_steel  # CRU / MEPS history (allowed sheets only)
from src.data import month_end  # month-end ratios on the older months
from src.data.build_panel import PANEL_START  # first month of the challenge panel
from src.data.fetch_external import external_path  # where the downloads are

RESCALE_TOLERANCE = 0.005  # median level gap above 0.5 % on the overlap: the older months are rescaled
MIN_OVERLAP = 12           # months both sources must share to be spliced


def read_external(source, code):
    """Downloaded external series, or None if the file is missing (run fetch_external)."""
    path = external_path(source, code)
    if not path.exists():
        return None
    table = pd.read_csv(path, parse_dates=["month"], index_col="month")
    return table.iloc[:, 0]


def splice(long, column, older, source_label, log):
    """Fill the months before PANEL_START of long[column] with `older`, matched on the overlap.

    Returns one row of the external-data log (dict), or None if nothing was added.
    """
    older = older.dropna()
    both = pd.concat({"panel": long[column], "older": older}, axis=1, sort=True).dropna()
    both = both[both.index >= PANEL_START]
    if len(both) < MIN_OVERLAP:
        log.append({"column": column, "source": source_label, "status": f"skipped: only {len(both)} overlapping months"})
        return None
    ratio = both["panel"] / both["older"]
    median_ratio = float(ratio.median())
    rescaled = abs(median_ratio - 1.0) > RESCALE_TOLERANCE
    scale = median_ratio if rescaled else 1.0
    earlier = older[(older.index < PANEL_START) & (older.index >= long.index.min())] * scale
    if len(earlier) == 0:
        return None
    long.loc[earlier.index, column] = earlier
    change_correlation = np.log(both["panel"]).diff().corr(np.log(both["older"]).diff())
    row = {
        "column": column, "source": source_label, "first": f"{earlier.index.min():%Y-%m}",
        "months_added": len(earlier), "overlap_months": len(both),
        "median_level_gap_pct": (median_ratio - 1.0) * 100, "rescaled": rescaled,
        "max_level_gap_pct": float((ratio - 1.0).abs().max() * 100),
        "change_correlation": float(change_correlation), "status": "spliced",
    }
    log.append(row)
    return row


def build_long_panel(panel, log):
    """Return the long panel: older months first, then exactly the challenge panel."""
    start = to_month_start(config.LONG_PANEL_START)
    index = pd.date_range(start, panel.index.max(), freq="MS")
    long = panel.reindex(index)
    long.index.name = "month"

    # 1. Older part of the licensed files (same loaders as the panel: no rescaling expected)
    quiet_log = []
    for frame in [load_steel.load_steel(quiet_log), load_lme.load_lme(quiet_log)]:
        for column in frame.columns:
            if column in long.columns:
                splice(long, column, frame[column], "licensed file (older months)", log)

    # 2. Public series downloaded from FRED and Eurostat
    for column in config.EXTERNAL_SERIES:
        source, code, _ = config.EXTERNAL_SERIES[column]
        older = read_external(source, code)
        if older is None:
            log.append({"column": column, "source": f"{source} {code}", "status": "missing: run python -m src.data.fetch_external"})
            continue
        splice(long, column, older, f"{source} {code}", log)

    # 3. New columns: macro indicators (model inputs only, not in the challenge data)
    for column in config.EXTERNAL_FEATURES:
        source, code, _ = config.EXTERNAL_FEATURES[column]
        series = read_external(source, code)
        if series is None:
            log.append({"column": column, "source": f"{source} {code}", "status": "missing: run python -m src.data.fetch_external"})
            continue
        long[column] = series.reindex(long.index)
        log.append({"column": column, "source": f"{source} {code}", "status": f"new input, in the panel from {long[column].first_valid_index():%Y-%m}"})

    # 4. Derived series on the older months, same formulas as build_panel
    older_months = long.index < PANEL_START
    for column in config.LONG_DERIVED:
        numerator, denominator = config.LONG_DERIVED[column]
        long.loc[older_months, column] = long.loc[older_months, numerator] / long.loc[older_months, denominator]

    # 4b. Month-end ratios on the older months: same computation as the panel (ratios, no rescaling)
    ratios = month_end.month_end_ratios([])
    for column in ratios.columns:
        if column not in long.columns:
            continue
        older = ratios[column][(ratios.index < PANEL_START) & (ratios.index >= long.index.min())].dropna()
        if len(older) == 0:
            continue
        long.loc[older.index, column] = older
        log.append({"column": column, "source": "daily or weekly prices (month-end ratio)",
                    "status": f"older months added from {older.index.min():%Y-%m} (ratio, no rescaling)"})

    # 5. Same origin cut as the main panel
    origin = to_month_start(config.ORIGIN)
    if not config.ALLOW_POST_ORIGIN_DATA:
        long = long[long.index <= origin]
        assert_no_future(long, origin, "long panel")
    recent = long.loc[long.index >= PANEL_START, list(panel.columns)]
    if not recent.equals(panel.loc[recent.index, recent.columns]):
        raise ValueError("The long panel changed a challenge value: it may only add older months")
    return long


def write_log(log, long, panel):
    """Write reports/external_data_log.md (dates, gaps and correlations only, no price level)."""
    lines = [
        "# External data log",
        "",
        "Generated by `python -m src.data.build_long_panel`. Do not edit by hand.",
        "",
        f"The long panel adds months before {PANEL_START:%Y-%m} to the challenge panel; from {PANEL_START:%Y-%m} on, values are exactly the challenge panel's (checked).",
        f"Older months are rescaled when the median level gap on the overlap exceeds {RESCALE_TOLERANCE:.1%}. Derived series ({', '.join(config.LONG_DERIVED)}) are recomputed on the older months.",
        "",
        "| series | source | first month | months added | overlap months | median level gap % | max gap % | rescaled | monthly-change correlation | status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in log:
        if row.get("status") == "spliced":
            lines.append(f"| {row['column']} | {row['source']} | {row['first']} | {row['months_added']} | {row['overlap_months']} | {row['median_level_gap_pct']:+.2f} | {row['max_level_gap_pct']:.2f} | {'yes' if row['rescaled'] else 'no'} | {row['change_correlation']:.3f} | spliced |")
        else:
            lines.append(f"| {row['column']} | {row['source']} | | | | | | | | {row['status']} |")
    lines.extend(["", "## History available per target (first month in the long panel)", "", "| series | challenge panel | long panel |", "|---|---|---|"])
    for series_id in list(config.MATERIAL_TARGETS) + config.EXTRA_BACKTEST_SERIES:
        lines.append(f"| {series_id} | {panel[series_id].first_valid_index():%Y-%m} | {long[series_id].first_valid_index():%Y-%m} |")
    lines.extend(["", "## Licences of the public series", "", "| series | source | licence |", "|---|---|---|"])
    public = dict(config.EXTERNAL_SERIES)
    public.update(config.EXTERNAL_FEATURES)
    for column in public:
        source, code, licence = public[column]
        lines.append(f"| {column} | {source} {code} | {licence} |")
    lines.append("")
    path = config.REPORTS / "external_data_log.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    """Build the long panel from the processed challenge panel and the downloads."""
    panel = pd.read_parquet(config.DATA_PROCESSED / "panel.parquet")
    log = []
    long = build_long_panel(panel, log)
    long.to_parquet(config.DATA_PROCESSED / "panel_long.parquet")
    path = write_log(log, long, panel)
    print(f"long panel {long.index.min():%Y-%m} -> {long.index.max():%Y-%m}, {long.shape[1]} series -> data/processed/panel_long.parquet and {path}")


if __name__ == "__main__":
    main()
