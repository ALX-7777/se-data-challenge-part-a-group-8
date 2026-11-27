"""Forecast table at the official origin: every target x horizon x model.

Run with:  python -m src.forecast_table   (after python -m src.data.build_panel)
Writes data/processed/forecast_table.parquet (price levels, some licensed: gitignored),
data/processed/forecast_combination_weights.parquet (weights of every combination at the origin)
and reports/forecast_summary.md (changes in %, no price level).

This table is the interface with the CSV, the BOM scenarios and the quote rules.
It has the same columns as the backtest forecasts (`actual` is empty here) and
comes from the same code (src/backtest/harness.py), so every number we ship has
a backtest track record:
    series, model, horizon, origin, target_month, actual, p10, p50, p90,
    last_known (month of the last observation), last_value, steps
    (months from the last observation to the target month).
The combination rows (src/combination.py) judge each model on its
backtest record, so run python -m src.backtest.harness first.
"""

import pandas as pd  # tables

import config  # origin, horizons, paths
from src import combination  # models combined by their past record
from src.backtest import harness  # same forecasting code as the backtest
from src.backtest import vintage  # what is known at the origin
from src.checks import assert_no_future, to_month_start  # leakage guard
from src.models.registry import MODELS, save_caches  # models to run


def build_forecast_table(panel, bom_components, models=None, long_panel=None):
    """Forecast every target at the official origin with every model. Returns a DataFrame."""
    if models is None:
        models = MODELS
    origin = to_month_start(config.ORIGIN)
    lags = vintage.publication_lags(panel, origin)
    known = vintage.as_known_at(panel, origin, lags)
    assert_no_future(known, origin, "panel known at origin")
    long_known = None
    if long_panel is not None:
        long_known = vintage.as_known_at(long_panel, origin, vintage.publication_lags(long_panel, origin))
        assert_no_future(long_known, origin, "long panel known at origin")
    histories = harness.target_histories(known, origin, bom_components)
    rows = harness.forecast_at(known, origin, histories, models, config.HORIZONS, config.BACKTEST_MIN_TRAIN,
                               long_known=long_known, bom_components=bom_components)
    return harness.sort_forecasts(rows, list(histories), list(models))


def load_record(panel, bom_components):
    """The models' backtest forecasts (the record the combination judges them on), checked against the data."""
    path = config.DATA_PROCESSED / "backtest_forecasts.parquet"
    if not path.exists():
        raise FileNotFoundError("no backtest record: run python -m src.backtest.harness first")
    record = pd.read_parquet(path)
    record = record[~record["model"].isin(combination.DERIVED)]
    harness.check_saved_forecasts(record, panel, bom_components)
    return record


def add_combinations(table, record, lags_by_target):
    """Add the combination rows and the forecast we ship ("final") at the official origin.

    Returns (table, combination weights, which model each final row comes from).
    """
    rows, weights = combination.combine_all(table, record, lags_by_target)
    final, used = combination.final_rows(table)
    series_order = list(dict.fromkeys(table["series"]))
    return harness.sort_forecasts(table.to_dict("records") + rows + final, series_order,
                                  harness.model_order(table)), weights, used


def shipped_lines(table, used):
    """Summary section: the forecast we ship, per series, with the model each horizon comes from."""
    final = table[table["model"] == combination.FINAL]
    if len(final) == 0:
        return []
    lines = [
        f"## What we ship (`{combination.FINAL}`): P10 / P50 / P90, % vs the last observed value",
        "",
        "One model per series, from how its price is formed (`config.FINAL_MODELS`). The P10 / P90 shown are the model's own band; the calibration in src/intervals.py re-sets them on each model's past errors.",
        "",
        "| series | last known | " + " | ".join(f"{h} months" for h in config.HORIZONS) + " | model |",
        "|---|---|" + "---|" * len(config.HORIZONS) + "---|",
    ]
    for series_id, group in final.groupby("series", sort=False):
        cells = []
        for h in config.HORIZONS:
            row = group[group["horizon"] == h]
            cells.append(change_text(row.iloc[0]) if len(row) > 0 else "")
        sources = used[used["series"] == series_id].sort_values("horizon")["used"]
        source_text = sources.iloc[0] if sources.nunique() == 1 else " / ".join(sources)
        lines.append(f"| {series_id} | {group['last_known'].iloc[0]:%Y-%m} | " + " | ".join(cells) + f" | {source_text} |")
    lines.append("")
    return lines


def change_text(row):
    """'-12 / +0 / +11': P10 / P50 / P90 as % change vs the last observed value."""
    parts = []
    for column in ["p10", "p50", "p90"]:
        change = int(round((row[column] / row["last_value"] - 1) * 100))  # int: no "-0"
        parts.append(f"{change:+d}")
    return " / ".join(parts)


def chosen_text(weights, series_id, h):
    """'lightgbm 0.78, pass_through 0.85, ...': models the combination averages, with their skill."""
    rows = weights[(weights["combination"] == "combination") & (weights["series"] == series_id)
                   & (weights["horizon"] == h) & (weights["weight"] > 0)]
    rows = rows.sort_values("skill")
    parts = []
    for _, row in rows.iterrows():
        parts.append(f"{row['model']} {row['skill']:.2f}")
    return ", ".join(parts)


def combination_lines(weights):
    """Summary section: the models the combination averages at the origin, per target and horizon."""
    lines = [
        "## Combination at the origin: models averaged",
        "",
        "Skill = pinball loss vs the random walk on the backtest errors published at the origin (recent errors weigh more; < 1 = better than the random walk). The combination averages the 3 best of the random walk and the models that beat it.",
        "",
        "| series | " + " | ".join(f"{h} months" for h in config.HORIZONS) + " |",
        "|---|" + "---|" * len(config.HORIZONS),
    ]
    for series_id in dict.fromkeys(weights["series"]):
        cells = []
        for h in config.HORIZONS:
            cells.append(chosen_text(weights, series_id, h))
        lines.append(f"| {series_id} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def write_summary(table, weights=None, used=None):
    """Write reports/forecast_summary.md: changes in % only (some levels are licensed)."""
    origin = to_month_start(config.ORIGIN)
    target_months = []
    for h in config.HORIZONS:
        target_months.append(f"{origin + pd.DateOffset(months=h):%Y-%m}")
    lines = [
        f"# Forecast at origin {origin:%Y-%m} (all models)",
        "",
        "Generated by `python -m src.forecast_table`. Do not edit by hand.",
        "",
        "- Each cell: P10 / P50 / P90 as a % change vs the last observed value (no price level: some series are licensed).",
        "- `last known` = month of the last observation. A series published late is forecast more steps ahead (L02: 4, 7 and 10 months).",
        "- Full table with price levels: `data/processed/forecast_table.parquet` (gitignored).",
        "- `combination` averages the models with the best backtest record at the origin; its own backtest is in reports/backtest.md.",
        "",
    ]
    if used is not None:
        lines.extend(shipped_lines(table, used))
    if weights is not None:
        lines.extend(combination_lines(weights))
    lines.extend([
        "## All models",
        "",
        "| series | last known | model | " + " | ".join(target_months) + " |",
        "|---|---|---|" + "---|" * len(target_months),
    ])
    for (series_id, model_name), group in table.groupby(["series", "model"], sort=False):
        cells = []
        for h in config.HORIZONS:
            cells.append(change_text(group[group["horizon"] == h].iloc[0]))
        last_known = group["last_known"].iloc[0]
        lines.append(f"| {series_id} | {last_known:%Y-%m} | {model_name} | " + " | ".join(cells) + " |")
    lines.append("")
    path = config.REPORTS / "forecast_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    """Build the forecast table at the official origin, add the combination and write its summary."""
    panel = pd.read_parquet(config.DATA_PROCESSED / "panel.parquet")
    assert_no_future(panel, config.ORIGIN, "panel")
    bom_components = harness.load_bom_components()
    harness.check_bom_matches_panel_build(panel, bom_components)
    record = load_record(panel, bom_components)
    table = build_forecast_table(panel, bom_components, long_panel=harness.load_long_panel())
    save_caches()
    lags_by_target = combination.target_lags(vintage.publication_lags(panel), harness.material_ids(), bom_components)
    table, weights, used = add_combinations(table, record, lags_by_target)
    table.to_parquet(config.DATA_PROCESSED / "forecast_table.parquet")
    weights.to_parquet(config.DATA_PROCESSED / "forecast_combination_weights.parquet")
    path = write_summary(table, weights, used)
    print(f"{len(table)} forecasts at origin {config.ORIGIN} -> data/processed/forecast_table.parquet and {path}")


if __name__ == "__main__":
    main()
