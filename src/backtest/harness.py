"""Rolling-origin, expanding-window backtest that replays publication delays.

Run with:  python -m src.backtest.harness   (after python -m src.data.build_panel)
       or  python -m src.backtest.harness --reuse   (skip the models, reuse their
           saved forecasts: rebuilds the combination and the report in seconds)
Writes reports/backtest.md, data/processed/backtest_forecasts.parquet and
data/processed/combination_weights.parquet.

At every origin T (one per month), the panel is cut to what was known at T
(src/backtest/vintage.py): nothing after T, and a series published late stops
earlier (CRU stainless one month before T). Each model forecasts T+3, T+6 and
T+9 from that view only. The combination (src/combination.py) is then
built at every origin from the errors known at T. The official forecast
(src/forecast_table.py) runs the same code at the official origin, so the
backtest scores exactly what we ship.
"""

import sys  # command-line flag --reuse

import numpy as np  # log / exp
import pandas as pd  # time series

import config  # targets, horizons, minimum training length
from src import bom  # BOM cost index, recomputed from what was known at each origin
from src import combination  # models combined by their past record
from src.backtest import metrics  # scores
from src.backtest import vintage  # what was known at each origin
from src.checks import assert_no_future, assert_published, real_time_view, to_month_start  # leakage guards
from src.data import load_bom  # BOM components (masses and price series)
from src.models.context import ForecastContext  # what a model receives
from src.models.registry import MODELS, save_caches  # models to run

FORECAST_COLUMNS = [
    "series", "model", "horizon", "origin", "target_month", "actual", "p10", "p50", "p90",
    "last_known", "last_value", "steps",
]


# 0. Helpers used by src/forecast.py ----------------------------
# src/forecast.py and its tests import them.
BOM_TARGETS = {
    "RM6_NE_IQI_433520": f"RM6_NE_IQI_433520|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}",
    "RM_AIRSET_IIQ_24KV_IEC": f"RM_AIRSET_IIQ_24KV_IEC|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}",
}


def model_context(panel, origin, label):
    """Context panel a model may see at `origin`: cut at the origin and, if
    config.APPLY_PUBLICATION_LAG, with unpublished months of lagged series masked."""
    if config.APPLY_PUBLICATION_LAG:
        context = real_time_view(panel, origin, config.PUBLICATION_LAG_MONTHS)
        assert_published(context, origin, config.PUBLICATION_LAG_MONTHS, label)
    else:
        context = panel.loc[:origin]
    assert_no_future(context, origin, label)
    return context


def backtest_series(series, series_id, models, horizons, min_train, context_panel=None):
    """Backtest every model on one series and return a list of forecast rows.

    For each origin month T (from min_train observations onwards) and each
    horizon h, a model sees only the observations dated <= T and forecasts T+h.
    If `context_panel` is given, models also receive it as published at T
    (cut at T, lagged series masked: see model_context).
    """
    series = series.dropna()
    log_series = np.log(series)
    rows = []
    for h in horizons:
        for position in range(min_train - 1, len(series) - h):
            origin = log_series.index[position]
            target_month = origin + pd.DateOffset(months=h)
            if target_month not in series.index:
                continue
            train = log_series.loc[:origin]
            assert_no_future(train, origin, f"{series_id} training window")
            actual = float(series.loc[target_month])
            context = None
            if context_panel is not None:
                context = model_context(context_panel, origin, f"{series_id} context")
            for model_name in models:
                forecast_log = models[model_name](train, h, origin, context)
                forecast = {}
                for q in forecast_log:
                    forecast[q] = float(np.exp(forecast_log[q]))
                # enforce p10 <= p50 <= p90
                ordered = sorted([forecast[0.1], forecast[0.5], forecast[0.9]])
                rows.append({
                    "series": series_id, "model": model_name, "horizon": h,
                    "origin": origin, "target_month": target_month, "actual": actual,
                    "p10": ordered[0], "p50": ordered[1], "p90": ordered[2],
                })
    return rows


# 1. Targets as known at an origin ----------------------------------------------------
def material_ids():
    """Material targets and extra series, in report order."""
    return list(config.MATERIAL_TARGETS) + config.EXTRA_BACKTEST_SERIES


def load_bom_components():
    """{product_id: components} for the main BOM version (read from data/raw)."""
    log = []
    return load_bom.build_components(config.BOM_VERSION, log)


def target_histories(known, origin, bom_components=None, series_ids=None):
    """Return {target id: price levels known at the origin}, observed months only.

    Materials come straight from the known panel. BOM indices are recomputed
    from the known panel, so the stainless price carried forward at the edge is
    the one known at the origin, and the unpriced (flat) mass is valued at the
    origin's prices (config.COST_BASE_MONTH, src/bom.py). They start at the end of
    the base year: the display base (base-year average) needs the whole year.
    """
    if series_ids is None:
        series_ids = material_ids()
    histories = {}
    for series_id in series_ids:
        histories[series_id] = known[series_id].dropna()
    bom_first_origin = pd.Timestamp(f"{config.INDEX_BASE_YEAR}-12-01")
    if bom_components is not None and origin >= bom_first_origin:
        for product_id in bom_components:
            index, _ = bom.bom_index(known, bom_components[product_id], method=config.FLAT_COST_METHOD)
            histories[product_id] = index.dropna()
    return histories


def last_month_fully_priced(panel, components):
    """Last month where every priced component of a BOM has a published price."""
    last_months = []
    for component in components:
        if component["kind"] == "priced":
            last_months.append(panel[component["level_series"]].last_valid_index())
    return min(last_months)


def bom_actuals_as_at(panel, known, components):
    """Real values of a cost index on the same basis as its history at one origin.

    The history at an origin values the unpriced (flat) mass at that origin's prices
    (config.COST_BASE_MONTH, src/bom.py: the last month known). A later month's real
    value must keep that same flat amount and use the final material prices, so that
    a forecast and its outcome measure the same basket. Months not fully priced are dropped.
    """
    known_costs = bom.material_costs(known, components)
    final_costs = bom.material_costs(panel, components).loc[:last_month_fully_priced(panel, components)]
    known_total = known_costs.sum(axis=1)
    final_total = final_costs.sum(axis=1)
    if config.FLAT_COST_METHOD == "flat":
        flat = bom.flat_cost(known_costs, components, config.COST_BASE_MONTH)
        known_total = known_total + flat
        final_total = final_total + flat
    base = known_total[known_total.index.year == config.INDEX_BASE_YEAR].mean()  # same display base as the history
    return final_total / base * 100.0


# 2. Forecasts at one origin --------------------------------------------------------------
def forecast_at(known, origin, histories, models, horizons, min_train, actuals=None, long_known=None,
                bom_components=None):
    """Run every model on every target at one origin. Returns a list of forecast rows.

    `actuals` ({target id: full price series}) is given by the backtest only:
    a forecast is kept when its target month has a real value to score against.
    `long_known` is the long-history panel as known at the origin (or None).
    `bom_components` ({product id: components}) lets a model see what a cost index is made of.
    """
    rows = []
    cache = {}  # shared by every series and horizon at this origin only (e.g. one global model per origin)
    for series_id in histories:
        levels = histories[series_id]
        if len(levels) < min_train:
            continue
        history = np.log(levels)
        assert_no_future(history, origin, f"{series_id} history")
        components = None
        if bom_components is not None:
            components = bom_components.get(series_id)
        for h in horizons:
            context = ForecastContext(series_id=series_id, origin=origin, horizon=h, history=history,
                                      known=known, long_known=long_known, cache=cache, components=components)
            actual = np.nan
            if actuals is not None:
                actual = actuals[series_id].get(context.target_month, np.nan)
                if pd.isna(actual):
                    continue
            for model_name in models:
                forecast_log = models[model_name](context)
                if forecast_log is None:
                    continue  # the model does not apply here
                values = []
                for q in config.QUANTILES:
                    values.append(float(np.exp(forecast_log[q])))
                ordered = sorted(values)  # enforce p10 <= p50 <= p90
                rows.append({
                    "series": series_id, "model": model_name, "horizon": h,
                    "origin": origin, "target_month": context.target_month, "actual": float(actual),
                    "p10": ordered[0], "p50": ordered[1], "p90": ordered[2],
                    "last_known": levels.index[-1], "last_value": float(levels.iloc[-1]), "steps": context.steps,
                })
    return rows


def sort_forecasts(rows, series_order, model_order):
    """DataFrame of forecast rows sorted by series, horizon, origin and model."""
    forecasts = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
    series_rank = {}
    for rank, series_id in enumerate(series_order):
        series_rank[series_id] = rank
    model_rank = {}
    for rank, model_name in enumerate(model_order):
        model_rank[model_name] = rank
    forecasts["series_rank"] = forecasts["series"].map(series_rank)
    forecasts["model_rank"] = forecasts["model"].map(model_rank)
    forecasts = forecasts.sort_values(["series_rank", "horizon", "origin", "model_rank"])
    return forecasts.drop(columns=["series_rank", "model_rank"]).reset_index(drop=True)


# 3. Backtest ---------------------------------------------------------------------------------
def run_backtest(panel, bom_components=None, models=None, horizons=None, min_train=None,
                 series_ids=None, official_origin=None, long_panel=None):
    """Backtest every model on every target, one origin per month. Returns a DataFrame.

    Origins run from the first month with `min_train` months of history in the
    challenge panel to the official origin minus the shortest horizon (the long
    panel gives models more history to learn from, not more origins).
    Publication lags are measured once at the official origin and replayed at
    every origin, on both panels.
    """
    if models is None:
        models = MODELS
    if horizons is None:
        horizons = config.HORIZONS
    if min_train is None:
        min_train = config.BACKTEST_MIN_TRAIN
    if series_ids is None:
        series_ids = material_ids()
    if official_origin is None:
        official_origin = config.ORIGIN
    official_origin = to_month_start(official_origin)

    lags = vintage.publication_lags(panel, official_origin)
    actuals = target_histories(panel, official_origin, bom_components, series_ids)
    if bom_components is not None:
        for product_id in bom_components:
            if product_id in actuals:  # BOM indices exist only from the end of the base year
                # score a BOM index only on months where every material price is published (no carry-forward)
                actuals[product_id] = actuals[product_id].loc[:last_month_fully_priced(panel, bom_components[product_id])]
    first_origin = panel.index.min() + pd.DateOffset(months=min_train - 1)
    last_origin = official_origin - pd.DateOffset(months=min(horizons))

    long_lags = None
    if long_panel is not None:
        long_lags = vintage.publication_lags(long_panel, official_origin)

    rows = []
    for origin in pd.date_range(first_origin, last_origin, freq="MS"):
        known = vintage.as_known_at(panel, origin, lags)
        assert_no_future(known, origin, "panel known at origin")
        long_known = None
        if long_panel is not None:
            long_known = vintage.as_known_at(long_panel, origin, long_lags)
            assert_no_future(long_known, origin, "long panel known at origin")
        histories = target_histories(known, origin, bom_components, series_ids)
        origin_actuals = actuals
        if bom_components is not None:
            origin_actuals = dict(actuals)
            for product_id in bom_components:
                if product_id in histories:  # cost indices: real values on this origin's basis
                    origin_actuals[product_id] = bom_actuals_as_at(panel, known, bom_components[product_id])
        rows.extend(forecast_at(known, origin, histories, models, horizons, min_train, origin_actuals, long_known,
                                bom_components))
    return sort_forecasts(rows, list(actuals), list(models))


def with_combinations(forecasts, lags_by_target):
    """Add the combination rows and the shipped forecast ("final") to the models' backtest forecasts.

    Returns (forecasts, combination weights, which model each final row comes from).
    """
    model_rows = forecasts[~forecasts["model"].isin(combination.DERIVED)]
    rows, weights = combination.combine_all(model_rows, model_rows, lags_by_target)
    final, used = combination.final_rows(model_rows)
    series_order = list(dict.fromkeys(model_rows["series"]))
    all_rows = model_rows.to_dict("records") + rows + final
    return sort_forecasts(all_rows, series_order, model_order(model_rows)), weights, used


def model_order(forecasts):
    """Registered models first (registry order), then any other model, then the combinations and "final"."""
    present = set(forecasts["model"])
    order = []
    for model_name in MODELS:
        if model_name in present:
            order.append(model_name)
    for model_name in dict.fromkeys(forecasts["model"]):
        if model_name not in order and model_name not in combination.DERIVED:
            order.append(model_name)
    return order + combination.DERIVED


def final_lines(used):
    """Report section: what we ship, per series and horizon, and how often it fell back to the random walk."""
    if used is None or len(used) == 0:
        return []
    lines = [
        f"## What we ship (`{combination.FINAL}`)",
        "",
        "One model per series, from how its price is formed (`config.FINAL_MODELS`): traded prices start from where the month ended, cost indices are baskets of those prices, price indices follow their market, stainless follows nickel for 3 months. The random walk where the chosen model abstains (share of origins in brackets). The `final` rows in the tables above score this rule as a whole.",
        "",
        "| series | " + " | ".join(f"{h} months" for h in config.HORIZONS) + " |",
        "|---|" + "---|" * len(config.HORIZONS),
    ]
    for series_id in dict.fromkeys(used["series"]):
        cells = []
        for h in config.HORIZONS:
            rows = used[(used["series"] == series_id) & (used["horizon"] == h)]
            if len(rows) == 0:
                cells.append("")
                continue
            fallback = (rows["used"] != rows["chosen"]).mean() * 100
            cells.append(f"{rows['chosen'].iloc[0]}" + (f" ({fallback:.0f} % random walk)" if fallback > 0 else ""))
        lines.append(f"| {series_id} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def check_saved_forecasts(forecasts, panel, bom_components, allow_changed=False):
    """Fail if saved backtest forecasts miss a registered model or were scored on other data.

    With allow_changed, the targets whose real values differ from the current data
    (e.g. a cost index after a BOM change) are returned instead of raising.
    """
    changed = []
    missing = []
    for model_name in MODELS:
        if model_name not in set(forecasts["model"]):
            missing.append(model_name)
    if len(missing) > 0:
        raise ValueError(f"the saved backtest has no rows for {missing}: rerun python -m src.backtest.harness")
    actuals = target_histories(panel, to_month_start(config.ORIGIN), bom_components)
    lags = vintage.publication_lags(panel, to_month_start(config.ORIGIN))
    for series_id, rows in forecasts.groupby("series", sort=False):
        if series_id not in actuals:
            raise ValueError(f"the saved backtest has a target {series_id} that the current data does not: rerun")
        if bom_components is not None and series_id in bom_components:
            current = np.full(len(rows), np.nan)  # cost indices: real values depend on the origin's basis
            for origin, positions in rows.groupby("origin").indices.items():
                known = vintage.as_known_at(panel, origin, lags)
                values = bom_actuals_as_at(panel, known, bom_components[series_id])
                current[positions] = values.reindex(rows["target_month"].iloc[positions]).to_numpy(dtype=float)
        else:
            current = actuals[series_id].reindex(rows["target_month"]).to_numpy(dtype=float)
        if not np.allclose(current, rows["actual"].to_numpy(dtype=float)):
            if allow_changed:
                changed.append(series_id)
                continue
            raise ValueError(f"the saved actuals of {series_id} differ from the current data: rerun python -m src.backtest.harness")
    return changed


def load_long_panel():
    """The long-history panel if it was built (python -m src.data.build_long_panel), else None."""
    path = config.DATA_PROCESSED / "panel_long.parquet"
    if not path.exists():
        print("No long panel (run python -m src.data.build_long_panel): models needing it will abstain.")
        return None
    return pd.read_parquet(path)


# 4. Scores and report -------------------------------------------------------------------
def row_scores(rows):
    """Per-forecast scores of a block of forecast rows."""
    scores = []
    for _, row in rows.iterrows():
        scores.append(metrics.score_one(row["actual"], {0.1: row["p10"], 0.5: row["p50"], 0.9: row["p90"]}))
    return scores


def score_table(forecasts, reference_model="random_walk"):
    """Aggregate forecast rows into one metrics row per series x horizon x model.

    Each model is compared with the reference (the random walk by default) on the
    same origins: a model may abstain on some origins (e.g. around a missing
    month), and a series without the reference model is skipped.
    """
    rows = []
    for (series_id, h), group in forecasts.groupby(["series", "horizon"], sort=False):
        reference = group[group["model"] == reference_model].set_index("origin")
        if len(reference) == 0:
            continue
        for model_name, model_rows in group.groupby("model", sort=False):
            model_rows = model_rows[model_rows["origin"].isin(reference.index)]
            if len(model_rows) == 0:
                continue
            same_origins = reference.loc[model_rows["origin"]]
            summary = metrics.summarise(row_scores(model_rows), row_scores(same_origins))
            summary.update({"series": series_id, "horizon": h, "model": model_name})
            rows.append(summary)
    columns = ["series", "horizon", "model", "n", "mape_pct", "rel_mae_rw", "pinball_rel_rw", "coverage_pct"]
    return pd.DataFrame(rows)[columns]


def series_group(series_id):
    """Report group of a target: price indices, market prices, extra series or BOM indices."""
    if series_id in config.PRICE_INDEX_TARGETS:
        return "price indices"
    if series_id in config.MATERIAL_TARGETS:
        return "market prices"
    if series_id in config.EXTRA_BACKTEST_SERIES:
        return "extra (epoxy)"
    return "BOM indices"


def describe_lags(lags):
    """'L02 1, E20 2, ...' for the series published late (lag > 0)."""
    parts = []
    for series_id in lags:
        if lags[series_id] > 0:
            parts.append(f"{series_id} {lags[series_id]}")
    if len(parts) == 0:
        return "none"
    return ", ".join(parts)


def describe_late_starts(forecasts):
    """'L02 from 2019-11, ...' for the targets whose first origin is later than the others."""
    first_origins = forecasts.groupby("series", sort=False)["origin"].min()
    earliest = first_origins.min()
    parts = []
    for series_id in first_origins.index:
        if first_origins[series_id] > earliest:
            parts.append(f"{series_id} from {first_origins[series_id]:%Y-%m}")
    if len(parts) == 0:
        return "same for every series"
    return ", ".join(parts)


def first_line(text):
    """First line of a docstring (empty string if there is none)."""
    if text is None:
        return ""
    return text.strip().splitlines()[0]


PERIODS = [("2020", 2020, 2020), ("2021-22", 2021, 2022), ("2023-24", 2023, 2024), ("2025-26", 2025, 2026)]
RECENT_START = pd.Timestamp("2025-01-01")  # after the release of the foundation model (Nov 2024)


def coverage_by_period_lines(forecasts, groups, model_names):
    """Report section: share of real values inside P10-P90, by target period (all horizons pooled)."""
    lines = [
        "## Interval coverage by target period (share of real values inside P10-P90, all horizons; target 80%)",
        "",
        "| group | model | " + " | ".join(label for label, _, _ in PERIODS) + " | all |",
        "|---|---|" + "---|" * (len(PERIODS) + 1),
    ]
    inside = (forecasts["p10"] <= forecasts["actual"]) & (forecasts["actual"] <= forecasts["p90"])
    year = forecasts["target_month"].dt.year
    group_of_row = forecasts["series"].map(series_group)
    for group_name in groups:
        for model_name in model_names:
            selected = (group_of_row == group_name) & (forecasts["model"] == model_name)
            if selected.sum() == 0:
                continue
            cells = []
            for _, first_year, last_year in PERIODS:
                in_period = selected & (year >= first_year) & (year <= last_year)
                cells.append(f"{inside[in_period].mean() * 100:.0f}" if in_period.sum() > 0 else "")
            lines.append(f"| {group_name} | {model_name} | " + " | ".join(cells) + f" | {inside[selected].mean() * 100:.0f} |")
    lines.append("")
    return lines


def recent_window_lines(forecasts, groups, model_names):
    """Report section: scores on target months from RECENT_START only, vs the random walk on the same forecasts."""
    recent = forecasts[forecasts["target_month"] >= RECENT_START]
    if len(recent) == 0:
        return []
    scores = score_table(recent)
    lines = [
        f"## Recent window: target months from {RECENT_START:%Y-%m} (after the foundation model's release)",
        "",
        "| horizon | group | model | series | median rel_MAE_rw | median pinball_rel_rw | median coverage % |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in config.HORIZONS:
        for group_name in groups:
            for model_name in model_names:
                subset = scores[(scores["horizon"] == h) & (scores["model"] == model_name)]
                subset = subset[subset["series"].map(series_group) == group_name]
                if len(subset) == 0 or model_name == "random_walk":
                    continue
                lines.append(f"| {h} | {group_name} | {model_name} | {len(subset)} | {subset['rel_mae_rw'].median():.3f} | {subset['pinball_rel_rw'].median():.3f} | {subset['coverage_pct'].median():.0f} |")
    lines.append("")
    return lines


def combination_lines(weights, groups):
    """Report section: how often each model is one of those the combination averages."""
    main_rows = weights[weights["combination"] == "combination"]
    if len(main_rows) == 0:
        return []
    model_names = list(dict.fromkeys(main_rows["model"]))
    lines = [
        "## Combination: how often each model is in the average",
        "",
        f"Share of forecasts (series x origin) where the model is one of those averaged, in %. The combination averages the {config.COMBINATION_TOP_K} best of the random walk and the models that beat it so far (pinball loss vs the random walk on errors published at the origin, half-life {config.COMBINATION_HALF_LIFE} months, at least {config.COMBINATION_MIN_ERRORS} past errors). 'random walk only' = no model qualified (yet).",
        "",
        "| horizon | group | " + " | ".join(model_names) + " | random walk only |",
        "|---|---|" + "---|" * (len(model_names) + 1),
    ]
    for h in config.HORIZONS:
        for group_name in groups:
            cells = main_rows[(main_rows["horizon"] == h) & (main_rows["series"].map(series_group) == group_name)]
            if len(cells) == 0:
                continue
            used = cells[cells["weight"] > 0]
            n_cells = len(cells[["series", "origin"]].drop_duplicates())
            parts = []
            for model_name in model_names:
                parts.append(f"{100 * int((used['model'] == model_name).sum()) / n_cells:.0f}")
            alone = 0
            for _, chosen in used.groupby(["series", "origin"])["model"]:
                if list(chosen) == [config.COMBINATION_ANCHOR]:
                    alone = alone + 1
            parts.append(f"{100 * alone / n_cells:.0f}")
            lines.append(f"| {h} | {group_name} | " + " | ".join(parts) + " |")
    lines.append("")
    return lines


MONTH_END_BENCHMARK = "rw_month_end"  # second benchmark: the random walk from where the month ended


def month_end_benchmark_lines(forecasts, groups, model_names):
    """Report section: every model vs the month-end random walk, on the series and origins where it exists."""
    scores = score_table(forecasts, reference_model=MONTH_END_BENCHMARK)
    if len(scores) == 0:
        return []
    lines = [
        f"## Second benchmark: the random walk from where the month ended (`{MONTH_END_BENCHMARK}`)",
        "",
        "Our metal, coil and cost-index series are monthly averages: the naive forecast that starts from the last price of the month, not from the month's average, is harder to beat. Same columns as above, but each model is compared with that benchmark, on the series where it exists (metals with public daily prices, CRU coil, cost indices).",
        "",
        "| horizon | group | model | series | median rel_MAE vs month-end | median pinball vs month-end | series beating it on MAE |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in config.HORIZONS:
        for group_name in groups:
            for model_name in model_names:
                subset = scores[(scores["horizon"] == h) & (scores["model"] == model_name)]
                subset = subset[subset["series"].map(series_group) == group_name]
                if len(subset) == 0 or model_name == MONTH_END_BENCHMARK:
                    continue
                wins = int((subset["rel_mae_rw"] < 0.999).sum())
                lines.append(f"| {h} | {group_name} | {model_name} | {len(subset)} | {subset['rel_mae_rw'].median():.3f} | {subset['pinball_rel_rw'].median():.3f} | {wins}/{len(subset)} |")
    lines.append("")
    return lines


def model_description(model_name, models):
    """First line of a model's docstring, or the description of a combination."""
    if model_name in models:
        return first_line(models[model_name].__doc__)
    return combination.DESCRIPTIONS.get(model_name, "")


def write_report(scores, forecasts, lags, models=None, weights=None, used=None):
    """Write reports/backtest.md."""
    if models is None:
        models = MODELS
    model_names = list(forecasts["model"].unique())
    lines = [
        "# Backtest",
        "",
        "Generated by `python -m src.backtest.harness`. Do not edit by hand.",
        "",
        f"- Rolling origin (one per month), expanding window, at least {config.BACKTEST_MIN_TRAIN} months of history. Origins: {forecasts['origin'].min():%Y-%m} -> {forecasts['origin'].max():%Y-%m} ({describe_late_starts(forecasts)}).",
        f"- Each origin sees the data **as known at that date**: nothing after the origin, and a series published late stops earlier. Publication lags in months, measured at the official origin {to_month_start(config.ORIGIN):%Y-%m}: {describe_lags(lags)}. A series published late is therefore forecast h + lag months past its last observation (L02: 4, 7 and 10 months), exactly as in the official forecast. Revisions are not replayed (no archive of past releases).",
        f"- BOM indices use the main setting (BOM {config.BOM_VERSION}, unpriced mass '{config.FLAT_COST_METHOD}') and are recomputed at each origin from the prices known then; they are scored only on months where every material price is published. The unpriced (flat) mass is valued at each origin's prices (`config.COST_BASE_MONTH`), and each forecast is scored against real values on that same basis. Their first origin is {config.INDEX_BASE_YEAR}-12 (the display base is the {config.INDEX_BASE_YEAR} average).",
        "- Intervals: P10-P90 should contain the real value 80% of the time (coverage).",
        "- rel_MAE_rw = MAE / MAE of the random walk on the same origins (< 1 beats the random walk; like MASE, but scaled by the random walk's out-of-sample error). pinball_rel_rw = mean pinball loss (q = 0.1, 0.5, 0.9) relative to the random walk.",
        "- `combination`: built at every origin from the models' forecasts and the errors already published then (src/combination.py), so it is scored like any model. Its rules were fixed before the results; `combo_best_past` and `combo_equal_all` are shown for comparison only.",
        "- `final` = what we ship: one model per series by how its price is formed (section below), scored as a whole.",
        "",
        "Models:",
        "",
    ]
    for model_name in model_names:
        lines.append(f"- `{model_name}`: {model_description(model_name, models)}")
    lines.extend([
        "",
        "## Summary per horizon and group of series (median over the series where the model applies)",
        "",
        "| horizon | group | model | series | median MAPE % | median rel_MAE_rw | median pinball_rel_rw | median coverage % | series beating RW on MAE | on pinball |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    groups = []
    for series_id in scores["series"].unique():
        if series_group(series_id) not in groups:
            groups.append(series_group(series_id))
    for h in config.HORIZONS:
        for group_name in groups:
            for model_name in model_names:
                subset = scores[(scores["horizon"] == h) & (scores["model"] == model_name)]
                subset = subset[subset["series"].map(series_group) == group_name]
                if len(subset) == 0:
                    continue
                if model_name == "random_walk":
                    wins_text = "reference"
                    pinball_wins_text = "reference"
                else:
                    wins_text = f"{int((subset['rel_mae_rw'] < 0.999).sum())}/{len(subset)}"
                    pinball_wins_text = f"{int((subset['pinball_rel_rw'] < 0.999).sum())}/{len(subset)}"
                lines.append(f"| {h} | {group_name} | {model_name} | {len(subset)} | {subset['mape_pct'].median():.1f} | {subset['rel_mae_rw'].median():.3f} | {subset['pinball_rel_rw'].median():.3f} | {subset['coverage_pct'].median():.0f} | {wins_text} | {pinball_wins_text} |")
    lines.append("")
    lines.extend(final_lines(used))
    lines.extend(month_end_benchmark_lines(forecasts, groups, model_names))
    if weights is not None:
        lines.extend(combination_lines(weights, groups))
    lines.extend(coverage_by_period_lines(forecasts, groups, model_names))
    lines.extend(recent_window_lines(forecasts, groups, model_names))

    for h in config.HORIZONS:
        lines.append(f"## Horizon {h} months")
        lines.append("")
        lines.append("| series | model | n | MAPE % | rel_MAE_rw | pinball_rel_rw | coverage % |")
        lines.append("|---|---|---|---|---|---|---|")
        subset = scores[scores["horizon"] == h]
        for _, row in subset.iterrows():
            lines.append(f"| {row['series']} | {row['model']} | {row['n']} | {row['mape_pct']:.1f} | {row['rel_mae_rw']:.3f} | {row['pinball_rel_rw']:.3f} | {row['coverage_pct']:.0f} |")
        lines.append("")
    path = config.REPORTS / "backtest.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# 5. Entry point ---------------------------------------------------------------------------
def check_bom_matches_panel_build(panel, bom_components):
    """Fail if the BOM index recomputed here differs from the one build_panel saved."""
    saved = pd.read_parquet(config.DATA_PROCESSED / "bom_index.parquet")
    for product_id in bom_components:
        recomputed, _ = bom.bom_index(panel, bom_components[product_id], method=config.FLAT_COST_METHOD)
        column = saved[f"{product_id}|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}"].dropna()
        if not np.allclose(recomputed.loc[column.index], column):
            raise ValueError(f"BOM index of {product_id} differs from data/processed/bom_index.parquet: rerun build_panel")


def main():
    """Backtest every registered model, add the combination and write the report.

    With --reuse, the models already in the saved forecasts are not rerun: only
    newly registered models are backtested, and everything is checked against
    the current data and model list.
    """
    panel = pd.read_parquet(config.DATA_PROCESSED / "panel.parquet")
    assert_no_future(panel, config.ORIGIN, "panel")
    bom_components = load_bom_components()
    check_bom_matches_panel_build(panel, bom_components)
    forecasts_path = config.DATA_PROCESSED / "backtest_forecasts.parquet"
    if "--reuse" in sys.argv:
        forecasts = pd.read_parquet(forecasts_path)
        forecasts = forecasts[forecasts["model"].isin(MODELS)]  # drops old combinations and unregistered models
        missing = {}
        for model_name in MODELS:
            if model_name not in set(forecasts["model"]):
                missing[model_name] = MODELS[model_name]
        if len(missing) > 0:
            print(f"--reuse: backtesting only the models with no saved forecasts: {list(missing)}")
            new_rows = run_backtest(panel, bom_components, models=missing, long_panel=load_long_panel())
            forecasts = pd.concat([forecasts, new_rows], ignore_index=True)
        changed = check_saved_forecasts(forecasts, panel, bom_components, allow_changed=True)
        if len(changed) > 0:
            # targets whose real values changed (e.g. a new BOM): every model is backtested again on them
            print(f"--reuse: real values changed for {changed}: backtesting them again with every model")
            materials = [series_id for series_id in changed if series_id not in bom_components]
            products = {product_id: bom_components[product_id] for product_id in changed if product_id in bom_components}
            new_rows = run_backtest(panel, products if products else None, series_ids=materials, long_panel=load_long_panel())
            forecasts = pd.concat([forecasts[~forecasts["series"].isin(changed)], new_rows], ignore_index=True)
            save_caches()
        check_saved_forecasts(forecasts, panel, bom_components)
    else:
        forecasts = run_backtest(panel, bom_components, long_panel=load_long_panel())
        save_caches()
    lags = vintage.publication_lags(panel)
    lags_by_target = combination.target_lags(lags, material_ids(), bom_components)
    forecasts, weights, used = with_combinations(forecasts, lags_by_target)
    forecasts.to_parquet(forecasts_path)
    weights.to_parquet(config.DATA_PROCESSED / "combination_weights.parquet")
    scores = score_table(forecasts)
    path = write_report(scores, forecasts, lags, weights=weights, used=used)
    print(f"{len(forecasts)} forecasts scored -> {path}")


if __name__ == "__main__":
    main()
