"""Official forecasts at the origin: P50 + calibrated P10 / P90.

Steps:
    1. the P50 and its backtest: the shipped models (rows "final"
       of python -m src.backtest.harness and python -m src.forecast_table; config.FINAL_MODELS)
       when config.USE_SHIPPED_FORECASTS, else the model of
       src/model_registry.py
    2. evaluate the interval methods walk-forward on that backtest and choose one per horizon
    3. apply the chosen interval around the official P50
The registry's models (the naive benchmark by default) are still backtested: they feed the
publication-lag checks and the data-assumption sensitivities, so each of those compares a
model with itself.
"""

import numpy as np  # logs and exponentials
import pandas as pd  # tables and dates

import config  # origin, horizons, targets
from src import combination  # what we ship, and when each target's real values are published
from src import intervals  # calibrated price ranges
from src.backtest import vintage  # publication lags of the panel
from src.backtest.harness import BOM_TARGETS, backtest_series, load_bom_components, material_ids, model_context  # rolling-origin loops
from src.checks import assert_no_future, months_between, to_month_start  # leakage guard, month arithmetic
from src.model_registry import model_for  # chosen model per series


def gap_to_origin(series):
    """Months between the last observation of a series and the origin (ragged edge)."""
    origin = to_month_start(config.ORIGIN)
    last = series.dropna().index.max()
    return months_between(last, origin)


def forecast_targets(panel, bom_indices):
    """Return {target id: (level Series, target_type, region)} for everything we forecast."""
    targets = {}
    for series_id in config.SUBMISSION_SERIES:
        targets[series_id] = (panel[series_id].dropna(), "material", config.MATERIAL_TARGETS[series_id])
    for product_id in BOM_TARGETS:
        targets[product_id] = (bom_indices[BOM_TARGETS[product_id]].dropna(), "bom_index", "EU")
    return targets


def lag_of(target_id):
    """Months of the target's own history that are unpublished or provisional at the origin."""
    lag = config.PUBLICATION_LAG_MONTHS.get(target_id, 0)
    provisional = config.PROVISIONAL_MONTHS.get(target_id, 0)
    return max(lag, provisional)


def run_backtests(targets, panel, model_ids=None):
    """Backtest the chosen model of every target at nominal and effective horizons.

    Effective horizon = h + ragged-edge gap. For series with a publication lag,
    h + gap + lag is also run (real-time check and provisional sensitivity).
    `model_ids` optionally maps a target id to the id whose model is used
    (sensitivity variants reuse their product's model).
    """
    rows = []
    for target_id in targets:
        levels = targets[target_id][0]
        model_id = target_id
        if model_ids is not None and target_id in model_ids:
            model_id = model_ids[target_id]
        model_name, model = model_for(model_id)
        gap = gap_to_origin(levels)
        horizons = set(config.HORIZONS)
        for h in config.HORIZONS:
            horizons.add(h + gap)
            if lag_of(target_id) > 0:
                horizons.add(h + gap + lag_of(target_id))
        forecast_rows = backtest_series(levels, target_id, {model_name: model}, sorted(horizons), config.BACKTEST_MIN_TRAIN, panel)
        rows.extend(forecast_rows)
    return pd.DataFrame(rows)


def official_forecasts(targets, panel, backtest, chosen_methods, model_ids=None):
    """Forecast every target from the origin for each horizon, with calibrated bands."""
    origin = to_month_start(config.ORIGIN)
    context = model_context(panel, origin, "forecast context")
    rows = []
    for target_id in targets:
        levels, target_type, region = targets[target_id]
        train_log = np.log(levels.loc[:origin])
        assert_no_future(train_log, origin, target_id)
        model_id = target_id
        if model_ids is not None and target_id in model_ids:
            model_id = model_ids[target_id]
        model_name, model = model_for(model_id)
        gap = gap_to_origin(levels)
        last_value = float(levels.loc[:origin].iloc[-1])
        for h in config.HORIZONS:
            effective_h = h + gap
            forecast_log = model(train_log, effective_h, origin, context)
            p50 = float(np.exp(forecast_log[0.5]))
            method = chosen_methods[h]
            subset = backtest[(backtest["series"] == target_id) & (backtest["horizon"] == effective_h)]
            calibrated = intervals.final_interval(subset, p50, method, origin, levels)
            if calibrated is None:
                ordered = sorted([float(np.exp(forecast_log[0.1])), p50, float(np.exp(forecast_log[0.9]))])
                p10, p50, p90 = ordered
                method = "model"
            else:
                p10, p50, p90 = calibrated
            rows.append({
                "target_id": target_id, "target_type": target_type, "region": region,
                "horizon_m": h, "effective_h": effective_h,
                "target_month": origin + pd.DateOffset(months=h),
                "last_obs_month": levels.loc[:origin].index[-1], "last_value": last_value,
                "p10": p10, "p50": p50, "p90": p90,
                "model_name": model_name, "interval_method": method,
            })
    return pd.DataFrame(rows)


# Shipped forecasts -----------------------------------------------
SHIPPED_COLUMNS = ["series", "model", "horizon", "origin", "target_month", "actual", "p10", "p50", "p90"]


def shipped_lags(panel):
    """{target: months between an origin and the last month whose real value is published then}."""
    lags = vintage.publication_lags(panel, config.ORIGIN)
    return combination.target_lags(lags, material_ids(), load_bom_components())


class ShippedForecastsMissing(Exception):
    """The backtest or the forecast table of what we ship is missing, or was made on other data.

    `python -m src.run` catches it and builds them (one command from a clean start).
    """


def load_shipped(targets, lags_by_target):
    """(backtest rows, official rows) of what we ship, for every target.

    Backtest rows are re-dated at the last month whose real value was published at
    their origin (origin - publication lag), so that the calibration pool of
    src/intervals.py (target month <= origin) only holds errors known at the time.
    """
    backtest_path = config.DATA_PROCESSED / "backtest_forecasts.parquet"
    table_path = config.DATA_PROCESSED / "forecast_table.parquet"
    if not backtest_path.exists() or not table_path.exists():
        raise ShippedForecastsMissing("no shipped forecasts: run python -m src.backtest.harness and python -m src.forecast_table first")
    backtest = pd.read_parquet(backtest_path)
    backtest = backtest[backtest["model"] == combination.FINAL]
    official = pd.read_parquet(table_path)
    official = official[official["model"] == combination.FINAL]
    origin = to_month_start(config.ORIGIN)
    for target_id in targets:
        rows = official[official["series"] == target_id]
        if len(rows) != len(config.HORIZONS) or len(backtest[backtest["series"] == target_id]) == 0:
            raise ShippedForecastsMissing(f"no shipped forecast for {target_id}: rerun the harness and src.forecast_table")
        last_value = float(targets[target_id][0].loc[:origin].iloc[-1])
        if not np.isclose(float(rows["last_value"].iloc[0]), last_value):
            raise ShippedForecastsMissing(f"the shipped forecast of {target_id} was made on other data: rerun the harness and src.forecast_table")
    backtest = backtest[backtest["series"].isin(list(targets))].copy()
    published = []
    for series_id, row_origin in zip(backtest["series"], backtest["origin"]):
        published.append(row_origin - pd.DateOffset(months=lags_by_target.get(series_id, 0)))
    backtest["origin"] = published
    return backtest[SHIPPED_COLUMNS].reset_index(drop=True), official


def shipped_official_forecasts(targets, official, backtest, chosen_methods, lags_by_target):
    """Official rows (same columns as official_forecasts) from the shipped P50 and the chosen interval."""
    origin = to_month_start(config.ORIGIN)
    rows = []
    for target_id in targets:
        levels, target_type, region = targets[target_id]
        calibration_origin = origin - pd.DateOffset(months=lags_by_target.get(target_id, 0))
        for h in config.HORIZONS:
            row = official[(official["series"] == target_id) & (official["horizon"] == h)].iloc[0]
            p50 = float(row["p50"])
            method = chosen_methods[h]
            subset = backtest[(backtest["series"] == target_id) & (backtest["horizon"] == h)]
            calibrated = intervals.final_interval(subset, p50, method, calibration_origin, levels)
            if calibrated is None:
                p10, p50, p90 = sorted([float(row["p10"]), p50, float(row["p90"])])
                method = "model"
            else:
                p10, p50, p90 = calibrated
            rows.append({
                "target_id": target_id, "target_type": target_type, "region": region,
                "horizon_m": h, "effective_h": int(row["steps"]),
                "target_month": origin + pd.DateOffset(months=h),
                "last_obs_month": row["last_known"], "last_value": float(row["last_value"]),
                "p10": p10, "p50": p50, "p90": p90,
                "model_name": combination.final_model(target_id, h), "interval_method": method,
            })
    return pd.DataFrame(rows)


def stress_forecasts(forecasts, levels_by_series):
    """Official rows with the stress band: same P50, P10 / P90 widened to the 2021-22 moves.

    The moves span the forecast's effective horizon (months from the last known value to the target month).
    """
    origin = to_month_start(config.ORIGIN)
    rows = []
    for _, row in forecasts.iterrows():
        levels = levels_by_series[row["target_id"]]
        p10, p50, p90 = intervals.stress_interval(float(row["p10"]), float(row["p50"]), float(row["p90"]),
                                                  levels, int(row["effective_h"]), origin)
        stressed = row.to_dict()
        stressed.update({"p10": p10, "p50": p50, "p90": p90, "interval_method": "stress_2021_22"})
        rows.append(stressed)
    return pd.DataFrame(rows, columns=forecasts.columns)


def build_forecasts(panel, bom_indices):
    """Run the whole forecasting step.

    Returns (forecasts, interval evaluation, chosen methods, stress forecasts, naive, backtest), where
    the stress forecasts widen the official bands to the 2021-22 shock (stress_forecasts), `naive`
    holds the registry model's backtest, chosen methods and forecasts (publication-lag checks and
    data-assumption sensitivities) and `backtest` holds the official P50's backtest rows at the
    nominal horizons, with the model's own band (series, model, horizon, origin, target_month,
    actual, p10, p50, p90; origins re-dated at the last published month).
    """
    targets = forecast_targets(panel, bom_indices)
    levels_by_series = {}
    for target_id in targets:
        levels_by_series[target_id] = targets[target_id][0]
    naive_backtest = run_backtests(targets, panel)
    naive_nominal = naive_backtest[naive_backtest["horizon"].isin(config.HORIZONS)]
    naive_chosen = intervals.choose_methods(intervals.evaluate_methods(naive_nominal, levels_by_series, config.INTERVAL_METHODS))
    naive_forecasts = official_forecasts(targets, panel, naive_backtest, naive_chosen)
    naive = {"backtest": naive_backtest, "chosen": naive_chosen, "forecasts": naive_forecasts}

    if not config.USE_SHIPPED_FORECASTS:
        evaluation = intervals.evaluate_methods(naive_nominal, levels_by_series)
        stress = stress_forecasts(naive_forecasts, levels_by_series)
        return naive_forecasts, evaluation, naive_chosen, stress, naive, naive_nominal

    lags_by_target = shipped_lags(panel)
    backtest, official = load_shipped(targets, lags_by_target)
    nominal = backtest[backtest["horizon"].isin(config.HORIZONS)]
    evaluation = intervals.evaluate_methods(nominal, levels_by_series)
    chosen = intervals.choose_methods(evaluation)
    forecasts = shipped_official_forecasts(targets, official, backtest, chosen, lags_by_target)
    stress = stress_forecasts(forecasts, levels_by_series)
    return forecasts, evaluation, chosen, stress, naive, nominal


# Publication lag and provisional data -----------------------------------------------------
def mape(rows):
    """Mean absolute percentage error of the P50 over backtest rows."""
    errors = (rows["p50"] / rows["actual"] - 1.0).abs()
    return float(errors.mean() * 100)


def real_time_skill(backtest):
    """For lagged series: P50 error at h (data to the origin) vs h + lag (data as published).

    Shows what the forecast would lose if the target's own last months were not yet
    published (or not trusted) at the origin.
    """
    rows = []
    for target_id in backtest["series"].unique():
        lag = lag_of(target_id)
        if lag == 0:
            continue
        subset = backtest[backtest["series"] == target_id]
        for h in config.HORIZONS:
            with_data = subset[subset["horizon"] == h]
            real_time = subset[subset["horizon"] == h + lag]
            if len(with_data) == 0 or len(real_time) == 0:
                continue
            rows.append({"target_id": target_id, "horizon_m": h, "lag_m": lag,
                         "mape_with_last_months_pct": mape(with_data),
                         "mape_as_published_pct": mape(real_time)})
    return pd.DataFrame(rows)


def provisional_sensitivity(panel, bom_indices, backtest, chosen, forecasts):
    """Official P50 / P90 with and without the provisional months (config.PROVISIONAL_MONTHS)."""
    targets = forecast_targets(panel, bom_indices)
    truncated = {}
    for target_id in config.PROVISIONAL_MONTHS:
        if target_id not in targets:
            continue
        levels, target_type, region = targets[target_id]
        n_months = config.PROVISIONAL_MONTHS[target_id]
        truncated[target_id] = (levels.iloc[:-n_months], target_type, region)
    without = official_forecasts(truncated, panel, backtest, chosen)
    rows = []
    for _, row in without.iterrows():
        main = forecasts[(forecasts["target_id"] == row["target_id"]) & (forecasts["horizon_m"] == row["horizon_m"])].iloc[0]
        rows.append({
            "target_id": row["target_id"], "horizon_m": row["horizon_m"],
            "dropped_months": config.PROVISIONAL_MONTHS[row["target_id"]],
            "p50_diff_pct": (row["p50"] / main["p50"] - 1.0) * 100,
            "p90_diff_pct": (row["p90"] / main["p90"] - 1.0) * 100,
        })
    return pd.DataFrame(rows)
