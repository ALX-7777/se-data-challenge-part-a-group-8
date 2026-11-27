"""Combine the models, each one judged on its past record at the origin.

The backtest (src/backtest/harness.py) and the official forecast
(src/forecast_table.py) run this same code, so the combination we ship has a
backtest track record like any single model.

At an origin T, for one target and one horizon:
  1. Past record = the earlier forecasts of this target and horizon whose real
     value was already published at T: target month <= T minus the publication
     lag (CRU stainless: one month; a BOM index waits for its latest price).
  2. Skill of a model = its pinball loss divided by the random walk's on the
     same past forecasts, recent errors weighing more (half-life 24 months).
     A model needs at least 24 past errors before it can enter.
  3. Candidates = the random walk + every model that beat it (skill < 1).
  4. The combination averages the 3 candidates with the best skill, with equal
     weights, quantile by quantile on the log scale. While no model has beaten
     the random walk, the combination is the random walk.

These rules and their settings (config.COMBINATION_*) were fixed before looking
at the results: nothing is tuned on the backtest. Two variants are reported for
comparison only: the plain average of every model (no record used), and the
single model with the best record so far (selection instead of combination).
"""

import numpy as np  # arrays, logs
import pandas as pd  # tables

import config  # combination settings, quantiles

# name -> settings that differ from config.COMBINATION_* (None = use config)
COMBINATIONS = {
    "combination": {},
    "combo_best_past": {"top_k": 1},
    "combo_equal_all": {"use_record": False},
}
DESCRIPTIONS = {
    "combination": "Average of the 3 best of {random walk + models that beat it so far}, judged on errors known at the origin.",
    "combo_best_past": "Variant, for comparison only: the single model with the best record so far.",
    "combo_equal_all": "Variant, for comparison only: plain average of every model, no record used.",
}
ROW_KEYS = ["series", "horizon", "origin", "target_month", "actual", "last_known", "last_value", "steps"]

# What we ship (config.FINAL_MODELS): one model per series and horizon, the random walk where it abstains.
FINAL = "final"
DESCRIPTIONS[FINAL] = ("What we ship: per series, the model that follows from how its price is formed "
                       "(config.FINAL_MODELS); the random walk where that model abstains.")
DERIVED = list(COMBINATIONS) + [FINAL]  # rows built from other models' rows, never inputs to them


def target_lags(lags, series_ids, bom_components=None):
    """{target: months between an origin and the last month whose real value is published at it}.

    A material waits for its own publication lag. A BOM index waits for the
    latest of its material prices, since it is scored on fully priced months only.
    """
    result = {}
    for series_id in series_ids:
        result[series_id] = lags.get(series_id, 0)
    if bom_components is not None:
        for product_id in bom_components:
            lag = 0
            for component in bom_components[product_id]:
                if component["kind"] == "priced":
                    lag = max(lag, lags.get(component["level_series"], 0))
            result[product_id] = lag
    return result


def month_number(timestamps):
    """Month count since year 0, so that a difference is a number of months."""
    index = pd.DatetimeIndex(timestamps)
    return np.asarray(index.year * 12 + index.month - 1)


def pinball(rows):
    """Mean pinball loss over P10 / P50 / P90 of each row, on the price scale (as src/backtest/metrics.py)."""
    total = np.zeros(len(rows))
    for q, column in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
        error = rows["actual"].to_numpy() - rows[column].to_numpy()
        total = total + np.maximum(q * error, (q - 1.0) * error)
    return total / 3.0


def past_skill(record_group, anchor, lag, horizon, half_life):
    """Prepare the past record of one target and horizon. Returns a function origin -> {model: (skill, n)}.

    record_group: scored model rows of this target and horizon (backtest rows, with actuals).
    """
    losses = record_group.assign(loss=pinball(record_group)).pivot(index="origin", columns="model", values="loss")
    if anchor not in losses.columns:
        return lambda origin: {}
    target_numbers = month_number(losses.index) + horizon
    anchor_losses = losses[anchor].to_numpy()
    model_losses = {}
    for model_name in losses.columns:
        model_losses[model_name] = losses[model_name].to_numpy()

    def skill_at(origin):
        """{model: (skill vs the anchor, number of past errors)} using errors published at `origin` only."""
        origin_number = month_number([origin])[0]
        published = target_numbers <= origin_number - lag  # the real value was out at the origin
        decay = 0.5 ** ((origin_number - target_numbers) / half_life)
        result = {}
        for model_name in model_losses:
            both = published & ~np.isnan(model_losses[model_name]) & ~np.isnan(anchor_losses)
            n = int(both.sum())
            if model_name == anchor:
                result[model_name] = (1.0, n)
                continue
            if n == 0:
                result[model_name] = (np.nan, 0)
                continue
            model_total = float(np.sum(decay[both] * model_losses[model_name][both]))
            anchor_total = float(np.sum(decay[both] * anchor_losses[both]))
            if anchor_total > 0:
                skill = model_total / anchor_total
            elif model_total == 0:
                skill = 1.0  # both perfect: a tie, not a win
            else:
                skill = np.inf
            result[model_name] = (skill, n)
        return result

    return skill_at


def choose(skills, available, model_order, anchor, top_k, min_errors, use_record):
    """Names of the models to average at one origin, best first."""
    if not use_record:
        return list(available)
    candidates = []
    for model_name in available:
        if model_name == anchor:  # always a candidate, even with no record yet
            candidates.append((1.0, model_order.index(model_name), model_name))
            continue
        if model_name not in skills:
            continue
        skill, n = skills[model_name]
        if n >= min_errors and skill < 1.0:
            candidates.append((skill, model_order.index(model_name), model_name))
    candidates.sort()
    chosen = []
    for _, _, model_name in candidates[:top_k]:
        chosen.append(model_name)
    return chosen


def combine(forecasts, record, lags_by_target, name="combination", top_k=None, min_errors=None,
            half_life=None, use_record=True, anchor=None):
    """Combination rows for every target x horizon x origin in `forecasts`.

    forecasts      model rows to combine (backtest rows, or the forecast table at the official origin)
    record         scored model rows used for the past record (the backtest rows, with actuals)
    lags_by_target {target: publication lag in months}, from target_lags()
    Returns (rows, weights): forecast rows (dicts, same keys as the harness rows) and
    one weight row per origin x model considered (skill, number of past errors, weight).
    """
    if top_k is None:
        top_k = config.COMBINATION_TOP_K
    if min_errors is None:
        min_errors = config.COMBINATION_MIN_ERRORS
    if half_life is None:
        half_life = config.COMBINATION_HALF_LIFE
    if anchor is None:
        anchor = config.COMBINATION_ANCHOR
    forecasts = forecasts[~forecasts["model"].isin(DERIVED)]
    record = record[~record["model"].isin(DERIVED) & record["actual"].notna()]
    model_order = list(dict.fromkeys(list(record["model"]) + list(forecasts["model"])))
    rows = []
    weights = []
    for (series_id, h), group in forecasts.groupby(["series", "horizon"], sort=False):
        record_group = record[(record["series"] == series_id) & (record["horizon"] == h)]
        skill_at = past_skill(record_group, anchor, lags_by_target.get(series_id, 0), h, half_life)
        for origin, at_origin in group.groupby("origin", sort=True):
            at_origin = at_origin.set_index("model")
            values = at_origin[["p10", "p50", "p90"]].to_numpy(dtype=float)
            at_origin = at_origin[(np.isfinite(values) & (values > 0)).all(axis=1)]  # a broken forecast is not averaged
            skills = skill_at(origin) if use_record else {}
            chosen = choose(skills, list(at_origin.index), model_order, anchor, top_k, min_errors, use_record)
            if len(chosen) == 0:
                continue
            reference = at_origin.loc[anchor] if anchor in at_origin.index else at_origin.loc[chosen[0]]
            row = {"model": name}
            for key in ROW_KEYS:
                row[key] = reference[key]
            for column in ["p10", "p50", "p90"]:
                row[column] = float(np.exp(np.mean(np.log(at_origin.loc[chosen, column].to_numpy(dtype=float)))))
            rows.append(row)
            for model_name in at_origin.index:
                skill, n = skills.get(model_name, (np.nan, 0))
                weights.append({
                    "series": series_id, "horizon": h, "origin": origin, "combination": name, "model": model_name,
                    "skill": skill, "n_errors": n, "weight": 1.0 / len(chosen) if model_name in chosen else 0.0,
                })
    return rows, weights


def combine_all(forecasts, record, lags_by_target):
    """Rows and weights of the main combination and its two comparison variants."""
    rows = []
    weights = []
    for name in COMBINATIONS:
        new_rows, new_weights = combine(forecasts, record, lags_by_target, name=name, **COMBINATIONS[name])
        rows.extend(new_rows)
        weights.extend(new_weights)
    return rows, pd.DataFrame(weights)


def final_model(series_id, horizon):
    """Name of the model we ship for one series and horizon (config.FINAL_MODELS)."""
    choice = config.FINAL_MODELS.get(series_id, config.FINAL_MODEL_DEFAULT)
    if isinstance(choice, dict):
        choice = choice.get(horizon, config.FINAL_MODEL_DEFAULT)
    return choice


def final_rows(forecasts):
    """Rows of the forecast we ship, and which model each one comes from.

    For every series x horizon x origin: the row of the chosen model, or of the
    random walk where the chosen model abstains (the fallback is recorded).
    Returns (rows as dicts named "final", DataFrame series / horizon / origin / chosen / used).
    """
    model_rows = forecasts[~forecasts["model"].isin(DERIVED)]
    rows = []
    used = []
    for (series_id, h), group in model_rows.groupby(["series", "horizon"], sort=False):
        chosen = final_model(series_id, h)
        by_model = {}
        for model_name, rows_of_model in group.groupby("model"):
            by_model[model_name] = rows_of_model.set_index("origin")
        for origin in sorted(group["origin"].unique()):
            source = chosen
            if source not in by_model or origin not in by_model[source].index:
                source = config.FINAL_MODEL_DEFAULT
            if source not in by_model or origin not in by_model[source].index:
                continue
            row = by_model[source].loc[origin].to_dict()
            row["origin"] = origin
            row["model"] = FINAL
            rows.append(row)
            used.append({"series": series_id, "horizon": h, "origin": origin, "chosen": chosen, "used": source})
    return rows, pd.DataFrame(used, columns=["series", "horizon", "origin", "chosen", "used"])
