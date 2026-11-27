"""Today's quote rule replayed on history, the raw-material share where it flips, and the hedging lever.

Why: the products' walk-forward backtest only starts with target month 2022-03, after the 2021 surge.
Their cost can be rebuilt much further back: today's BOM priced at the prices of the time
(`bom_costs_<product>.parquet`, from 2016-11). Every past window of h months is then a test case for
today's rule. This is a historical simulation of today's rule, not a forecast; it uses no
month after the origin.

1. window_moves    cost change over every h-month window, labelled by its last month (when the metal is
                   bought); hedged components stop moving once locked (bought forward): at the quote or at signature.
2. replay_rule     how often today's P90 was beaten, the margin lost beyond the quoted price, and how often
                   the cost rose more than the indexation trigger, by period.
3. flip_points     raw-material share of the selling price above which a horizon needs indexation.
4. hedge_rules     the quote rule with the exchange-traded metals hedged, locked at the quote or at signature.
5. metal_content   copper and aluminium per unit, and the units covered by one LME lot.
"""

import numpy as np  # quantiles
import pandas as pd  # tables

import config  # periods, hedge sets, thresholds
from src import quote_rules  # the same rule as the official table


# 1. Windows ------------------------------------------------------------------------------
def period_label(month):
    """Replay period of a month (config.REPLAY_PERIODS), 'other' outside them."""
    for label, first_year, last_year in config.REPLAY_PERIODS:
        if first_year <= month.year <= last_year:
            return label
    return "other"


def window_moves(costs, steps, hedged=(), lock_after=0):
    """Change of the total RM cost over every window of `steps` months, labelled by the window's last month.

    `costs` is a month x component table (EUR per unit). Components in `hedged` stop moving `lock_after`
    months after the window's first month: 0 = their price is locked at the quote date; steps - 1 = locked
    at signature when the customer signs on the offer's last day and the metal is bought a month later.
    Windows never end after the last month.
    """
    costs = costs.asfreq("MS")
    locked_columns = [name for name in hedged if name in costs.columns]
    total = costs.sum(axis=1, min_count=1)
    if locked_columns:
        locked = costs[locked_columns].sum(axis=1)
    else:
        locked = pd.Series(0.0, index=costs.index)
    end_total = total.shift(-steps)
    end_locked = locked.shift(-steps)
    at_lock = locked.shift(-min(lock_after, steps))  # the hedged part keeps moving until it is locked
    moves = ((end_total - end_locked + at_lock) / total - 1.0).dropna()
    moves.index = moves.index + pd.DateOffset(months=steps)
    return moves


def forecast_row(forecasts, product, horizon):
    """The official forecast row of a product and horizon."""
    rows = forecasts[(forecasts["target_id"] == product) & (forecasts["horizon_m"] == horizon)]
    return rows.iloc[0]


def moves_vs_last(row):
    """(P50 move, P90 move) of a forecast row, as fractions of the last known value."""
    return float(row["p50"] / row["last_value"] - 1.0), float(row["p90"] / row["last_value"] - 1.0)


# 2. Today's rule on every past window -----------------------------------------------------
def replay_rule(costs_by_product, forecasts, rules):
    """Today's rule on every past window: one row per product x horizon.

    beaten_<period>_pct          % of windows whose cost rise beat today's P90 (design: 10 %)
    loss_mean / loss_worst       margin lost beyond the quoted price (pts of price) when the price is fixed:
                                 the quote covers the P50 adjustment, plus the buffer when there is one. An
                                 indexation clause caps the loss at the tolerance, so those horizons show none.
    rose_beyond_trigger_*_pct    % of windows where the cost rose more than the indexation trigger
    """
    period_names = [label for label, _, _ in config.REPLAY_PERIODS]
    rows = []
    for _, rule in rules.iterrows():
        product = rule["product"]
        horizon = int(rule["horizon_m"])
        official = forecast_row(forecasts, product, horizon)
        moves = window_moves(costs_by_product[product], int(official["effective_h"]))
        periods = moves.index.map(period_label)
        share = rule["rm_cost_now_eur"] / rule["price_eur"]
        up_p50, up_p90 = moves_vs_last(official)
        fixed = rule["mechanism"] != "indexation clause"
        covered = up_p90 if rule["mechanism"] == "fixed price + buffer" else up_p50
        trigger = rule["indexation_trigger_pct"] / 100.0
        row = {"product": product, "horizon_m": horizon, "mechanism": rule["mechanism"],
               "windows": len(moves), "p90_move_pct": up_p90 * 100}
        for label in ["all"] + period_names:
            subset = moves if label == "all" else moves[periods == label]
            row[f"beaten_{label}_pct"] = float((subset > up_p90).mean() * 100) if len(subset) else np.nan
        for label in ["all", "2021-22"]:
            subset = moves if label == "all" else moves[periods == label]
            losses = (subset - covered).clip(lower=0.0) * share * 100
            if fixed:
                positive = losses[losses > 0]
                row[f"loss_mean_{label}_pts"] = float(positive.mean()) if len(positive) else 0.0
                row[f"loss_worst_{label}_pts"] = float(losses.max()) if len(losses) else 0.0
            else:
                row[f"loss_mean_{label}_pts"] = np.nan
                row[f"loss_worst_{label}_pts"] = np.nan
            row[f"rose_beyond_trigger_{label}_pct"] = float((subset > trigger).mean() * 100) if len(subset) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# 3. Where the rule flips -------------------------------------------------------------------
def flip_points(rules, forecasts, tolerance_pts=None, max_buffer_pct=None):
    """Raw-material share of the selling price above which each horizon needs indexation (official rule).

    Margin at risk = share x P90 move and buffer = share x (P90 move - P50 move), so the price can stay
    fixed while share <= tolerance / P90 move (no buffer) or share <= max buffer / (P90 - P50 move).
    """
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    if max_buffer_pct is None:
        max_buffer_pct = config.MAX_BUFFER_PCT
    rows = []
    for _, rule in rules.iterrows():
        official = forecast_row(forecasts, rule["product"], int(rule["horizon_m"]))
        up_p50, up_p90 = moves_vs_last(official)
        no_buffer = tolerance_pts / 100 / up_p90 if up_p90 > 0 else np.inf
        spread = up_p90 - up_p50
        with_buffer = max_buffer_pct / 100 / spread if spread > 0 else np.inf
        rows.append({
            "product": rule["product"], "horizon_m": int(rule["horizon_m"]),
            "rm_share_now_pct": rule["rm_cost_now_eur"] / rule["price_eur"] * 100,
            "fixed_up_to_pct": no_buffer * 100,
            "fixed_with_buffer_up_to_pct": max(no_buffer, with_buffer) * 100,
        })
    return pd.DataFrame(rows)


def validity_ranges(flips):
    """Per product: today's fixed-price validity and the range of RM share over which it stays the same.

    Validity = longest horizon whose limit is above the share (as quote_rules.quote_rules). It stays the
    same while the share is above every longer horizon's limit and below this horizon's limit.
    """
    rows = []
    for product, group in flips.groupby("product", sort=False):
        share = float(group["rm_share_now_pct"].iloc[0])
        limits = dict(zip(group["horizon_m"], group["fixed_with_buffer_up_to_pct"]))
        fixed = [h for h in limits if share <= limits[h]]
        validity = max(fixed) if fixed else 0
        longer = [limits[h] for h in limits if h > validity]
        rows.append({
            "product": product, "rm_share_now_pct": share, "validity_months": validity,
            "holds_from_pct": max(longer) if longer else 0.0,
            "holds_to_pct": limits[validity] if validity else np.inf,  # no fixed horizon: indexation at any higher share
        })
    return pd.DataFrame(rows)


# 4. Hedging lever ------------------------------------------------------------------------------
LOCK_DATES = ["at the quote", "at signature"]  # when the hedged metals stop moving


def lock_month(locked, horizon):
    """Months after the quote at which the hedged metals are locked, for a fixed-price period of `horizon`.

    "at the quote": 0. "at signature": the customer signs on the offer's last day and the metal is bought
    config.METAL_PURCHASE_LAG_MONTHS later, so the lock comes horizon - lag months after the quote.
    """
    if locked == "at signature":
        return max(horizon - config.METAL_PURCHASE_LAG_MONTHS, 0)
    return 0


def hedge_rules(costs_by_product, rules, hedge_sets=None, tolerance_pts=None, max_buffer_pct=None):
    """Quote rule per product x hedge x lock date x horizon, the hedged components locked on that date.

    P10 / P50 / P90 = quantiles of the past h-month cost moves (every window since 2016), the same method
    with and without the hedge, so the rows compare like with like ("no hedge" is close to, not equal to,
    the official rule). Carry, fees, margin calls and basis are ignored.

    Each hedge is shown for two dates of the lock: "at the quote" (the day the price is fixed:
    the order is not certain yet) and "at signature" (the customer signs on the offer's last day and the
    metal is bought config.METAL_PURCHASE_LAG_MONTHS later, so the lock only covers that last stretch).
    """
    if hedge_sets is None:
        hedge_sets = {"no hedge": []}
        hedge_sets.update(config.HEDGE_SETS)
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    if max_buffer_pct is None:
        max_buffer_pct = config.MAX_BUFFER_PCT
    rows = []
    for product, costs in costs_by_product.items():
        product_rule = rules[rules["product"] == product].iloc[0]
        price = float(product_rule["price_eur"])
        rm_cost = float(product_rule["rm_cost_now_eur"])
        last = costs.iloc[-1]
        for hedge_name, components in hedge_sets.items():
            hedged = [name for name in components if name in costs.columns]
            hedged_share = float(last[hedged].sum() / last.sum() * 100) if hedged else 0.0
            lock_dates = LOCK_DATES if hedged else ["-"]
            for locked in lock_dates:
                for horizon in config.HORIZONS:
                    moves = window_moves(costs, horizon, hedged, lock_month(locked, horizon))
                    q10, q50, q90 = np.quantile(moves, [config.SCENARIOS["downside"], config.SCENARIOS["baseline"],
                                                        config.SCENARIOS["upside"]])
                    rule = quote_rules.rule_for_horizon(rm_cost, rm_cost * q50, rm_cost * q90, rm_cost * q10, price,
                                                        tolerance_pts, max_buffer_pct)
                    shock = moves[moves.index.map(period_label) == "2021-22"]
                    worst = max(float(shock.max()), 0.0) if len(shock) else 0.0
                    rows.append({
                        "product": product, "hedge": hedge_name, "locked": locked, "hedged_share_pct": hedged_share,
                        "horizon_m": horizon, "p90_move_pct": q90 * 100,
                        "margin_at_risk_pts": rule["margin_at_risk_pts"], "risk_buffer_pct": rule["risk_buffer_pct"],
                        "mechanism": rule["mechanism"], "worst_rise_2021_22_pts": worst * rm_cost / price * 100,
                    })
    table = pd.DataFrame(rows)
    validity = {}
    for key, group in table.groupby(["product", "hedge", "locked"], sort=False):
        fixed = group[group["mechanism"] != "indexation clause"]["horizon_m"].tolist()
        validity[key] = quote_rules.validity_label(fixed)
    labels = []
    for product, hedge_name, locked in zip(table["product"], table["hedge"], table["locked"]):
        labels.append(validity[(product, hedge_name, locked)])
    table["quote_validity"] = labels
    return table


# 5. Metal per unit -----------------------------------------------------------------------------
def metal_content(masses_by_product):
    """Copper (with the copper in brass) and aluminium per unit, and the units one LME copper lot covers."""
    rows = []
    for product, masses in masses_by_product.items():
        copper = masses.get("Copper", 0.0) + config.BRASS_COPPER_SHARE * masses.get("Brass", 0.0)
        aluminium = masses.get("Aluminium", 0.0)
        units_per_lot = config.LME_LOT_TONNES * 1000 / copper if copper > 0 else np.nan
        rows.append({"product": product, "copper_kg_per_unit": copper, "aluminium_kg_per_unit": aluminium,
                     "units_per_copper_lot": units_per_lot})
    return pd.DataFrame(rows)
