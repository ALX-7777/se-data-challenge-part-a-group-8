"""Named stress scenarios: real episodes replayed on today's costs, and what-if shocks.

One historical scenario ("the 2021-22 shock repeats", src/intervals.py) is not enough to test a quote.
Thousands of random draws would not help either: in the products' history the worst paths all start in
2020-21, so a simulation would only redraw that one episode. This module adds named scenarios instead.

1. Real episodes (config.SCENARIO_EPISODES). Each material's own % move over 3 / 6 / 9 months from a
   fixed start month, applied to TODAY's cost of that material. Materials move together as they really
   did, and their contributions add up exactly to the product's change. The cost history is rebuilt on
   real data from 2012-05 (the CRU coil series start then), so 2015, 2016 and 2018 are available.
2. What-if shocks (config.SCENARIO_SHOCKS). Each price factor moves by its own 1-in-20 six-month move
   (its own history), other things equal. Dollar-priced metals react to the euro; brass follows copper
   and zinc by value; stainless follows nickel for its nickel content and steel for the rest.
3. Break-even: the move of one factor that uses up the margin tolerance of an unprotected fixed price.

For every scenario: the cost change, and the margin impact (points of price, > 0 = better than planned)
with no protection, with today's quote rule, with the LME metals locked at the quote or at signature, and
with a call option on them bought at the quote (premium included; sized to the win rate, or on every offer).
Dates and shock sizes are fixed in config.py before any result is looked at. Nothing here changes a
forecast or the CSV.
"""

import numpy as np  # quantiles
import pandas as pd  # tables

import config  # scenario definitions, hedge set, thresholds
from src import bom  # cost per component
from src import hedging  # option premium (Black-76 at the money)
from src import replay  # the official forecast row of a product
from src.data import build_panel  # derived price series (plastics, epoxy, brass)

LME_COMPONENTS = config.HEDGE_SETS["LME metals"]


# 1. Longer cost history ---------------------------------------------------------------------
def long_cost_history(long_panel, components_by_product):
    """{product: month x component, EUR per unit} on the long panel: real prices from 2012-05.

    Same code as the official cost tables (src/bom.py), on the long panel: the derived prices
    (plastics, epoxy before its first month, brass) are rebuilt with the same rules. On the months
    of the challenge panel the two tables are identical (checked in src.run).
    """
    derived = build_panel.add_derived_series(long_panel.copy(), [])
    history = {}
    for product, components in components_by_product.items():
        costs = bom.material_costs(derived, components)
        if config.FLAT_COST_METHOD == "flat":
            costs["FLAT"] = bom.flat_cost(costs, components, config.COST_BASE_MONTH)
        history[product] = costs
    return history


def check_same_as_official(long_costs, official_costs, tolerance=1e-9):
    """Raise if the long cost table differs from the official one on their common months."""
    common = official_costs.index.intersection(long_costs.index)
    if len(common) < len(official_costs):
        raise ValueError("the long cost history does not cover every month of the official one")
    gap = (long_costs.loc[common, official_costs.columns] / official_costs.loc[common] - 1.0).abs().to_numpy().max()
    if gap > tolerance:
        raise ValueError(f"the long cost history differs from the official cost table (max relative gap {gap:.2e})")


# 2. Real episodes ------------------------------------------------------------------------------
def copper_volatility(long_panel, months=None):
    """Annualised volatility of monthly LME copper (EUR) changes over the previous `months` months, per month.

    Same definition as hedging.copper_volatility, on the long panel, so that it exists for the older episodes.
    """
    if months is None:
        months = config.OPTION_VOL_MONTHS
    changes = np.log(long_panel["D01"].dropna()).diff()
    return changes.rolling(months, min_periods=6).std() * np.sqrt(12.0)


def option_premium_rate(volatility, months):
    """Cost of an at-the-money call for `months` months, as a fraction of the metal it covers: premium, funded, + fees."""
    funding = config.HEDGE_FUNDING_RATE_PCT / 100 * months / 12
    return hedging.atm_option_premium(volatility, months / 12) * (1.0 + funding) + config.HEDGE_FEES_PCT / 100


def with_option(changes, today, premium_rate):
    """Total EUR change when the LME metals are covered by a call at today's price: their rise is capped, the premium is paid."""
    covered = [name for name in LME_COMPONENTS if name in changes.index]
    capped = changes.copy()
    capped[covered] = capped[covered].clip(upper=0.0)  # a fall is kept: the option is simply not used
    return float(capped.sum()) + premium_rate * float(today[covered].sum())


def every_offer(no_protection_pts, option_pts):
    """Margin impact per order won when every open offer is covered in full: 1 / win rate options per order won."""
    return no_protection_pts + (option_pts - no_protection_pts) / config.WIN_RATE


def episode_changes(costs, start, months, today=None, locked=(), lock_after=0):
    """EUR change of each component of today's cost if its % move from `start` over `months` repeats.

    Components in `locked` stop moving `lock_after` months after the start (0 = locked at the quote).
    Returns None when the episode is not fully inside the cost history.
    """
    start = pd.Timestamp(start)
    end = start + pd.DateOffset(months=months)
    if start not in costs.index or end not in costs.index:
        return None
    if today is None:
        today = costs.iloc[-1]
    ratio = costs.loc[end] / costs.loc[start]
    if len(locked) > 0:
        lock_month = start + pd.DateOffset(months=min(lock_after, months))
        for name in locked:
            if name in costs.columns:
                ratio[name] = costs.loc[lock_month, name] / costs.loc[start, name]
    return today * (ratio - 1.0)


def rule_impact(move, official_row, rule):
    """(margin impact, customer price move) in points of price under today's rule, for a cost move (fraction).

    Fixed price: the quote holds the P50 adjustment; with a buffer it also holds P90 - P50. With an
    indexation clause the customer carries the move beyond the trigger, both ways.
    """
    share = rule["rm_cost_now_eur"] / rule["price_eur"]
    up_p50, up_p90 = replay.moves_vs_last(official_row)
    if rule["mechanism"] == "indexation clause":
        trigger = rule["indexation_trigger_pct"] / 100.0
        kept = min(max(move, -trigger), trigger)
        return -kept * share * 100, (move - kept) * share * 100
    covered = up_p90 if rule["mechanism"] == "fixed price + buffer" else up_p50
    return -(move - covered) * share * 100, 0.0


def episode_table(costs_by_product, rules, forecasts, volatility, episodes=None):
    """One row per product x episode x horizon: cost change and margin impact under each protection.

    `volatility` is copper's volatility by month (copper_volatility): the option is priced with the value
    known in the episode's start month.
    """
    if episodes is None:
        episodes = config.SCENARIO_EPISODES
    lag = config.METAL_PURCHASE_LAG_MONTHS
    rows = []
    for _, rule in rules.iterrows():
        product, horizon = rule["product"], int(rule["horizon_m"])
        costs = costs_by_product[product]
        today = costs.iloc[-1]
        total = float(today.sum())
        share = rule["rm_cost_now_eur"] / rule["price_eur"]
        official = replay.forecast_row(forecasts, product, horizon)
        for _, name, start, _ in episodes:
            changes = episode_changes(costs, start, horizon, today)
            if changes is None:
                continue
            move = float(changes.sum() / total)
            at_quote = episode_changes(costs, start, horizon, today, locked=LME_COMPONENTS, lock_after=0)
            at_signature = episode_changes(costs, start, horizon, today, locked=LME_COMPONENTS,
                                           lock_after=max(horizon - lag, 0))
            with_rule, customer = rule_impact(move, official, rule)
            sigma = volatility.get(pd.Timestamp(start), np.nan)
            option = -with_option(changes, today, option_premium_rate(sigma, horizon)) / total * share * 100
            driver = changes.drop(labels=["FLAT"], errors="ignore").abs().idxmax()
            rows.append({
                "product": product, "scenario": name, "start": start, "horizon_m": horizon,
                "cost_change_pct": move * 100,
                "no_protection_pts": -move * share * 100,
                "todays_rule_pts": with_rule, "customer_pays_pts": customer,
                "metals_locked_at_quote_pts": -float(at_quote.sum() / total) * share * 100,
                "metals_locked_at_signature_pts": -float(at_signature.sum() / total) * share * 100,
                "option_pts": option, "option_every_offer_pts": every_offer(-move * share * 100, option),
                "main_driver": driver, "driver_share_pct": float(changes[driver] / changes.sum() * 100) if changes.sum() != 0 else np.nan,
            })
    return pd.DataFrame(rows)


# 3. What-if shocks -------------------------------------------------------------------------------
def shock_sizes(long_panel, months=None, quantile=None):
    """Per factor: its 1-in-20 fall and rise over `months` months (fractions), on its own history."""
    if months is None:
        months = config.SCENARIO_SHOCK_MONTHS
    if quantile is None:
        quantile = config.SCENARIO_SHOCK_QUANTILE
    rows = []
    for factor, (series_id, label) in config.SCENARIO_FACTORS.items():
        series = long_panel[series_id].dropna()
        changes = (series / series.shift(months) - 1.0).dropna()
        rows.append({"factor": factor, "series": label, "since": f"{series.index.min():%Y-%m}",
                     "fall": float(np.quantile(changes, 1.0 - quantile)), "rise": float(np.quantile(changes, quantile))})
    return pd.DataFrame(rows).set_index("factor")


def value_mix(panel):
    """Value shares at the origin: copper in brass, and nickel in stainless (from today's prices)."""
    last = panel.ffill().iloc[-1]
    copper_part = config.BRASS_COPPER_SHARE * last["D01"]
    zinc_part = (1.0 - config.BRASS_COPPER_SHARE) * last["S05_EUR"]
    nickel_part = config.STAINLESS_NICKEL_CONTENT * last["S03_EUR"]
    return {"copper_in_brass": float(copper_part / (copper_part + zinc_part)),
            "nickel_in_stainless": float(nickel_part / last["L02"])}


def component_moves(factor_moves, mix):
    """{BOM component: fractional cost change} for factor moves {factor: fraction} (missing = 0).

    Dollar metals in euros: (1 + metal) / (1 + eur_usd) - 1, eur_usd = change of the dollars per euro.
    """
    def move(factor):
        return float(factor_moves.get(factor, 0.0))

    def in_euros(factor):
        return (1.0 + move(factor)) / (1.0 + move("eur_usd")) - 1.0

    moves = {
        "Copper": in_euros("copper"), "Aluminium": in_euros("aluminium"),
        "Brass": mix["copper_in_brass"] * in_euros("copper") + (1.0 - mix["copper_in_brass"]) * in_euros("zinc"),
        "Carbon steel": move("steel"), "Carbon steel (to confirm)": move("steel"), "Galvanised steel": move("steel"),
        "Stainless steel": mix["nickel_in_stainless"] * in_euros("nickel") + (1.0 - mix["nickel_in_stainless"]) * move("steel"),
        "Epoxy": move("epoxy"), "FLAT": 0.0,
    }
    for name in config.PLASTIC_COMPONENTS:
        moves[name] = move("plastics")
    return moves


def scenario_factor_moves(directions, sizes):
    """{factor: fraction} for a what-if given as {factor: "rise" | "fall"}."""
    moves = {}
    for factor, direction in directions.items():
        moves[factor] = float(sizes.loc[factor, direction])
    return moves


def shock_changes(today, factor_moves, mix, locked=()):
    """EUR change of each component of today's cost for the factor moves; `locked` components do not move."""
    moves = component_moves(factor_moves, mix)
    changes = {}
    for name in today.index:
        changes[name] = 0.0 if name in locked else float(today[name]) * moves.get(name, 0.0)
    return pd.Series(changes)


def shock_table(origin_costs, rules, sizes, mix, volatility_now, shocks=None):
    """One row per product x what-if: the factor moves, the cost change and the margin impact.

    The option is priced for config.SCENARIO_SHOCK_MONTHS months (the length of the shocks) with
    `volatility_now`, copper's volatility at the origin.
    """
    if shocks is None:
        shocks = config.SCENARIO_SHOCKS
    premium_rate = option_premium_rate(volatility_now, config.SCENARIO_SHOCK_MONTHS)
    rows = []
    for product in origin_costs:
        today = pd.Series(origin_costs[product])
        total = float(today.sum())
        rule = rules[rules["product"] == product].iloc[0]
        share = rule["rm_cost_now_eur"] / rule["price_eur"]
        for name, story, directions in shocks:
            factor_moves = scenario_factor_moves(directions, sizes)
            changes = shock_changes(today, factor_moves, mix)
            locked = shock_changes(today, factor_moves, mix, locked=LME_COMPONENTS)
            driver = changes.abs().idxmax()
            unprotected = -float(changes.sum() / total) * share * 100
            option = -with_option(changes, today, premium_rate) / total * share * 100
            rows.append({
                "product": product, "scenario": name, "story": story,
                "moves": ", ".join(f"{factor} {value * 100:+.0f}%" for factor, value in factor_moves.items()),
                "cost_change_pct": float(changes.sum() / total * 100),
                "no_protection_pts": unprotected,
                "metals_locked_pts": -float(locked.sum() / total) * share * 100,
                "option_pts": option, "option_every_offer_pts": every_offer(unprotected, option),
                "main_driver": driver,
                "driver_share_pct": float(changes[driver] / changes.sum() * 100) if changes.sum() != 0 else np.nan,
            })
    return pd.DataFrame(rows)


# 4. Break-even ------------------------------------------------------------------------------------------
def break_even(origin_costs, rules, sizes, mix, tolerance_pts=None):
    """Per product x factor: the adverse move that costs `tolerance_pts` of margin, next to its 1-in-20 move.

    Adverse = a rise for a material, a fall of the euro. The cost is linear in a material's move, so the
    break-even is tolerance / (margin lost per 1 % move). `times_1_in_20` < 1 means a 1-in-20 move of that
    factor alone is enough to use up the tolerance.
    """
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    rows = []
    for product in origin_costs:
        today = pd.Series(origin_costs[product])
        total = float(today.sum())
        rule = rules[rules["product"] == product].iloc[0]
        share = rule["rm_cost_now_eur"] / rule["price_eur"]
        for factor in config.SCENARIO_FACTORS:
            if factor == "eur_usd":
                # cost of the dollar-priced part is proportional to 1 / (1 + move): solve for the fall of the euro
                exposed = float(shock_changes(today, {"eur_usd": -0.5}, mix).sum() / total)  # = share_usd * (1 / 0.5 - 1)
                usd_share = exposed / 1.0
                needed = tolerance_pts / 100 / share  # cost rise that uses up the tolerance
                move = -(1.0 - 1.0 / (1.0 + needed / usd_share)) if usd_share > 0 else np.nan
                one_in_20 = float(sizes.loc[factor, "fall"])
            else:
                per_unit = float(shock_changes(today, {factor: 1.0}, mix).sum() / total)  # cost change for +100 %
                move = tolerance_pts / 100 / share / per_unit if per_unit > 0 else np.nan
                one_in_20 = float(sizes.loc[factor, "rise"])
            rows.append({"product": product, "factor": factor, "break_even_move_pct": move * 100,
                         "one_in_20_move_pct": one_in_20 * 100,
                         "times_1_in_20": abs(move / one_in_20) if one_in_20 != 0 and not np.isnan(move) else np.nan})
    return pd.DataFrame(rows)


# 5. One scenario in detail (decision tool) ------------------------------------------------------------------
def contributions(changes, price):
    """Per material: EUR change, share of the product's cost change (%) and points of price."""
    total = float(changes.sum())
    table = pd.DataFrame({"material": changes.index, "change_eur": changes.to_numpy()})
    table["margin_pts"] = -table["change_eur"] / price * 100
    table["share_of_change_pct"] = table["change_eur"] / total * 100 if total != 0 else np.nan
    return table[table["material"] != "FLAT"].sort_values("change_eur", key=np.abs, ascending=False)
