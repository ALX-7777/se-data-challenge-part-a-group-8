"""Costed hedging scenario: what locking the metal price would have done to the margin, and what it costs.

Question: Schneider sells at a fixed price for h months (quote -> metal purchase). What if
it hedged the exchange-traded metals (copper, brass, aluminium)? Six strategies are replayed on every past
window of the product cost (today's BOM at the prices of the time, src/replay.py):

    no protection        the margin absorbs every cost move
    forward at quote     the metals are bought forward on the day the price is quoted: their cost is locked at
                         the forward price (LME 3-month vs cash spread at that date, rolled for 6 / 9 months),
                         plus fees and the funding of the initial margin. The margin is locked both ways. The
                         order is not certain on that day: if it is lost, the forward is a bet.
    forward at signature the same forward, placed when the order is certain: the customer signs on the offer's
                         last day and the metal is bought config.METAL_PURCHASE_LAG_MONTHS later, so it only
                         covers that last stretch.
    call option          the right, not the obligation, to buy the metals at the forward price, bought at the
                         quote: it pays when prices rise and keeps the gain when they fall, and if the order is
                         lost the most it costs is its premium. Premium = Black-76 at the money, with the
                         volatility of monthly LME copper prices over the previous 24 months (monthly averages:
                         close to the LME average-price options used for purchases), funded until the purchase.
    indexation clause    the customer carries the cost moves beyond the trigger, both ways: the margin is
                         protected, the customer's price is not.

    option on every offer every open offer is covered in full by an option, and about config.WIN_RATE of them are won
                         (an assumption): 1 / win rate options per order won. It costs that many premiums, and
                         pays that many times when the metals rise. "call option" above is the same thing sized to
                         the win rate: options on the expected volume, one per order won on average.

Margin impact in points of the selling price (> 0 = better than planned), with today's RM share of the price.
A hedge only uses what is known in its quote month (spread, volatility). Stability = spread of the margin
impact across windows; the five fixed-price strategies also keep the customer's price stable.
Ignored: the basis between the physical purchase price and LME (premiums, fabrication), and the timing of
variation-margin calls (reported as a liquidity need, not as a cost).
"""

import math  # normal distribution

import numpy as np  # logs
import pandas as pd  # tables

import config  # hedge set, cost assumptions, tolerance
from src import quote_rules  # the official rule (fixed / fixed + buffer / indexation)
from src import replay  # periods

STRATEGIES = ["no protection", "forward at quote", "forward at signature", "call option", "option on every offer",
              "indexation clause"]


# 1. Prices of a hedge ----------------------------------------------------------------------
def normal_cdf(x):
    """Standard normal distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def atm_option_premium(volatility, years):
    """Black-76 at-the-money call premium (strike = forward), as a fraction of the forward price."""
    if not volatility > 0 or years <= 0:
        return 0.0
    half_width = volatility * math.sqrt(years) / 2.0
    return 2.0 * normal_cdf(half_width) - 1.0


def carry_by_month(lme_history, months_ahead):
    """Forward premium over `months_ahead` months per LME tag and quote month: (3-month / cash - 1) x months / 3.

    > 0 = contango: locking the price forward costs more than today's cash price (< 0 = backwardation).
    For 6 / 9 months the 3-month contract is rolled, so its spread is counted twice / three times.
    """
    carry = {}
    for tag in lme_history:
        prices = lme_history[tag]
        carry[tag] = (prices["three_m"] / prices["cash"] - 1.0) * months_ahead / 3.0
    return pd.DataFrame(carry)


def copper_volatility(lme_history, months=None):
    """Annualised volatility of monthly LME copper changes over the previous `months` months, per quote month."""
    if months is None:
        months = config.OPTION_VOL_MONTHS
    changes = np.log(lme_history["CU"]["cash"]).diff()
    return changes.rolling(months, min_periods=6).std() * math.sqrt(12.0)


def locked_carry(costs_at_quote, hedged, carry, quote_month):
    """EUR per unit that the forward adds to the hedged content (carry of each component's LME contract)."""
    total = 0.0
    for name in hedged:
        tag = config.LME_CARRY_TAGS.get(name)
        if tag is None or tag not in carry.columns or quote_month not in carry.index:
            continue
        rate = carry.at[quote_month, tag]
        if pd.notna(rate):
            total += float(costs_at_quote[name]) * float(rate)
    return total


# 2. Every past window ------------------------------------------------------------------------
def window_results(costs, horizon, hedged, lme_history, volatility, share, trigger_pct):
    """One row per window: cost move, margin impact of each strategy (pts of price) and the hedge's costs."""
    costs = costs.asfreq("MS")
    hedged = [name for name in hedged if name in costs.columns]
    total = costs.sum(axis=1)
    hedged_cost = costs[hedged].sum(axis=1)
    lock = replay.lock_month("at signature", horizon)  # months after the quote when the order is certain
    months_left = horizon - lock
    carry = carry_by_month(lme_history, horizon)
    carry_left = carry_by_month(lme_history, months_left)
    fees = config.HEDGE_FEES_PCT / 100
    funding = config.HEDGE_FUNDING_RATE_PCT / 100 * horizon / 12
    margin_funding = config.HEDGE_INITIAL_MARGIN_PCT / 100 * funding
    margin_funding_left = config.HEDGE_INITIAL_MARGIN_PCT / 100 * config.HEDGE_FUNDING_RATE_PCT / 100 * months_left / 12
    trigger = trigger_pct / 100
    months = costs.index
    rows = []
    for position in range(len(months) - horizon):
        quote_month = months[position]
        cost_start, cost_end = total.iloc[position], total.iloc[position + horizon]
        hedged_start, hedged_end = hedged_cost.iloc[position], hedged_cost.iloc[position + horizon]
        if pd.isna(cost_start) or pd.isna(cost_end) or not hedged_start > 0:
            continue
        forward = hedged_start + locked_carry(costs.iloc[position], hedged, carry, quote_month)
        sigma = volatility.get(quote_month, np.nan)
        premium = forward * atm_option_premium(sigma, horizon / 12)
        unhedged_end = cost_end - hedged_end
        move = cost_end / cost_start - 1.0
        cost_forward = unhedged_end + forward + hedged_start * (fees + margin_funding)
        hedged_lock = hedged_cost.iloc[position + lock]  # the metals keep moving until the order is signed
        forward_late = hedged_lock + locked_carry(costs.iloc[position + lock], hedged, carry_left, months[position + lock])
        cost_forward_late = unhedged_end + forward_late + hedged_lock * (fees + margin_funding_left)
        cost_option = unhedged_end + min(hedged_end, forward) + premium * (1.0 + funding) + hedged_start * fees
        clause_move = min(max(move, -trigger), trigger)
        path = hedged_cost.iloc[position:position + horizon + 1]
        rows.append({
            "quote_month": quote_month, "purchase_month": months[position + horizon],
            "period": replay.period_label(months[position + horizon]),
            "cost_move_pct": move * 100,
            "no protection": -move * share * 100,
            "forward at quote": -(cost_forward / cost_start - 1.0) * share * 100,
            "forward at signature": -(cost_forward_late / cost_start - 1.0) * share * 100,
            "call option": -(cost_option / cost_start - 1.0) * share * 100,
            # the unprotected result + 1 / win rate times what one option earns net of its premium
            "option on every offer": (-move - (cost_option - cost_end) / cost_start / config.WIN_RATE) * share * 100,
            "indexation clause": -clause_move * share * 100,
            "customer_price_move_pts": (move - clause_move) * share * 100,
            "hedged_share_pct": hedged_start / cost_start * 100,
            "carry_pct": (forward / hedged_start - 1.0) * 100,
            "premium_pct": premium / forward * 100,
            "margin_call_peak_pct": max(0.0, -(float(path.min()) / hedged_start - 1.0)) * 100,
        })
    return pd.DataFrame(rows)


# 3. Summaries ------------------------------------------------------------------------------------
def stability(results, tolerance_pts=None):
    """Per strategy: average result, spread and tails of the margin impact (pts of price), customer's price spread."""
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    rows = []
    for strategy in STRATEGIES:
        values = results[strategy].dropna()
        customer_spread = 0.0
        if strategy == "indexation clause":
            customer_spread = float(results["customer_price_move_pts"].std())
        rows.append({
            "strategy": strategy, "windows": len(values), "mean_pts": float(values.mean()),
            "std_pts": float(values.std()), "p10_pts": float(values.quantile(0.1)),
            "worst_decile_pts": float(values.nsmallest(max(int(round(len(values) * 0.1)), 1)).mean()),
            "worst_pts": float(values.min()),
            "best_pts": float(values.max()), "losing_over_tolerance_pct": float((values < -tolerance_pts).mean() * 100),
            "customer_price_std_pts": customer_spread,
        })
    return pd.DataFrame(rows)


def three_paths(results):
    """Three past windows to tell the story: the largest cost rise, the median move and the largest fall."""
    ordered = results.sort_values("cost_move_pct").reset_index(drop=True)
    cases = [("prices rise (largest rise)", ordered.iloc[-1]), ("calm (median move)", ordered.iloc[len(ordered) // 2]),
             ("prices fall (largest fall)", ordered.iloc[0])]
    rows = []
    for name, window in cases:
        row = {"case": name, "quote_month": f"{window['quote_month']:%Y-%m}",
               "purchase_month": f"{window['purchase_month']:%Y-%m}", "cost_move_pct": window["cost_move_pct"]}
        for strategy in STRATEGIES:
            row[strategy] = window[strategy]
        row["customer_price_move_pts"] = window["customer_price_move_pts"]
        rows.append(row)
    return pd.DataFrame(rows)


def cost_today(costs, horizon, hedged, carry, volatility, share):
    """Cost of a hedge placed at the origin, % of the hedged notional and points of price."""
    hedged = [name for name in hedged if name in costs.columns]
    last = costs.iloc[-1]
    origin = costs.index[-1]
    hedged_start = float(last[hedged].sum())
    hedged_share = hedged_start / float(last.sum())
    carry_pct = locked_carry(last, hedged, carry, origin) / hedged_start * 100
    fees_pct = config.HEDGE_FEES_PCT
    funding = config.HEDGE_FUNDING_RATE_PCT / 100 * horizon / 12
    margin_pct = config.HEDGE_INITIAL_MARGIN_PCT * funding
    premium_pct = atm_option_premium(volatility.get(origin, np.nan), horizon / 12) * (1 + funding) * 100
    to_points = hedged_share * share  # % of notional -> points of price
    return {
        "horizon_m": horizon, "hedged_share_of_rm_pct": hedged_share * 100,
        "carry_pct": carry_pct, "fees_pct": fees_pct, "margin_funding_pct": margin_pct,
        "forward_total_pct": carry_pct + fees_pct + margin_pct,
        "forward_total_pts": (carry_pct + fees_pct + margin_pct) * to_points,
        "option_premium_pct": premium_pct + fees_pct, "option_total_pts": (premium_pct + fees_pct) * to_points,
        "option_every_offer_pts": (premium_pct + fees_pct) * to_points / config.WIN_RATE,  # per order won
        "copper_volatility_pct": float(volatility.get(origin, np.nan)) * 100,
    }


FIRM_PRICE_STRATEGIES = ["no protection", "forward at quote", "forward at signature", "call option"]


def firm_price_cost(results, share, tolerance_pts=None, max_buffer_pct=None):
    """What a fixed price needs with each protection: "when does hedging beat a bigger buffer?"

    For each strategy, from its margin impact over every past window (points of price; premium, carry and fees
    included): markup = the cost rise of the 1-in-10 bad case (P90 of the cost change) = price adjustment (P50) +
    buffer (P90 - P50); mechanism = the official rule on those numbers (fixed / fixed + buffer / indexation);
    saving = how much smaller the markup is than with a buffer alone.
    """
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    if max_buffer_pct is None:
        max_buffer_pct = config.MAX_BUFFER_PCT
    rows = []
    for strategy in FIRM_PRICE_STRATEGIES:
        impact = results[strategy].dropna()
        p10, p50, p90 = np.quantile(impact, [0.1, 0.5, 0.9])
        # on a price of 100, points of price are EUR: cost change at P10 / P50 / P90 = -(impact at P90 / P50 / P10)
        rule = quote_rules.rule_for_horizon(share * 100, -p50, -p10, -p90, 100.0, tolerance_pts, max_buffer_pct)
        rows.append({"strategy": strategy, "markup_pct": -p10, "price_adjustment_pct": rule["price_adjustment_pct"],
                     "buffer_pct": rule["risk_buffer_pct"], "mechanism": rule["mechanism"]})
    table = pd.DataFrame(rows)
    bare = float(table.loc[table["strategy"] == "no protection", "markup_pct"].iloc[0])
    table["saving_vs_buffer_pct"] = bare - table["markup_pct"]
    return table


def win_rate_break_even(results, order_margins_pct=(20.0, 40.0), win_rate=None):
    """When does the option's lower firm price pay for itself?

    Both markups cover the same 1-in-10 bad case (firm_price_cost). With the same win rate, the bigger buffer earns
    more per order won on average: the customer pays for the protection. The option's firm price is lower, which pays
    only if a lower price wins more orders. Expected profit per offer = win rate x (order margin + markup + average
    cost impact), in points of price; the order margin before raw-material moves is unknown, hence a range. Returns,
    per order margin, the win rate the option needs and the number of offers per extra order won (NaN when the option
    earns at least as much at the same win rate).
    """
    if win_rate is None:
        win_rate = config.WIN_RATE
    bare = results["no protection"].dropna()
    option = results["call option"].dropna()
    markup_bare = -float(np.quantile(bare, 0.1))
    markup_option = -float(np.quantile(option, 0.1))
    average_bare = markup_bare + float(bare.mean())
    average_option = markup_option + float(option.mean())
    rows = []
    for margin in order_margins_pct:
        needed = win_rate * (margin + average_bare) / (margin + average_option)
        extra = needed - win_rate
        rows.append({"order_margin_pct": margin, "price_lower_pts": markup_bare - markup_option,
                     "margin_lower_pts": average_bare - average_option, "win_rate_needed_pct": needed * 100,
                     "offers_per_extra_order": 1 / extra if extra > 1e-9 else np.nan})
    return pd.DataFrame(rows)


def run(costs_by_product, rules, lme_history, hedge_set=None, tolerance_pts=None, max_buffer_pct=None):
    """Hedging scenario for every product and horizon: windows, stability, three paths, today's cost, firm-price cost."""
    if hedge_set is None:
        hedge_set = config.HEDGE_SCENARIO_SET
    hedged = config.HEDGE_SETS[hedge_set]
    volatility = copper_volatility(lme_history)
    windows, stability_rows, path_rows, cost_rows, firm_rows = [], [], [], [], []
    for product, costs in costs_by_product.items():
        product_rules = rules[rules["product"] == product]
        share = float(product_rules["rm_cost_now_eur"].iloc[0] / product_rules["price_eur"].iloc[0])
        for horizon in config.HORIZONS:
            trigger = float(product_rules[product_rules["horizon_m"] == horizon]["indexation_trigger_pct"].iloc[0])
            carry = carry_by_month(lme_history, horizon)
            results = window_results(costs, horizon, hedged, lme_history, volatility, share, trigger)
            windows.append(results.assign(product=product, horizon_m=horizon))
            stability_rows.append(stability(results, tolerance_pts).assign(product=product, horizon_m=horizon))
            path_rows.append(three_paths(results).assign(product=product, horizon_m=horizon))
            firm_rows.append(firm_price_cost(results, share, tolerance_pts, max_buffer_pct).assign(
                product=product, horizon_m=horizon))
            today = cost_today(costs, horizon, hedged, carry, volatility, share)
            today["product"] = product
            today["mean_carry_pct"] = float(results["carry_pct"].mean())
            today["mean_premium_pct"] = float(results["premium_pct"].mean())
            today["margin_call_peak_pct"] = float(results["margin_call_peak_pct"].max())
            cost_rows.append(today)
    return {
        "windows": pd.concat(windows, ignore_index=True),
        "stability": pd.concat(stability_rows, ignore_index=True),
        "paths": pd.concat(path_rows, ignore_index=True),
        "costs": pd.DataFrame(cost_rows),
        "firm_price": pd.concat(firm_rows, ignore_index=True),
    }
