"""Which LME price should a 3 / 6 / 9-month copper / aluminium offer be built on?

Question: which reference best protects the margin while staying commercially
usable? Each candidate is tested on the monthly LME cash and 3-month prices.

Set-up, for every past quote month T and fixed-price period h:
    cost actually paid  = LME cash monthly average of the delivery month T + h
                          (conservative: the metal is bought just before delivery)
    reference           = the price the offer is built on (config.LME_REFERENCES)
    shortfall           = cost paid / reference - 1   (> 0 = margin lost)

Every reference only uses prices published when it is applied: at the quote date
for fixed references, at invoicing (month before delivery) for indexed ones.
Margin points per product = shortfall x metal cost / selling price.
"""

import numpy as np  # quantiles
import pandas as pd  # time series

import config  # references, horizons, origin
from src.checks import assert_no_future, to_month_start  # leakage guard
from src.data import load_lme  # LME cash / 3-month EUR prices


# 1. Data ---------------------------------------------------------------------------
def load_history(log=None):
    """Return {metal tag: DataFrame(cash, three_m)} in EUR/t, 2016-01 -> origin.

    Uses the full LME file (it starts 10 months before the challenge panel).
    """
    if log is None:
        log = []
    frame = load_lme.load_lme(log)
    if not config.ALLOW_POST_ORIGIN_DATA:
        frame = frame[frame.index <= to_month_start(config.ORIGIN)]
        assert_no_future(frame, config.ORIGIN, "LME history")
    history = {}
    for metal in config.LME_METALS:
        tag = config.LME_METALS[metal]
        history[tag] = pd.DataFrame({
            "cash": frame[f"LME_{tag}_CASH_EUR"],
            "three_m": frame[f"LME_{tag}_3M_EUR"],
        }).dropna()
    return history


# 2. References ------------------------------------------------------------------------
def shift(month, n_months):
    """Month-start timestamp n_months after `month` (negative = before)."""
    return month + pd.DateOffset(months=n_months)


def mean_of(series, months):
    """Mean of `series` over `months`, or None if one month is missing."""
    values = []
    for month in months:
        if month not in series.index:
            return None
        values.append(float(series.loc[month]))
    return float(np.mean(values))


def reference_value(prices, name, quote_month, h):
    """Price the offer is built on, for reference `name`, quote month and period h.

    Returns None when a needed month is outside the data.
    """
    cash = prices["cash"]
    if name == "cash_at_quote":
        return mean_of(cash, [quote_month])
    if name == "3m_at_quote":
        return mean_of(prices["three_m"], [quote_month])
    if name == "cash_avg3_at_quote":
        return mean_of(cash, [shift(quote_month, -2), shift(quote_month, -1), quote_month])
    delivery = shift(quote_month, h)
    if name == "indexed_cash_m1":
        return mean_of(cash, [shift(delivery, -1)])
    if name == "indexed_cash_avg3_m1":
        return mean_of(cash, [shift(delivery, -3), shift(delivery, -2), shift(delivery, -1)])
    raise ValueError(f"Unknown LME reference: {name}")


def evaluate_references(history, horizons=None):
    """One row per metal x reference x h x quote month: reference, cost paid, shortfall."""
    if horizons is None:
        horizons = config.HORIZONS
    rows = []
    for tag in history:
        prices = history[tag]
        for quote_month in prices.index:
            for h in horizons:
                delivery = shift(quote_month, h)
                if delivery not in prices.index:
                    continue
                paid = float(prices["cash"].loc[delivery])
                for name in config.LME_REFERENCES:
                    reference = reference_value(prices, name, quote_month, h)
                    if reference is None:
                        continue
                    rows.append({
                        "metal": tag, "reference": name, "horizon_m": h,
                        "quote_month": quote_month, "delivery_month": delivery,
                        "shortfall_pct": (paid / reference - 1.0) * 100,
                    })
    return pd.DataFrame(rows)


# 3. Scores -----------------------------------------------------------------------------
def summarise(evaluation):
    """One row per metal x reference x h: bias, MAE, P90 shortfall, worst case.

    Every reference is scored on the same quote months (the ones where all
    references exist), so the comparison is fair.
    """
    rows = []
    for (tag, h), group in evaluation.groupby(["metal", "horizon_m"], sort=False):
        counts = group.groupby("quote_month")["reference"].count()
        common = counts[counts == len(config.LME_REFERENCES)].index
        group = group[group["quote_month"].isin(common)]
        for name in config.LME_REFERENCES:
            values = group[group["reference"] == name]["shortfall_pct"].to_numpy()
            if len(values) == 0:
                continue
            rows.append({
                "metal": tag, "horizon_m": h, "reference": name,
                "type": "fixed" if name in config.LME_FIXED_REFERENCES else "indexed",
                "n": len(values),
                "bias_pct": float(np.mean(values)),
                "mae_pct": float(np.mean(np.abs(values))),
                "p90_shortfall_pct": float(np.quantile(values, 0.9)),
                "worst_shortfall_pct": float(np.max(values)),
                "share_loss_over_5pct": float(np.mean(values > 5.0) * 100),
            })
    return pd.DataFrame(rows)


def forward_spread(history):
    """3-month vs cash spread at the origin, % (> 0 = contango: locking forward costs more)."""
    rows = []
    for tag in history:
        prices = history[tag]
        last = prices.iloc[-1]
        spreads = (prices["three_m"] / prices["cash"] - 1.0) * 100
        rows.append({"metal": tag, "month": f"{prices.index[-1]:%Y-%m}",
                     "spread_at_origin_pct": float((last["three_m"] / last["cash"] - 1.0) * 100),
                     "spread_mean_pct": float(spreads.mean())})
    return pd.DataFrame(rows)


# 4. Recommendation per product ------------------------------------------------------------
def best_reference(summary, tag, h, reference_type):
    """Reference of the given type with the lowest P90 shortfall for one metal and h."""
    subset = summary[(summary["metal"] == tag) & (summary["horizon_m"] == h) & (summary["type"] == reference_type)]
    subset = subset.sort_values(["p90_shortfall_pct", "mae_pct"])
    return subset.iloc[0]


def recommend(summary, origin_costs, prices=None, tolerance_pts=None):
    """Metal pricing reference per product x h.

    best_fixed / best_indexed: reference of each type with the lowest P90 shortfall,
    per metal in the product. metal_only_advice: if the margin the best fixed
    reference puts at risk (P90 shortfall x metal cost / price, copper + aluminium)
    stays within the tolerance, a fixed metal price is enough; otherwise a metal
    escalation clause on the best indexed reference is advised.
    """
    if prices is None:
        prices = config.UNIT_PRICE_EUR
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    rows = []
    for product_id in origin_costs:
        costs = origin_costs[product_id]
        price = prices[product_id]
        for h in config.HORIZONS:
            fixed_pts = 0.0
            indexed_pts = 0.0
            fixed_names = []
            indexed_names = []
            metal_cost = 0.0
            for metal in config.LME_METALS:
                if metal not in costs:
                    continue
                tag = config.LME_METALS[metal]
                fixed = best_reference(summary, tag, h, "fixed")
                indexed = best_reference(summary, tag, h, "indexed")
                fixed_pts = fixed_pts + max(fixed["p90_shortfall_pct"], 0.0) / 100 * costs[metal] / price * 100
                indexed_pts = indexed_pts + max(indexed["p90_shortfall_pct"], 0.0) / 100 * costs[metal] / price * 100
                fixed_names.append(f"{tag} {fixed['reference']}")
                indexed_names.append(f"{tag} {indexed['reference']}")
                metal_cost = metal_cost + costs[metal]
            if fixed_pts <= tolerance_pts:
                advice = "fixed metal price is enough"
            else:
                advice = "metal escalation clause"
            rows.append({
                "product": product_id, "horizon_m": h,
                "metal_cost_pct_of_price": metal_cost / price * 100,
                "metal_margin_at_risk_fixed_pts": fixed_pts,
                "metal_margin_at_risk_indexed_pts": indexed_pts,
                "best_fixed": ", ".join(fixed_names),
                "best_indexed": ", ".join(indexed_names),
                "metal_only_advice": advice,
            })
    return pd.DataFrame(rows)


def run(origin_costs, prices=None, tolerance_pts=None, log=None):
    """Whole step: returns (summary, recommendation, spread)."""
    history = load_history(log)
    evaluation = evaluate_references(history)
    summary = summarise(evaluation)
    recommendation = recommend(summary, origin_costs, prices, tolerance_pts)
    spread = forward_spread(history)
    return summary, recommendation, spread
