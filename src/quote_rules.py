"""Quote rules: turn the RM cost outlook into ETO offer terms.

For a fixed-price period of h months (3 / 6 / 9), per product:
    price adjustment   expected RM cost change (P50) as % of the selling price
    risk buffer        extra cost if RM prices end at P90 instead of P50, % of price
    margin at risk     margin lost (pts) at P90 if we quote today's cost, no buffer
    mechanism          fixed price            if margin at risk <= tolerance
                       fixed price + buffer   if the buffer is small enough to stay competitive
                       indexation clause      otherwise
    indexation trigger BOM index move (vs quote date) that erodes `tolerance` pts of
                       margin; beyond it the RM cost change is passed through, both ways
    quote validity     longest h for which a fixed price (with or without buffer) is advised;
                       h runs from the quote to the metal purchase, so the offer itself can stay
                       open h minus the signature-to-purchase lag (offer_open_months)

All business inputs (price, tolerance, max buffer) are arguments, so the decision
tool can change them. Defaults come from config.
"""

import textwrap  # quote sheet layout

import pandas as pd  # tables

import config  # default business assumptions

MECHANISM_HEADLINES = {"fixed price": "firm price, no buffer needed",
                       "fixed price + buffer": "firm price with a risk buffer",
                       "indexation clause": "indexation clause"}


def rule_for_horizon(rm_cost_now, delta_p50, delta_p90, delta_p10, price, tolerance_pts, max_buffer_pct):
    """Quote terms for one product and one fixed-price horizon (all deltas in EUR)."""
    price_adjustment_pct = delta_p50 / price * 100
    risk_buffer_pct = max(delta_p90 - delta_p50, 0.0) / price * 100
    margin_at_risk_pts = max(delta_p90, 0.0) / price * 100
    downside_gain_pts = max(-delta_p10, 0.0) / price * 100

    if margin_at_risk_pts <= tolerance_pts:
        mechanism = "fixed price"
    elif risk_buffer_pct <= max_buffer_pct:
        mechanism = "fixed price + buffer"
    else:
        mechanism = "indexation clause"

    trigger_pct = tolerance_pts / 100 * price / rm_cost_now * 100

    # quoted price = list price + expected drift (+ buffer only when the price is fixed with a buffer)
    markup_pct = price_adjustment_pct
    if mechanism == "fixed price + buffer":
        markup_pct = markup_pct + risk_buffer_pct
    quoted_price = price * (1 + markup_pct / 100)

    return {
        "price_adjustment_pct": price_adjustment_pct,
        "risk_buffer_pct": risk_buffer_pct,
        "margin_at_risk_pts": margin_at_risk_pts,
        "downside_gain_pts": downside_gain_pts,
        "mechanism": mechanism,
        "indexation_trigger_pct": trigger_pct,
        "quoted_price_eur": quoted_price,
    }


def quote_rules(scenarios, prices=None, tolerance_pts=None, max_buffer_pct=None):
    """Quote-rule table: one row per product x horizon."""
    if prices is None:
        prices = config.UNIT_PRICE_EUR
    if tolerance_pts is None:
        tolerance_pts = config.MARGIN_TOLERANCE_PTS
    if max_buffer_pct is None:
        max_buffer_pct = config.MAX_BUFFER_PCT

    rows = []
    for (product_id, h), group in scenarios.groupby(["product", "horizon_m"], sort=False):
        deltas = {}
        for _, row in group.iterrows():
            deltas[row["scenario"]] = row["delta_eur"]
        rm_cost_now = float(group["rm_cost_now_eur"].iloc[0])
        rule = rule_for_horizon(rm_cost_now, deltas["baseline"], deltas["upside"], deltas["downside"],
                                prices[product_id], tolerance_pts, max_buffer_pct)
        rule.update({"product": product_id, "horizon_m": h, "price_eur": prices[product_id], "rm_cost_now_eur": rm_cost_now})
        rows.append(rule)
    table = pd.DataFrame(rows)

    validity = {}
    offer_open = {}
    for product_id, group in table.groupby("product", sort=False):
        fixed_ok = group[group["mechanism"] != "indexation clause"]["horizon_m"].tolist()
        validity[product_id] = validity_label(fixed_ok)
        offer_open[product_id] = offer_open_months(fixed_ok)
    quote_validity = []
    open_months = []
    for product_id in table["product"]:
        quote_validity.append(validity[product_id])
        open_months.append(offer_open[product_id])
    table["quote_validity"] = quote_validity
    table["offer_open_months"] = open_months

    columns = ["product", "horizon_m", "price_eur", "rm_cost_now_eur", "price_adjustment_pct", "risk_buffer_pct",
               "margin_at_risk_pts", "downside_gain_pts", "mechanism", "indexation_trigger_pct",
               "quoted_price_eur", "quote_validity", "offer_open_months"]
    return table[columns]


MECHANISM_SHORT = {"fixed price": "fixed", "fixed price + buffer": "fixed + buffer", "indexation clause": "clause"}


def assumption_grid(scenarios, prices=None, tolerances=(0.25, 0.5, 1.0), caps=(1.0, 1.5, 2.0)):
    """The quote rules for several margin tolerances and buffer caps: what changes if our assumptions change.

    One row per tolerance x cap x product: the mechanism at each horizon, the quote validity, the trigger.
    """
    rows = []
    for tolerance in tolerances:
        for cap in caps:
            table = quote_rules(scenarios, prices=prices, tolerance_pts=tolerance, max_buffer_pct=cap)
            for product_id, group in table.groupby("product", sort=False):
                row = {"tolerance_pts": tolerance, "buffer_cap_pct": cap, "product": product_id}
                for _, rule in group.iterrows():
                    row[f"{int(rule['horizon_m'])}_months"] = MECHANISM_SHORT[rule["mechanism"]]
                row["quote_validity"] = group["quote_validity"].iloc[0]
                row["indexation_trigger_pct"] = float(group["indexation_trigger_pct"].iloc[0])
                rows.append(row)
    return pd.DataFrame(rows)


def validity_label(fixed_horizons):
    """Quote validity: the longest horizon at a fixed price (with or without buffer), or index from day one."""
    if len(fixed_horizons) == 0:
        return "< 3 months: index from day one"
    return f"{int(max(fixed_horizons))} months"


def offer_open_months(fixed_horizons, lag_months=None):
    """How long the offer itself can stay open, in months (0 = index from day one).

    A fixed-price period runs from the quote to the purchase of the metal, which happens about
    config.METAL_PURCHASE_LAG_MONTHS after signature (an assumption). If the customer signs on the
    offer's last day, the offer can stay open the longest fixed-price horizon minus that lag.
    """
    if lag_months is None:
        lag_months = config.METAL_PURCHASE_LAG_MONTHS
    if len(fixed_horizons) == 0:
        return 0
    return max(int(max(fixed_horizons)) - lag_months, 0)


def unit_prices(scenarios, rules, forecasts):
    """Unit selling price per product and target month (2027 RMU unit pricing).

    price_pXX_eur: the price that keeps today's margin if raw materials end at P10 / P50 / P90 on the
    target month (the RM cost change passed through on today's selling price, an assumption).
    quoted_price_eur: the price the quote rule recommends (P50 adjustment, plus the buffer when the price is
    fixed with a buffer; with an indexation clause, the price then follows the BOM index beyond the trigger).
    """
    rows = []
    for _, rule in rules.iterrows():
        product = rule["product"]
        horizon = int(rule["horizon_m"])
        price = float(rule["price_eur"])
        group = scenarios[(scenarios["product"] == product) & (scenarios["horizon_m"] == horizon)]
        deltas = dict(zip(group["scenario"], group["delta_eur"]))
        target = forecasts[(forecasts["target_id"] == product) & (forecasts["horizon_m"] == horizon)]["target_month"]
        row = {"product": product, "horizon_m": horizon, "target_month": f"{pd.Timestamp(target.iloc[0]):%Y-%m}",
               "price_today_eur": price}
        for scenario in config.SCENARIOS:
            label = f"p{int(config.SCENARIOS[scenario] * 100)}"
            row[f"price_{label}_eur"] = price + float(deltas[scenario])
            row[f"change_{label}_pct"] = float(deltas[scenario]) / price * 100
        row["mechanism"] = rule["mechanism"]
        row["quoted_price_eur"] = float(rule["quoted_price_eur"])
        row["quoted_change_pct"] = (float(rule["quoted_price_eur"]) / price - 1.0) * 100
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_margin_table(scenarios, prices=None):
    """Margin impact (pts of price) per product x horizon x scenario if the price is fixed today."""
    if prices is None:
        prices = config.UNIT_PRICE_EUR
    table = scenarios.copy()
    impacts = []
    for _, row in table.iterrows():
        impacts.append(-row["delta_eur"] / prices[row["product"]] * 100 + 0.0)  # + 0.0 turns -0.0 into 0.0
    table["margin_impact_pts"] = impacts
    return table


def attach_metal_reference(rules, recommendation):
    """Add the LME reference the copper / aluminium content is priced on (src/lme_reference.py).

    Fixed-price mechanisms build the metal price on the best fixed reference;
    an indexation clause indexes the metal content on the best indexed reference.
    """
    columns = ["product", "horizon_m", "best_fixed", "best_indexed"]
    table = rules.merge(recommendation[columns], on=["product", "horizon_m"], how="left")
    references = []
    for _, row in table.iterrows():
        if row["mechanism"] == "indexation clause":
            references.append("index on " + row["best_indexed"])
        else:
            references.append("price on " + row["best_fixed"])
    table["metal_reference"] = references
    return table.drop(columns=["best_fixed", "best_indexed"])


def procurement_levers(drivers, prices=None, horizon=None):
    """Negotiation table: per product and material, EUR at risk and the lever to use.

    EUR at risk = material cost change P90 - P50 at the longest horizon (bottom-up),
    i.e. what a hedge or an indexed supply contract on that material would protect.
    """
    if prices is None:
        prices = config.UNIT_PRICE_EUR
    if horizon is None:
        horizon = max(config.HORIZONS)
    subset = drivers[drivers["horizon_m"] == horizon]
    rows = []
    for (product_id, material), group in subset.groupby(["product", "material"], sort=False):
        if material == "FLAT":
            continue
        by_scenario = {}
        for _, row in group.iterrows():
            by_scenario[row["scenario"]] = row
        at_risk = by_scenario["upside"]["delta_eur"] - by_scenario["baseline"]["delta_eur"]
        rows.append({
            "product": product_id, "material": material, "driver": by_scenario["baseline"]["driver"],
            "cost_share_pct": 0.0,
            "cost_now_eur": by_scenario["baseline"]["cost_now_eur"],
            "eur_at_risk_p90": at_risk,
            "margin_pts_at_risk": at_risk / prices[product_id] * 100,
            "lever": config.PROCUREMENT_LEVERS.get(material, ""),
        })
    table = pd.DataFrame(rows)
    for product_id in table["product"].unique():
        mask = table["product"] == product_id
        total_cost = drivers[(drivers["product"] == product_id) & (drivers["horizon_m"] == horizon)
                             & (drivers["scenario"] == "baseline")]["cost_now_eur"].sum()
        table.loc[mask, "cost_share_pct"] = table.loc[mask, "cost_now_eur"] / total_cost * 100
    table = table.sort_values(["product", "eur_at_risk_p90"], ascending=[True, False])
    return table.reset_index(drop=True)


def metal_reference_words(reference):
    """attach_metal_reference's code in plain words, for the decision tool and the quote sheet.

    "index on CU indexed_cash_m1, AL indexed_cash_m1" -> "Copper and aluminium indexed on the LME cash average of the
    month before delivery" (descriptions from config.LME_REFERENCES). Anything else is returned unchanged.
    """
    if not isinstance(reference, str) or " on " not in reference:
        return str(reference)
    names = {tag: name.lower() for name, tag in config.LME_METALS.items()}
    metals_by_code = {}
    for part in reference.split(" on ", 1)[1].split(", "):
        tag, _, code = part.partition(" ")
        metals_by_code.setdefault(code, []).append(names.get(tag, tag))
    pieces = []
    for code, metals in metals_by_code.items():
        kind, _, words = config.LME_REFERENCES.get(code, code).partition(": ")
        verb = "indexed on the" if kind == "indexed" else "priced on the"
        pieces.append(f"{' and '.join(metals)} {verb} {words or kind}")
    text = "; ".join(pieces)
    return text[:1].upper() + text[1:]


def advice_text(rule, horizon, tolerance_pts, lag_months=None):
    """The quote rule in plain words: the same sentence in the decision tool and in the quote sheet."""
    if lag_months is None:
        lag_months = config.METAL_PURCHASE_LAG_MONTHS
    open_months = int(rule["offer_open_months"])
    trigger = f"±{rule['indexation_trigger_pct']:.1f}%"
    if rule["mechanism"] == "indexation clause" and open_months > 0:
        return (f"Do not fix the price for {horizon} months. A firm price is safe for {rule['quote_validity']} at most "
                f"(the offer open {open_months} months, then about {lag_months} month to buy the metal). For longer, "
                f"add an indexation clause on the BOM cost index: the price changes if the index moves more than "
                f"{trigger} after the quote, up or down.")
    if rule["mechanism"] == "indexation clause":
        return (f"Do not fix the price in this setting: index from day one. The price changes if the BOM cost index "
                f"moves more than {trigger} after the quote, up or down.")
    if rule["mechanism"] == "fixed price + buffer":
        return (f"Fix the price for {horizon} months with a risk buffer of {rule['risk_buffer_pct']:.2f}% of the "
                f"price: it covers a 1-in-10 raw-material rise. The offer can stay open {open_months} months: the "
                f"metal is bought about {lag_months} month after signature.")
    return (f"Fix the price for {horizon} months: even a 1-in-10 raw-material rise stays within the "
            f"{tolerance_pts:.1f}-point margin tolerance, so no buffer is needed. The offer can stay open "
            f"{open_months} months: the metal is bought about {lag_months} month after signature.")


def quote_sheet(product_name, rule, product_rules, horizon, scenario, range_setting, price, tolerance_pts,
                max_buffer_pct, generated, lag_months=None):
    """One-page plain-text summary of a quote, to attach to an offer (decision tool download).

    rule: the quote_rules row of the chosen product and period; product_rules: that product's rows for every period.
    """
    if lag_months is None:
        lag_months = config.METAL_PURCHASE_LAG_MONTHS
    markup_pct = rule["quoted_price_eur"] / price * 100 - 100
    open_months = int(rule["offer_open_months"])
    if open_months > 0:
        firm = f"{rule['quote_validity']} (offer open {open_months} months + about {lag_months} month to buy the metal)"
    else:
        firm = "none: index from day one"
    if rule["mechanism"] == "fixed price + buffer":
        buffer = f"{rule['risk_buffer_pct']:.2f}% of the price, included in the price to quote"
    elif rule["mechanism"] == "indexation clause":
        buffer = (f"not used: {rule['risk_buffer_pct']:.2f}% would be needed to cover P90, above the "
                  f"{max_buffer_pct:.1f}% cap")
    else:
        buffer = "none needed"
    wrap = {"width": 100, "initial_indent": "  ", "subsequent_indent": "  "}
    headline = MECHANISM_HEADLINES.get(rule["mechanism"], rule["mechanism"]).upper()
    lines = [
        "RAW-MATERIAL QUOTE SHEET",
        f"{product_name} · {horizon}-month fixed-price period",
        f"Generated {generated} from the forecast of {config.ORIGIN} ({scenario} scenario, {range_setting} ranges)",
        "Confidential: built on Schneider's internal bill of materials and licensed price data.",
        "",
        f"QUOTE RULE: {headline}",
        f"  Price to quote       {rule['quoted_price_eur']:,.0f} EUR ({markup_pct:+.2f}% vs list price {price:,.0f} EUR)",
        f"  Firm price safe for  {firm}",
        f"  Indexation trigger   ±{rule['indexation_trigger_pct']:.1f}% move of the BOM cost index after the quote, "
        "up or down",
        f"  Risk buffer          {buffer}",
        f"  Metal reference      {metal_reference_words(rule['metal_reference'])}",
        "",
        "IN PLAIN WORDS",
        *textwrap.wrap(advice_text(rule, horizon, tolerance_pts, lag_months), **wrap),
        "",
        "RULES FOR EVERY FIXED-PRICE PERIOD",
        f"  {'Period':<11}{'Rule':<23}{'P50 adj.':>9}{'Buffer to P90':>15}{'Trigger':>10}{'Quote price':>15}",
    ]
    for _, row in product_rules.sort_values("horizon_m").iterrows():
        trigger = f"±{row['indexation_trigger_pct']:.1f}%"
        lines.append(f"  {str(int(row['horizon_m'])) + ' months':<11}{row['mechanism']:<23}"
                     f"{row['price_adjustment_pct']:>+8.2f}%{row['risk_buffer_pct']:>14.2f}%{trigger:>10}"
                     f"{row['quoted_price_eur']:>11,.0f} EUR")
    lines += [
        "",
        "ASSUMPTIONS",
        *textwrap.wrap(f"Selling price {price:,.0f} EUR (synthetic benchmark by default: replace it with the real "
                       f"offer price); margin loss accepted without a clause {tolerance_pts:.1f} pt of price; "
                       f"largest competitive buffer {max_buffer_pct:.1f}% of price; metal bought about {lag_months} "
                       "month after signature; raw-material content only (conversion, labour and bought-in parts "
                       "held stable).", **wrap),
    ]
    return "\n".join(lines) + "\n"
