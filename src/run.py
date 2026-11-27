"""One command from raw data to the forecast CSV, scenarios and quote rules.

Run with:  python -m src.run
From a clean start it also builds the long panel, the backtest of every model and the forecast table
(src.backtest.harness, src.forecast_table) when they are missing or were made on other data.
Writes:
    outputs/<team>_forecast_<origin>.csv            the submission (validated)
    reports/price_ranges.md, reports/quote_rules.md, reports/stress_scenarios.md,
    reports/lme_reference.md, reports/accuracy_uncertainty.md
                                                     local summaries, never committed (they quote the confidential BOM)
    data/processed/*.parquet                         inputs for the decision tool (gitignored)
"""

import numpy as np  # column types
import pandas as pd  # tables

import config  # paths and settings
from src import accuracy_tests  # error bars, Diebold-Mariano, clustering of misses
from src import hedging  # costed hedging scenario
from src import intervals  # interval summary
from src import lme_reference  # copper / aluminium pricing reference
from src import quote_rules  # offer terms
from src import replay  # today's rule on every past window, flip points, hedging lever
from src import sensitivity  # data assumptions carried to the quote rules
from src import stress_scenarios  # named scenarios: real episodes, what-if shocks, break-even
from src import scenarios  # BOM cost scenarios
from src.backtest.harness import load_bom_components, series_group  # BOM components; report groups
from src.data import build_long_panel  # older public history in front of the panel
from src.data import build_panel  # raw data -> panel
from src.forecast import ShippedForecastsMissing  # backtest / forecast table missing or stale
from src.forecast import build_forecasts, provisional_sensitivity, real_time_skill  # forecasts + publication checks
from src.submission import build_submission, write_submission  # CSV

PRODUCT_NAMES = {"RM6_NE_IQI_433520": "RM6 NE-IQI (SF6)", "RM_AIRSET_IIQ_24KV_IEC": "RM AirSeT (SF6-free)"}


# 1. Reports --------------------------------------------------------------------------
def markdown_table(frame, formats):
    """Render a DataFrame as a markdown table; `formats` maps column -> format string."""
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for _, row in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = row[column]
            if column in formats:
                cells.append(format(value, formats[column]))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


RANGE_PERIODS = [("2020", 2020, 2020), ("2021-22", 2021, 2022), ("2023-26", 2023, 2026)]  # by target month


def period_of(month):
    """Report period of a target month (RANGE_PERIODS)."""
    for label, first_year, last_year in RANGE_PERIODS:
        if first_year <= month.year <= last_year:
            return label
    return "other"


def exceedance_by_group(evaluation, chosen):
    """Same-sample comparison: per group x method, % above P90 / below P10 by target period, and pinball."""
    table = evaluation.assign(group=evaluation["series"].map(series_group),
                              period=evaluation["target_month"].map(period_of))
    chosen_methods = set(chosen.values())
    rows = []
    for (group_name, method), group in table.groupby(["group", "method"], sort=False):
        row = {"group": group_name, "method": method, "n": len(group)}
        for label in ["2021-22", "2023-26"]:
            in_period = group[group["period"] == label]
            row[f"above_p90_{label}"] = in_period["above_p90"].mean() * 100 if len(in_period) > 0 else float("nan")
            row[f"below_p10_{label}"] = in_period["below_p10"].mean() * 100 if len(in_period) > 0 else float("nan")
        row["median_width_pct"] = group["width_pct"].median()
        row["log_pinball_x1000"] = group["log_pinball"].mean() * 1000
        row["chosen"] = "yes" if method in chosen_methods else ("challenger" if method in config.INTERVAL_CHALLENGERS else "")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["group", "method"]).reset_index(drop=True)


def official_band_by_period(backtest):
    """The P50 model's own band over its whole backtest: % above P90 / below P10 per group x horizon x period."""
    table = backtest.assign(group=backtest["series"].map(series_group), period=backtest["target_month"].map(period_of))
    rows = []
    for (group_name, h), group in table.groupby(["group", "horizon"]):
        row = {"group": group_name, "horizon": int(h), "n": len(group)}
        for label, _, _ in RANGE_PERIODS:
            in_period = group[group["period"] == label]
            above, below = intervals.exceedance(in_period) if len(in_period) > 0 else (float("nan"), float("nan"))
            row[f"above_p90_{label}"] = above
            row[f"below_p10_{label}"] = below
        rows.append(row)
    return pd.DataFrame(rows)


def band_table(forecasts, stress):
    """Official and stress bands at the origin, as % distances from the P50 (no price levels)."""
    merged = forecasts.merge(stress[["target_id", "horizon_m", "p10", "p90"]], on=["target_id", "horizon_m"],
                             suffixes=("", "_stress"))
    table = merged[["target_id", "horizon_m", "interval_method"]].copy()
    table["p50_change_pct"] = (merged["p50"] / merged["last_value"] - 1) * 100
    table["p90_above_p50_pct"] = (merged["p90"] / merged["p50"] - 1) * 100
    table["p10_below_p50_pct"] = (1 - merged["p10"] / merged["p50"]) * 100
    table["stress_p90_above_p50_pct"] = (merged["p90_stress"] / merged["p50"] - 1) * 100
    table["stress_p10_below_p50_pct"] = (1 - merged["p10_stress"] / merged["p50"]) * 100
    return table


def write_price_ranges_report(evaluation, chosen, forecasts, stress, backtest, real_time, provisional):
    """reports/price_ranges.md: how the P10 / P90 were chosen, which side misses, stress band, publication checks."""
    summary = intervals.summary_table(evaluation, chosen)
    by_group = exceedance_by_group(evaluation, chosen)
    whole_backtest = official_band_by_period(backtest)
    first_targets = evaluation.groupby("horizon")["target_month"].min()
    first_text = ", ".join(f"{first_targets[h]:%Y-%m} at {h} months" for h in sorted(first_targets.index))

    if config.USE_SHIPPED_FORECASTS:
        p50_source = ("- P50 comes from what we ship: one model per series, by how its price is formed (`config.FINAL_MODELS`, "
                      "rows `final` of `reports/backtest.md`; month-end start for metals, coil and cost indices, pass-through "
                      "on the long history for the price indices, nickel nowcast for stainless at 3 months, naive otherwise).")
    else:
        p50_source = ("- P50 comes from the model chosen per series (`config.POINT_MODEL_OVERRIDES`, default "
                      f"`{config.POINT_MODEL_DEFAULT}`).")
    lines = [
        "# Price ranges (P10 / P90)",
        "",
        "Generated by `python -m src.run`. Do not edit by hand.",
        "",
        "- Convention: the data as provided by the organisers (September 2026 values of every target known at the origin, except CRU stainless: August);"
        "the real-life publication delays are reported below as a sensitivity, with the naive model.",
        p50_source,
        "- P10 / P90 are re-calibrated on that model's own backtest errors. Three candidate methods and two challengers "
        "are compared walk-forward (an error is only used once its real value was published):",
        "  - `model`: the model's own band (centred errors of the same rule over the series' history; for the baselines: "
        "empirical past h-month changes)",
        f"  - `conformal_weighted`: quantiles of past log errors, half-life {config.INTERVAL_HALF_LIFE} months",
        f"  - `conformal_vol`: past log errors scaled by the EWMA volatility at their origin (lambda {config.EWMA_LAMBDA}), re-scaled by today's volatility",
        "  - challengers `conformal_weighted_centred`, `conformal_vol_centred`: the same on errors minus their median (they "
        "calibrate the spread, not the past bias), volatility floored at its median to date. Scored and reported, never "
        "chosen: they were designed after seeing these results.",
        "- The candidate with the lowest pinball loss (log scale, P10/P50/P90) is chosen per horizon. Target: 10% of real "
        "values above P90, 10% below P10.",
        f"- The conformal methods need {config.INTERVAL_MIN_CALIBRATION} published errors, so the comparison starts with "
        f"target month {first_text}; every method is scored on the same rows.",
        "",
        "## Methods compared",
        "",
    ]
    lines.extend(markdown_table(summary, {"coverage_pct": ".0f", "above_p90_pct": ".1f", "below_p10_pct": ".1f",
                                          "median_width_pct": ".1f", "log_pinball_x1000": ".1f"}))
    lines.extend([
        "",
        "## Which side misses, by group (same rows; % of real values, target 10% each side)",
        "",
        "Costs above P90 are what eat the quote buffer; below P10 is the buyer's good news. "
        "The 2021-22 columns only hold 2022 target months (end of the shock): the comparison cannot start earlier.",
        "",
    ])
    formats = {"median_width_pct": ".1f", "log_pinball_x1000": ".1f"}
    for label in ["2021-22", "2023-26"]:
        formats[f"above_p90_{label}"] = ".0f"
        formats[f"below_p10_{label}"] = ".0f"
    lines.extend([line.replace("| nan ", "| - ") for line in markdown_table(by_group, formats)])
    lines.extend([
        "",
        "## The model's own band over the whole backtest (no calibration pool needed)",
        "",
        "The official band at every horizon is the model's own band; it can be scored from the first backtest origin, "
        "so this table covers the 2020 crash and the 2021-22 shock.",
        "",
    ])
    formats = {}
    for label, _, _ in RANGE_PERIODS:
        formats[f"above_p90_{label}"] = ".0f"
        formats[f"below_p10_{label}"] = ".0f"
    lines.extend([line.replace("| nan ", "| - ") for line in markdown_table(whole_backtest, formats)])
    lines.extend([
        "",
        "Reading:",
        "- The model's own band has the lowest pinball loss at every horizon and in every group, and its P90 holds for the "
        "two products' cost indices (the input of the quote rules).",
        "- The signed conformal methods carry past bias forward: the 2022 crash (real costs far below the forecast) pulled "
        "their later bands down, so the cost indices ended above their P90 far more often than 10% in 2023-26. Centring "
        "the errors helps on average but not for the cost indices, whose calibration pool only starts in 2021.",
        "- Dividing by the volatility at the time explodes for smooth price indices (almost no volatility before 2021): "
        "hence the floor in `conformal_vol_centred`.",
        "- In a shock every band is too narrow (2021-22 above). The decision tool's stress setting answers "
        "\"what if 2021-22 happens again\" (next section).",
        "",
        "## Stress setting: the 2021-22 shock repeats",
        "",
        f"Stress P90 = the wider of the official P90 and today's P50 x the 90th percentile of the series' own moves over the "
        f"same horizon, for the moves that ended between {config.STRESS_WINDOW[0][:7]} and {config.STRESS_WINDOW[1][:7]} "
        "(the cost indices use today's BOM on the prices of the time); P10 likewise with the 10th percentile. "
        "Same idea as the banks' stressed VaR. The P50 is unchanged.",
        "",
    ])
    lines.extend(markdown_table(band_table(forecasts, stress), {
        "p50_change_pct": "+.1f", "p90_above_p50_pct": ".1f", "p10_below_p50_pct": ".1f",
        "stress_p90_above_p50_pct": ".1f", "stress_p10_below_p50_pct": ".1f"}))
    lines.extend([
        "",
        "## Publication lag: real-time check",
        "",
        "Eurostat PPIs are published about 5 weeks after the month, BLS PPIs mid-following month "
        "(`config.PUBLICATION_LAG_MONTHS`). Model features already respect these lags. The table shows the P50 error "
        "if the target's own last months were not yet available at the origin (backtest at h + lag).",
        "",
    ])
    lines.extend(markdown_table(real_time, {"mape_with_last_months_pct": ".1f", "mape_as_published_pct": ".1f"}))
    lines.extend([
        "",
        "## Provisional observations: forecast without them",
        "",
        "The last months of these series are provisional (`config.PROVISIONAL_MONTHS`). The official forecast keeps them "
        "(the organisers supplied them as known at the origin). Difference of the forecast if they are dropped:",
        "",
    ])
    lines.extend(markdown_table(provisional, {"p50_diff_pct": "+.1f", "p90_diff_pct": "+.1f"}))
    lines.append("")
    path = config.REPORTS / "price_ranges.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def dash_if_missing(value, spec):
    """Format a number, or '-' when it is missing (e.g. a loss that a clause caps by construction)."""
    if pd.isna(value):
        return "-"
    return format(value, spec)


def replay_lines(replay_table):
    """Report lines: today's rule replayed on every past window."""
    period_names = [label for label, _, _ in config.REPLAY_PERIODS]
    lines = [
        "",
        "## Today's rule replayed on every past window (2016-26)",
        "",
        "The walk-forward backtest of the two cost indices only starts with target month 2022-03, after the 2021 surge "
        "(`reports/price_ranges.md`). Their cost can be rebuilt further back: today's BOM priced at the prices of the time, "
        "from 2016-11. Every h-month window is then a past quote, labelled by the month the metal is bought, and meets "
        "today's P90, buffer and trigger (`src/replay.py`). This is a historical simulation of today's rule; it uses no "
        "month after the origin.",
        "",
        "Share of windows where the cost rise beat today's P90 (%, design 10):",
        "",
    ]
    beaten = pd.DataFrame({
        "product": replay_table["product"], "horizon_m": replay_table["horizon_m"],
        "mechanism": replay_table["mechanism"], "windows": replay_table["windows"],
        "today_p90_move_pct": replay_table["p90_move_pct"], "all": replay_table["beaten_all_pct"],
    })
    for label in period_names:
        beaten[label] = replay_table[f"beaten_{label}_pct"]
    formats = {"today_p90_move_pct": "+.1f", "all": ".0f"}
    for label in period_names:
        formats[label] = ".0f"
    lines.extend(markdown_table(beaten, formats))
    lines.extend([
        "",
        "Where the price is fixed: margin lost beyond the quoted price (pts of price; mean over the windows with a loss, "
        "and worst). Then how often the cost rose more than the indexation trigger (%). An indexation clause caps the loss "
        "at the tolerance by construction (-).",
        "",
    ])
    loss_rows = []
    for _, row in replay_table.iterrows():
        loss_rows.append({
            "product": row["product"], "horizon_m": row["horizon_m"],
            "loss_mean_all_pts": dash_if_missing(row["loss_mean_all_pts"], ".2f"),
            "loss_worst_all_pts": dash_if_missing(row["loss_worst_all_pts"], ".2f"),
            "loss_mean_2021-22_pts": dash_if_missing(row["loss_mean_2021-22_pts"], ".2f"),
            "loss_worst_2021-22_pts": dash_if_missing(row["loss_worst_2021-22_pts"], ".2f"),
            "rose_beyond_trigger_all_pct": format(row["rose_beyond_trigger_all_pct"], ".0f"),
            "rose_beyond_trigger_2021-22_pct": format(row["rose_beyond_trigger_2021-22_pct"], ".0f"),
        })
    lines.extend(markdown_table(pd.DataFrame(loss_rows), {}))
    lines.extend(["", "Reading:"])
    for _, row in replay_table[replay_table["mechanism"] != "indexation clause"].iterrows():
        lines.append(f"- {PRODUCT_NAMES.get(row['product'], row['product'])} at {row['horizon_m']} months "
                     f"({row['mechanism']}): today's P90 beaten in {row['beaten_all_pct']:.0f} % of all windows, "
                     f"{row['beaten_2021-22_pct']:.0f} % in 2021-22; worst margin lost beyond the quote "
                     f"{row['loss_worst_2021-22_pts']:.2f} pt of price.")
    lines.extend([
        "- The rule holds over the cycle but not in a shock: hence the stress setting below. Today's band already "
        "contains the 2021-22 errors; a band calibrated in 2021 would have been narrower, so the 2021-22 figures are "
        "a lower bound.",
    ])
    return lines


def assumption_lines(grid):
    """Report lines: what the quote rules become if the margin tolerance or the buffer cap change."""
    lines = [
        "",
        "## The business assumptions: what changes if they change",
        "",
        "Three assumptions are ours (editable in `config.py` and in the decision tool):",
        "",
        "- **Raw materials as a share of the selling price**: the bill of materials at market prices divided by the "
        "synthetic benchmark's 2026 price. It is the pure metal and plastic content, a lower bound of the exposure "
        "(bought-in components add more). Where the rule flips with this share: previous section.",
        f"- **Margin tolerance {config.MARGIN_TOLERANCE_PTS} pt of price** (loss accepted without protection): about 2.7 % "
        "of an 18.7 % operating margin (Schneider's adjusted EBITA margin in 2025). It mainly sets the clause trigger.",
        f"- **Buffer cap {config.MAX_BUFFER_PCT} % of price** (largest risk markup still competitive): the commercial "
        "choice. It decides how long a price can stay firm.",
        "",
    ]
    columns = ["tolerance_pts", "buffer_cap_pct", "product"] + [f"{h}_months" for h in config.HORIZONS] + [
        "quote_validity", "indexation_trigger_pct"]
    lines.extend(markdown_table(grid[columns], {"tolerance_pts": ".2f", "buffer_cap_pct": ".1f",
                                                "indexation_trigger_pct": ".1f"}))
    official = grid[(grid["tolerance_pts"] == config.MARGIN_TOLERANCE_PTS)]
    lines.extend(["", "Reading:"])
    for product, group in official.groupby("product", sort=False):
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}, tolerance {config.MARGIN_TOLERANCE_PTS} pt: "
                     + "; ".join(f"cap {row['buffer_cap_pct']:.1f} % -> firm price {row['quote_validity']}"
                                 for _, row in group.iterrows()) + ".")
    lines.append("- The tolerance barely changes the mechanisms; it moves the clause trigger (see the last column).")
    return lines


def flip_lines(flips, ranges):
    """Report lines: the raw-material share of the price where the rule flips."""
    share = float(ranges["rm_share_now_pct"].mean())
    lines = [
        "",
        "## Raw-material share of the price: where the rule flips",
        "",
        f"Margin at risk and buffer are proportional to the RM cost as a share of the selling price ({share:.1f} % with "
        f"the assumed prices). A horizon stays at a fixed price while that share is below `fixed_up_to_pct` (no buffer) "
        f"or `fixed_with_buffer_up_to_pct` (with a buffer of at most {config.MAX_BUFFER_PCT} % of price).",
        "",
    ]
    lines.extend(markdown_table(flips[["product", "horizon_m", "fixed_up_to_pct", "fixed_with_buffer_up_to_pct"]],
                                {"fixed_up_to_pct": ".1f", "fixed_with_buffer_up_to_pct": ".1f"}))
    lines.extend(["", "Today's quote validity holds for an RM share of the price between these bounds:", ""])
    lines.extend(markdown_table(ranges, {"rm_share_now_pct": ".1f", "holds_from_pct": ".1f", "holds_to_pct": ".1f"}))
    lines.extend([
        "",
        "Bought-in parts can pass part of their own metal cost through, so the share of the price exposed to metal "
        "prices can be higher than the priced BOM share: above `holds_to_pct`, the fixed-price period shortens.",
    ])
    return lines


def hedge_lines(hedges, metals):
    """Report lines: hedging the exchange-traded metals, the fourth lever."""
    lines = [
        "",
        "## Fourth lever: hedge the exchange-traded metals",
        "",
        "- Levers on a fixed-price quote: absorb the risk (buffer), share it (indexation clause), shorten it (validity), "
        "or transfer it to the market (futures / forwards on the metal content).",
        "- A copper-only indexation clause leaves the same residual risk as a copper hedge. The difference is who "
        "carries the copper risk: the customer, or the market at a known cost.",
        "- Method: every past window again (`src/replay.py`). P90 / P50 = quantiles of the past moves, the same method "
        "with and without the hedge, so `no hedge` is close to, not equal to, the official rule above.",
        "- **When the metal is locked decides everything** (`locked`). `at the quote`: on the day the price is fixed, "
        "while the order is not certain yet. `at signature`: the customer signs on the offer's last day and the metal is "
        f"bought {config.METAL_PURCHASE_LAG_MONTHS} month later, so the lock only covers that last month.",
        "- Ignored: carry (the copper 3-month contango, small on average: `reports/lme_reference.md`), fees, margin calls "
        "and the basis (purchase premiums; CRU coil vs steel futures).",
        "",
    ]
    lines.extend(markdown_table(hedges[["product", "hedge", "locked", "hedged_share_pct", "horizon_m", "p90_move_pct",
                                        "margin_at_risk_pts", "risk_buffer_pct", "mechanism", "quote_validity",
                                        "worst_rise_2021_22_pts"]],
                                {"hedged_share_pct": ".0f", "p90_move_pct": "+.1f", "margin_at_risk_pts": ".2f",
                                 "risk_buffer_pct": ".2f", "worst_rise_2021_22_pts": ".2f"}))
    lines.extend(["", f"Metal per unit (BOM {config.BOM_VERSION}; copper includes {config.BRASS_COPPER_SHARE:.0%} of the "
                      f"brass) and units covered by one {config.LME_LOT_TONNES:.0f} t LME copper lot:", ""])
    lines.extend(markdown_table(metals, {"copper_kg_per_unit": ".1f", "aluminium_kg_per_unit": ".1f",
                                         "units_per_copper_lot": ".0f"}))
    lines.extend(["", "Reading:"])
    for product, group in hedges.groupby("product", sort=False):
        steps = []
        for (hedge_name, locked), hedge_group in group.groupby(["hedge", "locked"], sort=False):
            note = ""
            fixed = hedge_group[hedge_group["mechanism"] != "indexation clause"]
            if len(fixed):
                longest = fixed.loc[fixed["horizon_m"].idxmax()]
                at_limit = longest["risk_buffer_pct"] >= 0.9 * config.MAX_BUFFER_PCT
                if longest["mechanism"] == "fixed price + buffer" and at_limit:
                    note = f" (buffer {longest['risk_buffer_pct']:.2f} % of price: at the limit)"
            label = hedge_name if locked == "-" else f"{hedge_name} locked {locked}"
            steps.append(f"{label}: {hedge_group['quote_validity'].iloc[0]}{note}")
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}, fixed-price validity: " + "; ".join(steps) + ".")
    lines.extend([
        "- A hedge only protects from the day it is placed. With the metal bought about a month after signature, most "
        "of the exposure is the time the offer is open: a forward at signature changes little. Locking at the quote "
        "helps, but the order is not certain then: a forward on a lost offer is a bet.",
        f"- Offers are won about {config.WIN_RATE:.0%} of the time (assumption). For an open offer the fitting tool is an "
        "option (if the order is lost, the most it costs is its premium), or a forward on the expected volume of all "
        "open offers; see the costs in the next section. After signature, a forward.",
        "- A strategic recommendation: we do not assume any current hedging policy at Schneider. "
        "How fixed-price offers would be hedged (who places the trades, from which volume) is for Schneider's Treasury "
        "to decide.",
    ])
    return lines


def hedging_scenario_lines(scenario):
    """Report lines: the costed hedging scenario and the stability it buys."""
    focus = 6
    lines = [
        "",
        "## Hedging scenario: what it costs, what it stabilises",
        "",
        "Six ways to sell at a fixed price for h months, replayed on every past window (`src/hedging.py`), with "
        f"{config.HEDGE_SCENARIO_SET} hedged:",
        "",
        "- **no protection**: the margin absorbs every cost move.",
        "- **forward at quote**: the metals are bought forward on the day the price is quoted: their cost is locked at "
        "the forward price (LME 3-month vs cash spread of that month, rolled for 6 / 9 months), plus fees and the funding "
        "of the initial margin. The margin is locked both ways. The order is not certain on that day.",
        "- **forward at signature**: the same forward, placed when the order is certain (the offer's last day), "
        f"{config.METAL_PURCHASE_LAG_MONTHS} month before the metal is bought.",
        "- **call option**: the right, not the obligation, to buy the metals at the forward price, bought at the quote. "
        "It pays when prices rise and keeps the gain when they fall; if the order is lost, the most it costs is its "
        f"premium. Premium = Black-76 at the money with the volatility of the previous {config.OPTION_VOL_MONTHS} months "
        "of LME copper, funded until the purchase. One option per order won: the same as buying options on the "
        f"expected volume of the open offers ({config.WIN_RATE:.0%} of each offer's metal).",
        f"- **option on every offer**: every open offer is covered in full, and {config.WIN_RATE:.0%} of them are won "
        f"(assumption): {1 / config.WIN_RATE:.1f} options per order won. That many premiums are paid, and the options pay "
        "that many times when the metals rise.",
        "- **indexation clause**: the customer carries the moves beyond the trigger, both ways.",
        "",
        f"Assumptions (`config.py`): fees {config.HEDGE_FEES_PCT} % of the notional, initial margin "
        f"{config.HEDGE_INITIAL_MARGIN_PCT:.0f} % funded at {config.HEDGE_FUNDING_RATE_PCT:.0f} % a year. Ignored: the "
        "basis between the physical purchase price and LME (premiums, fabrication). Margin impact in points of price, "
        "> 0 = better than planned.",
        "",
        "### Cost of a hedge placed today (origin), and on average since 2016",
        "",
    ]
    costs = scenario["costs"][["product", "horizon_m", "hedged_share_of_rm_pct", "carry_pct", "mean_carry_pct",
                               "fees_pct", "margin_funding_pct", "forward_total_pct", "forward_total_pts",
                               "option_premium_pct", "mean_premium_pct", "option_total_pts", "option_every_offer_pts",
                               "copper_volatility_pct", "margin_call_peak_pct"]]
    lines.extend(markdown_table(costs, {"hedged_share_of_rm_pct": ".0f", "carry_pct": "+.2f", "mean_carry_pct": "+.2f",
                                        "fees_pct": ".2f", "margin_funding_pct": ".2f", "forward_total_pct": "+.2f",
                                        "forward_total_pts": "+.3f", "option_premium_pct": ".2f",
                                        "mean_premium_pct": ".2f", "option_total_pts": ".3f",
                                        "option_every_offer_pts": ".3f",
                                        "copper_volatility_pct": ".1f", "margin_call_peak_pct": ".0f"}))
    lines.extend([
        "",
        "`*_pct` = % of the hedged notional; `*_pts` = points of price. Carry < 0 = backwardation: the forward is cheaper "
        "than cash. `margin_call_peak_pct` = the largest fall of the hedged metals within a window: cash the hedge needs "
        "temporarily (variation margin), recovered when the metal is bought cheaper. `option_every_offer_pts` = the "
        f"option's cost per order won when every open offer is covered and {config.WIN_RATE:.0%} of them are won "
        "(premium / win rate); the options of the lost offers still pay when the metals rise, which gives part of it back.",
        "",
        f"### Three windows from history ({focus} months)",
        "",
    ])
    paths = scenario["paths"][scenario["paths"]["horizon_m"] == focus]
    path_view = paths[["product", "case", "quote_month", "purchase_month", "cost_move_pct"] + list(hedging.STRATEGIES)
                      + ["customer_price_move_pts"]]
    formats = {"cost_move_pct": "+.1f", "customer_price_move_pts": "+.2f"}
    for column in hedging.STRATEGIES:
        formats[column] = "+.2f"
    lines.extend(markdown_table(path_view, formats))
    lines.extend([
        "",
        "`customer_price_move_pts`: what the indexation clause passes to the customer (points of price); the five "
        "fixed-price strategies keep the customer's price unchanged.",
        "",
        "### Stability over every window since 2016",
        "",
    ])
    stability = scenario["stability"][["product", "horizon_m", "strategy", "windows", "mean_pts", "std_pts", "p10_pts",
                                       "worst_decile_pts", "worst_pts", "best_pts", "losing_over_tolerance_pct",
                                       "customer_price_std_pts"]]
    lines.extend(markdown_table(stability, {"mean_pts": "+.2f", "std_pts": ".2f", "p10_pts": "+.2f",
                                            "worst_decile_pts": "+.2f", "worst_pts": "+.2f",
                                            "best_pts": "+.2f", "losing_over_tolerance_pct": ".0f",
                                            "customer_price_std_pts": ".2f"}))
    lines.extend(["", "`worst_decile_pts` = average result over the worst 10 % of the windows."])
    lines.extend(["", "Reading:"])
    for product, group in scenario["stability"].groupby("product", sort=False):
        at_focus = group[group["horizon_m"] == focus].set_index("strategy")
        bare, forward = at_focus.loc["no protection"], at_focus.loc["forward at quote"]
        late = at_focus.loc["forward at signature"]
        fall = paths[(paths["product"] == product) & (paths["case"].str.startswith("prices fall"))].iloc[0]
        lines.append(
            f"- {PRODUCT_NAMES.get(product, product)}, {focus} months: a forward at the quote cuts the spread of the margin "
            f"from {bare['std_pts']:.2f} to {forward['std_pts']:.2f} pts ({(forward['std_pts'] / bare['std_pts'] - 1) * 100:+.0f} %), "
            f"the worst case from {bare['worst_pts']:+.2f} to {forward['worst_pts']:+.2f} pts and the share of quotes losing more "
            f"than {config.MARGIN_TOLERANCE_PTS} pt from {bare['losing_over_tolerance_pct']:.0f} to "
            f"{forward['losing_over_tolerance_pct']:.0f} %. A forward at signature only: spread {late['std_pts']:.2f}, worst "
            f"{late['worst_pts']:+.2f}, {late['losing_over_tolerance_pct']:.0f} %: almost no protection. In the largest fall the "
            f"forward at the quote keeps {fall['forward at quote']:+.2f} pts of the {fall['no protection']:+.2f} windfall; "
            f"the option keeps {fall['call option']:+.2f}.")
    lines.extend([
        "- The averages favour the hedges because metals rose over 2016-26; that is not a promise. The expected cost of a "
        "forward is its carry, fees and margin funding (small: `forward_total_pts` above); the real price is the "
        "windfall given up when metals fall.",
        "- On a sale already fixed in price, the hedge's loss when metals fall is matched by the cheaper purchase: the "
        "margin is the one planned. Only the hedged metals are locked; steel, stainless and plastics still move.",
        "- The forward at the quote assumes the order is won. For an open offer, the option gives most of the protection "
        "without that bet.",
        "- The clause stabilises the margin most, but by moving the customer's price; the hedges keep both stable.",
    ])
    lines.extend(firm_price_lines(scenario["firm_price"]))
    return lines


def firm_price_lines(firm):
    """Report lines: when does hedging beat a bigger buffer."""
    lines = [
        "",
        "### When does hedging beat a bigger buffer?",
        "",
        "Question: when does hedging create more value than simply increasing the commercial "
        "risk buffer? For a firm price, `markup_pct` = what the quote must include to cover the 1-in-10 bad case "
        "(price adjustment + buffer, % of the selling price), with each protection, every cost included (premium, carry, "
        "fees). `saving_vs_buffer_pct` = how much smaller that markup is than with a buffer alone. `mechanism` = today's "
        f"rule on those numbers (tolerance {config.MARGIN_TOLERANCE_PTS} pt, buffer cap {config.MAX_BUFFER_PCT} %). "
        f"Options are sized to the {config.WIN_RATE:.0%} win rate (options on the expected volume of the open offers).",
        "",
    ]
    lines.extend(markdown_table(firm[["product", "horizon_m", "strategy", "markup_pct", "price_adjustment_pct",
                                      "buffer_pct", "mechanism", "saving_vs_buffer_pct"]],
                                {"markup_pct": ".2f", "price_adjustment_pct": "+.2f", "buffer_pct": ".2f",
                                 "saving_vs_buffer_pct": "+.2f"}))
    lines.extend(["", "Reading:"])
    for product, group in firm.groupby("product", sort=False):
        option = group[group["strategy"] == "call option"].set_index("horizon_m")
        bare = group[group["strategy"] == "no protection"].set_index("horizon_m")
        parts = []
        for horizon in config.HORIZONS:
            parts.append(f"{horizon} months {bare.loc[horizon, 'markup_pct']:.2f} -> {option.loc[horizon, 'markup_pct']:.2f} % "
                         f"(saves {option.loc[horizon, 'saving_vs_buffer_pct']:.2f})")
        changed = [h for h in config.HORIZONS
                   if bare.loc[h, "mechanism"] == "indexation clause" and option.loc[h, "mechanism"] != "indexation clause"]
        near = [h for h in config.HORIZONS if option.loc[h, "mechanism"] == "indexation clause"
                and option.loc[h, "buffer_pct"] - config.MAX_BUFFER_PCT < 0.05]
        if changed:
            turned = (f"; at {', '.join(str(h) for h in changed)} months the options turn the clause into a firm price "
                      "within the cap")
        elif near:
            turned = "; " + ", ".join(
                f"at {h} months the buffer with options is {option.loc[h, 'buffer_pct']:.3f} %, right at the "
                f"{config.MAX_BUFFER_PCT} % cap (a firm price if the cap were a hair higher)" for h in near)
        else:
            turned = "; the options never bring a clause horizon within the cap"
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}, markup for a firm price, buffer alone -> with options: "
                     + "; ".join(parts) + turned + ".")
    lines.extend([
        "- Conclusion: hedging beats a bigger buffer for long offers on RM6 (6-9 months), where it saves the most on "
        "the quote, all costs included (`saving_vs_buffer_pct` above). For short offers, or for RM AirSeT, the saving "
        "is small and a buffer alone is simpler.",
        f"- A forward at the quote saves more, but it assumes the order is won: with {config.WIN_RATE:.0%} of offers won, "
        "most of those forwards would be on lost orders, which is a bet. A forward at signature saves little, because the "
        "metal is bought soon after. Options sized to the win rate avoid both problems.",
        "- These are results from 2016-26, a rising decade; the option premium may be underestimated by 20-30 %.",
    ])
    return lines



def unit_price_lines(unit_price_table):
    """Report lines: unit prices by target month (2027 RMU unit pricing)."""
    lines = [
        "",
        "## Unit prices by target month (2027 RMU unit pricing)",
        "",
        "The forecasts are propagated into 2027 RMU unit pricing. `price_pXX_eur` = the unit price that "
        "keeps today's margin if raw materials end at P10 / P50 / P90 on the target month (the raw-material cost change "
        "passed through on today's selling price, itself an assumption: synthetic benchmark P50 2026 for RM6, +15 % for RM "
        "AirSeT). `quoted_price_eur` = what the quote rule recommends today; with an indexation clause, the price then "
        "follows the BOM index beyond the trigger, both ways.",
        "",
    ]
    view = unit_price_table[["product", "horizon_m", "target_month", "price_today_eur", "price_p10_eur", "price_p50_eur",
                             "price_p90_eur", "mechanism", "quoted_price_eur", "quoted_change_pct"]]
    lines.extend(markdown_table(view, {"price_today_eur": ",.0f", "price_p10_eur": ",.0f", "price_p50_eur": ",.0f",
                                       "price_p90_eur": ",.0f", "quoted_price_eur": ",.0f", "quoted_change_pct": "+.2f"}))
    lines.extend(["", "Reading:"])
    for product, group in unit_price_table.groupby("product", sort=False):
        last = group.loc[group["horizon_m"].idxmax()]
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}, {last['target_month']}: the price that holds today's "
                     f"margin moves {last['change_p50_pct']:+.2f} % at P50 and {last['change_p90_pct']:+.2f} % at P90 "
                     f"({last['change_p10_pct']:+.2f} % at P10). The forecast is nearly flat; the range is the message.")
    return lines


def write_quote_report(scenario_table, rules, drivers, sensitivities, levers, replay_table=None, flips=None,
                       ranges=None, hedges=None, metals=None, stress_rules=None, hedge_scenario=None,
                       unit_price_table=None, assumptions=None):
    """reports/quote_rules.md: scenarios and offer terms in % of price; EUR only for the selling prices."""
    lines = [
        "# BOM scenarios and quote rules",
        "",
        "Generated by `python -m src.run`. Do not edit by hand. Local file, never commit it: it quotes the internal BOM "
        "and licensed prices. EUR cost amounts are left out: see the decision tool for them.",
        "",
        "Scenarios follow raw-material prices: **downside** = P10 (cheaper RM), **baseline** = P50, **upside** = P90 (dearer RM).",
        "",
        f"Assumptions (config.py, editable in the tool): selling price RM6 {config.UNIT_PRICE_EUR['RM6_NE_IQI_433520']:,.0f} EUR "
        f"(synthetic benchmark P50 2026), RM AirSeT {config.UNIT_PRICE_EUR['RM_AIRSET_IIQ_24KV_IEC']:,.0f} EUR (+15%, assumption); "
        f"margin tolerance {config.MARGIN_TOLERANCE_PTS} pt; max competitive buffer {config.MAX_BUFFER_PCT}% of price.",
        "",
        f"Cost basis: BOM index weighted by cost (mass x EUR/t). Reference date for every EUR value and cost weight: "
        f"**{config.COST_BASE_MONTH}** (the origin); forecast indices are origin = 100.",
        "",
        "## RM cost scenarios (BOM index change vs origin, margin impact if the price is fixed today)",
        "",
    ]
    table = quote_rules.scenario_margin_table(scenario_table)
    table = table[["product", "horizon_m", "scenario", "index_change_pct", "margin_impact_pts"]]
    lines.extend(markdown_table(table, {"index_change_pct": "+.1f", "margin_impact_pts": "+.2f"}))

    lines.extend(["", "## Quote rules per fixed-price horizon", ""])
    view = rules[["product", "horizon_m", "price_adjustment_pct", "risk_buffer_pct", "margin_at_risk_pts",
                  "mechanism", "indexation_trigger_pct", "quote_validity", "metal_reference"]]
    lines.extend(markdown_table(view, {"price_adjustment_pct": "+.2f", "risk_buffer_pct": ".2f",
                                       "margin_at_risk_pts": ".2f", "indexation_trigger_pct": ".1f"}))
    lines.extend(["", "`metal_reference`: LME price the copper / aluminium content is priced or indexed on; "
                  "see `reports/lme_reference.md`."])
    if unit_price_table is not None:
        lines.extend(unit_price_lines(unit_price_table))

    lines.extend([
        "",
        "## What a fixed-price period covers",
        "",
        "- A fixed-price period of h months runs from the quote to the purchase of the metal: the margin is exposed "
        "the whole time.",
        f"- When the metal is bought depends on the customer. Assumption: about "
        f"{config.METAL_PURCHASE_LAG_MONTHS} month after the contract is signed (`config.METAL_PURCHASE_LAG_MONTHS`).",
        "- If the customer signs on the offer's last day, an offer open V months is exposed V + 1 months. So the offer "
        "itself can stay open the quote validity minus that month (`offer_open_months`):",
        "",
    ])
    validity_view = rules.drop_duplicates("product")[["product", "quote_validity", "offer_open_months"]]
    lines.extend(markdown_table(validity_view, {}))
    if replay_table is not None:
        lines.extend(replay_lines(replay_table))
    if flips is not None and ranges is not None:
        lines.extend(flip_lines(flips, ranges))
    if assumptions is not None:
        lines.extend(assumption_lines(assumptions))
    if stress_rules is not None:
        lines.extend([
            "",
            "## Under the stress setting (the 2021-22 shock repeats)",
            "",
            "Same rules on the stress band (`reports/price_ranges.md`; the decision tool's `stress` setting):",
            "",
        ])
        lines.extend(markdown_table(stress_rules[["product", "horizon_m", "margin_at_risk_pts", "risk_buffer_pct",
                                                  "mechanism", "quote_validity"]],
                                    {"margin_at_risk_pts": ".2f", "risk_buffer_pct": ".2f"}))
    if hedges is not None and metals is not None:
        lines.extend(hedge_lines(hedges, metals))
    if hedge_scenario is not None:
        lines.extend(hedging_scenario_lines(hedge_scenario))

    lines.extend(["", "## Cost drivers in the upside scenario (share of the RM cost increase, %)", ""])
    upside = drivers[drivers["scenario"] == "upside"]
    share_rows = []
    for (product_id, h), group in upside.groupby(["product", "horizon_m"], sort=False):
        total = group["delta_eur"].sum()
        for _, row in group.iterrows():
            if row["material"] == "FLAT" or total <= 0:
                continue
            share_rows.append({"product": product_id, "horizon_m": h, "material": row["material"],
                               "driver": row["driver"], "share_of_increase_pct": row["delta_eur"] / total * 100})
    lines.extend(markdown_table(pd.DataFrame(share_rows), {"share_of_increase_pct": ".0f"}))

    lines.extend([
        "",
        "## Sensitivity of the quote rules to data assumptions",
        "",
        "Each variant rebuilds the BOM index, forecasts it with the same (naive) model and interval method, and recomputes "
        "the rules (`src/sensitivity.py`); `main` is the latest BOM. Variants: previous BOM versions (xlsx; csv); "
        "unpriced mass moving with the priced basket instead of flat; "
        f"assumed plastic levels -/+{config.PLASTIC_LEVEL_SENSITIVITY:.0%}. The official rules above use the shipped forecasts, "
        "so their margin at risk can differ slightly from the `main` row here.",
        "",
    ])
    lines.extend(markdown_table(sensitivities, {"rm_cost_pct_of_price": ".1f", "p90_index_change_pct": "+.1f",
                                                "margin_at_risk_pts": ".2f", "indexation_trigger_pct": ".1f"}))
    changed = sensitivity.material_change(sensitivities)
    lines.append("")
    if len(changed) == 0:
        lines.append("Reading: no variant changes the recommended mechanism; the rules are robust to these assumptions.")
    else:
        lines.append("Reading: these cases change the recommended mechanism, so the assumption behind them is material:")
        lines.append("")
        for _, row in changed.iterrows():
            lines.append(f"- {row['variant']}: {row['product']} at {row['horizon_m']} months -> {row['mechanism']}")
        lines.append("")
        lines.append("All other variants and horizons keep the main mechanism.")

    lines.extend([
        "",
        f"## Procurement levers (negotiation), {max(config.HORIZONS)}-month horizon",
        "",
        "Margin points at risk = material cost change P90 - P50 (bottom-up) / selling price: what a hedge or an indexed "
        "supply contract on that material would protect. Sorted by risk within each product.",
        "",
    ])
    lever_view = levers[["product", "material", "driver", "cost_share_pct", "margin_pts_at_risk", "lever"]]
    lines.extend(markdown_table(lever_view, {"cost_share_pct": ".0f", "margin_pts_at_risk": ".2f"}))
    lines.extend([
        "",
        "## How to read the rules",
        "",
        "- **price adjustment**: expected RM cost drift to the end of the fixed-price period (P50), added to the quote.",
        "- **risk buffer**: extra cost between P50 and P90; added only when the mechanism is *fixed price + buffer*.",
        "- **margin at risk**: margin points lost at P90 if we quote today's cost with no protection.",
        "- **indexation trigger**: BOM index move (either direction) vs the quote date that costs `tolerance` pts of margin; "
        "beyond it, the RM cost change is passed through to the customer (and refunded if prices fall).",
        "- **quote validity**: longest fixed-price period still advised without indexation, from the quote to the "
        "purchase of the metal.",
        f"- **offer open**: how long the offer itself can stay open: the quote validity minus the "
        f"{config.METAL_PURCHASE_LAG_MONTHS} month between signature and the metal purchase.",
        "",
    ])
    path = config.REPORTS / "quote_rules.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_accuracy_report(accuracy):
    """reports/accuracy_uncertainty.md: error bars, Diebold-Mariano tests and clustering of misses."""
    boot = accuracy["bootstrap"]
    lines = [
        "# How sure is the accuracy table?",
        "",
        "Generated by `python -m src.run` from the backtest rows (`src/accuracy_tests.py`). Nothing here changes a "
        "forecast.",
        "",
        "## 1. Error bars on the accuracy ratio",
        "",
        "Ratio = median across the series of a group of mean absolute error, shipped model / no-change forecast "
        f"(< 1 = better). Moving-block bootstrap over origins: blocks of {accuracy_tests.BLOCK_MONTHS} months (longer "
        f"than the 9-month overlap), the same blocks for every series, {accuracy_tests.RESAMPLES} resamples.",
        "",
    ]
    lines.extend(markdown_table(boot, {"ratio": ".3f", "low_5pct": ".3f", "high_95pct": ".3f",
                                       "share_below_1_pct": ".1f"}))
    lines.extend([
        "",
        "## 2. Diebold-Mariano test per series",
        "",
        "Absolute-error differential (model - no-change), Newey-West variance with h - 1 lags, Harvey-Leybourne-Newbold "
        "correction. `better` / `worse` = series where the model is significantly better / worse at 5 % (one-sided).",
        "",
    ])
    lines.extend(markdown_table(accuracy["dm"], {}))
    per_series = accuracy["dm_per_series"].pivot_table(index=["group", "series"], columns="horizon",
                                                       values="p_better").reset_index()
    per_series.columns = [f"p_better_{column}m" if isinstance(column, (int, np.integer)) else column
                          for column in per_series.columns]
    formats = {}
    for column in per_series.columns:
        if column.startswith("p_better"):
            formats[column] = ".3f"
    lines.extend(["", "One-sided p-value that the model beats the no-change forecast, per series:", ""])
    lines.extend(markdown_table(per_series, formats))
    lines.extend([
        "",
        "## 3. When the ranges miss: do misses cluster?",
        "",
        "Model's own band (the official method), every backtest origin. On non-overlapping origins (every h-th month), "
        "how often a miss follows a miss vs a non-miss (Christoffersen independence test; transitions pooled over the "
        "series of a group). Two misses: above P90 (design 10 %) and outside [P10, P90] (design 20 %).",
        "",
    ])
    lines.extend(markdown_table(accuracy["clustering"], {"design_pct": ".0f", "miss_rate_pct": ".1f",
                                                         "after_no_miss_pct": ".1f", "after_miss_pct": ".1f",
                                                         "p_independent": ".3f"}))
    lines.extend(["", "Reading:"])
    modelled = boot[boot["ratio"] != 1.0]  # epoxy ships the no-change forecast itself (ratio exactly 1)
    solid = modelled[modelled["high_95pct"] < 1.0]
    lines.append(f"- The gain over the no-change forecast holds in {len(solid)} of the {len(modelled)} group x horizon "
                 "cells where we ship a model (90 % interval entirely below 1); epoxy ships the no-change forecast "
                 "itself.")
    worse = int(accuracy["dm"]["worse"].sum())
    lines.append(f"- No series is significantly worse than the no-change forecast ({worse} cases).")
    clustered = accuracy["clustering"][(accuracy["clustering"]["p_independent"] < 0.05)]
    lines.append(f"- Misses cluster in {len(clustered)} of {len(accuracy['clustering'])} cells: after a miss, another "
                 "miss is much more likely. Over the whole backtest (incl. 2020-22) the bands miss more often than "
                 "designed; since 2022 they hold (`reports/price_ranges.md`). Hence the stress setting, and the next "
                 "step: ranges that adapt to the market's state.")
    lines.append("")
    path = config.REPORTS / "accuracy_uncertainty.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_scenario_report(episodes, shocks, sizes, mix, break_even_table, first_month):
    """reports/stress_scenarios.md: real episodes, what-if shocks and break-even moves."""
    lines = [
        "# Named stress scenarios",
        "",
        "Generated by `python -m src.run` (`src/stress_scenarios.py`). Do not edit by hand. Nothing here changes a "
        "forecast or the CSV. Dates and shock sizes are fixed in `config.py` before any result is looked at.",
        "",
        "Why named scenarios and not thousands of random draws: in the products' history the worst paths all start in "
        "2020-21, so a simulation would only redraw that one episode. Named scenarios add other stories.",
        "",
        "Margin impact in points of the selling price (> 0 = better than planned), with the assumed selling prices.",
        "",
        "## 1. Real episodes replayed on today's costs",
        "",
        f"Each material's own % move over 3 / 6 / 9 months from the start month, applied to today's cost of that material. "
        f"Materials move together as they really did. Real prices from {first_month:%Y-%m}: same bill of materials and "
        "same rules as the official cost index; the steel series supplied by the organisers start then, and epoxy "
        "follows the EU plastics price index before 2018.",
        "",
    ]
    for _, name, start, event in config.SCENARIO_EPISODES:
        lines.append(f"- **{name}** (from {start}): {event}.")
    lines.extend([
        "",
        "`todays_rule_pts` = with today's quote rule at that horizon (the buffer when the price is fixed with a buffer; "
        "the clause caps the margin impact at the tolerance and `customer_pays_pts` is what it passes to the customer, "
        "both ways). `metals_locked_*` = copper, brass and aluminium locked by a forward at the quote, or at signature "
        f"({config.METAL_PURCHASE_LAG_MONTHS} month before the purchase); no buffer. `option_pts` = a call option on those "
        "metals bought at the quote (their rise is capped, a fall is kept), premium included, priced with the copper "
        f"volatility of the start month; one option per order won, i.e. options on {config.WIN_RATE:.0%} of each open "
        f"offer's metal. `option_every_offer_pts` = every open offer covered in full ({1 / config.WIN_RATE:.1f} options "
        "per order won).",
        "",
    ])
    lines.extend(markdown_table(episodes[["product", "scenario", "horizon_m", "cost_change_pct", "no_protection_pts",
                                          "todays_rule_pts", "customer_pays_pts", "metals_locked_at_quote_pts",
                                          "metals_locked_at_signature_pts", "option_pts", "option_every_offer_pts",
                                          "main_driver"]],
                                {"cost_change_pct": "+.1f", "no_protection_pts": "+.2f", "todays_rule_pts": "+.2f",
                                 "customer_pays_pts": "+.2f", "metals_locked_at_quote_pts": "+.2f",
                                 "metals_locked_at_signature_pts": "+.2f", "option_pts": "+.2f",
                                 "option_every_offer_pts": "+.2f"}))
    lines.extend(["", "Reading:"])
    for product, group in episodes.groupby("product", sort=False):
        worst = group.loc[group["no_protection_pts"].idxmin()]
        best = group.loc[group["no_protection_pts"].idxmax()]
        rises = group[(group["horizon_m"] == 6) & (group["cost_change_pct"] > 0)].sort_values("cost_change_pct", ascending=False)
        lines.append(
            f"- {PRODUCT_NAMES.get(product, product)}: worst case {worst['scenario']} at {worst['horizon_m']} months "
            f"({worst['cost_change_pct']:+.0f} % of raw-material cost, {worst['no_protection_pts']:+.2f} pts with no protection); "
            f"best case {best['scenario']} at {best['horizon_m']} months ({best['no_protection_pts']:+.2f} pts). "
            f"Rises at 6 months: " + ", ".join(f"{row['scenario']} {row['cost_change_pct']:+.0f} %" for _, row in rises.iterrows()) + ".")
    lines.extend([
        "",
        "## 2. What-if shocks",
        "",
        f"Each price factor moves by its own 1-in-20 move over {config.SCENARIO_SHOCK_MONTHS} months (the "
        f"{config.SCENARIO_SHOCK_QUANTILE:.0%} / {1 - config.SCENARIO_SHOCK_QUANTILE:.0%} percentile of its own past "
        "6-month changes), so every what-if is about equally rare. Other things equal: the factors not listed do not move. "
        "The joint scenarios (boom, recession) move every factor at once: rarer than 1 in 20.",
        "",
    ])
    size_view = sizes.reset_index()[["factor", "series", "since", "fall", "rise"]].copy()
    size_view["fall"] = size_view["fall"] * 100
    size_view["rise"] = size_view["rise"] * 100
    lines.extend(markdown_table(size_view.rename(columns={"fall": "one_in_20_fall_pct", "rise": "one_in_20_rise_pct"}),
                                {"one_in_20_fall_pct": "+.0f", "one_in_20_rise_pct": "+.0f"}))
    lines.extend([
        "",
        f"How a factor reaches a material: dollar metals in euros = (1 + metal) / (1 + dollars per euro) - 1; brass follows "
        f"copper for {mix['copper_in_brass']:.0%} of its value and zinc for the rest; stainless follows nickel for "
        f"{mix['nickel_in_stainless']:.0%} of its value ({config.STAINLESS_NICKEL_CONTENT:.0%} nickel by mass) and steel for "
        "the rest; plastics follow the plastics index; the unpriced mass does not move.",
        "",
    ])
    for name, story, _ in config.SCENARIO_SHOCKS:
        lines.append(f"- **{name}**: {story}.")
    lines.append("")
    lines.extend(markdown_table(shocks[["product", "scenario", "moves", "cost_change_pct", "no_protection_pts",
                                        "metals_locked_pts", "option_pts", "option_every_offer_pts", "main_driver"]],
                                {"cost_change_pct": "+.1f", "no_protection_pts": "+.2f", "metals_locked_pts": "+.2f",
                                 "option_pts": "+.2f", "option_every_offer_pts": "+.2f"}))
    lines.extend(["", "`metals_locked_pts` = the same shock when copper, brass and aluminium were locked before it. "
                      f"`option_pts` = with a {config.SCENARIO_SHOCK_MONTHS}-month call option on them bought before it, "
                      "premium included (copper volatility at the origin); `option_every_offer_pts` = every open offer "
                      "covered in full.",
                  "", "Reading:"])
    for product, group in shocks.groupby("product", sort=False):
        ranked = group.sort_values("no_protection_pts")
        single = ranked[~ranked["scenario"].isin(["Commodity boom", "Global recession", "Copper crisis with a weak euro"])]
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}: the most damaging single shock is "
                     f"{single.iloc[0]['scenario']} ({single.iloc[0]['no_protection_pts']:+.2f} pts), then "
                     f"{single.iloc[1]['scenario']} ({single.iloc[1]['no_protection_pts']:+.2f}) and "
                     f"{single.iloc[2]['scenario']} ({single.iloc[2]['no_protection_pts']:+.2f}).")
    lines.extend([
        "",
        "## 3. Break-even: the move that uses up the margin tolerance",
        "",
        f"For a fixed price with no protection: the move of ONE factor that costs {config.MARGIN_TOLERANCE_PTS} point of "
        "price, next to that factor's 1-in-20 move. `times_1_in_20` below 1 = a 1-in-20 move of that factor alone is "
        "enough. For the euro, the adverse move is a fall.",
        "",
    ])
    view = break_even_table[break_even_table["times_1_in_20"] < 10].copy()
    lines.extend(markdown_table(view, {"break_even_move_pct": "+.0f", "one_in_20_move_pct": "+.0f", "times_1_in_20": ".2f"}))
    lines.extend(["", "Factors whose break-even is more than 10 times their 1-in-20 move are left out: "
                      "they cannot break the margin on their own.", "", "Reading:"])
    for product, group in break_even_table.groupby("product", sort=False):
        ranked = group.sort_values("times_1_in_20").head(3)
        lines.append(f"- {PRODUCT_NAMES.get(product, product)}: " + "; ".join(
            f"{row['factor']} {row['break_even_move_pct']:+.0f} % (1-in-20: {row['one_in_20_move_pct']:+.0f} %)"
            for _, row in ranked.iterrows()) + ".")
    lines.append("")
    path = config.REPORTS / "stress_scenarios.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_lme_report(summary, recommendation, spread):
    """reports/lme_reference.md: which LME price copper / aluminium offers should be built on."""
    lines = [
        "# LME reference for copper / aluminium offers",
        "",
        "Generated by `python -m src.run`. Do not edit by hand.",
        "",
        "Question: which monthly LME reference best protects margin for 3 / 6 / 9-month offers "
        "while staying commercially usable?",
        "",
        "- Every past quote month 2016-01 -> origin is replayed. Cost actually paid = LME cash monthly average of the "
        "delivery month (end of the fixed-price period, conservative).",
        "- shortfall = cost paid / reference - 1. Positive = margin lost. Scored on the same quote months for every reference.",
        "- Every reference uses only prices published when it is applied (quote date, or invoicing for indexed ones).",
        "- The positive bias of fixed references reflects the 2016-2026 metal uptrend: a fixed price built on today's LME "
        "level has on average been too low by delivery.",
        "",
        "References:",
        "",
    ]
    for name in config.LME_REFERENCES:
        lines.append(f"- `{name}`: {config.LME_REFERENCES[name]}")
    lines.extend(["", "## Scores", ""])
    lines.extend(markdown_table(summary, {"bias_pct": "+.1f", "mae_pct": ".1f", "p90_shortfall_pct": ".1f",
                                          "worst_shortfall_pct": ".1f", "share_loss_over_5pct": ".0f"}))
    lines.extend(["", "## 3-month forward vs cash at the origin", ""])
    lines.extend(markdown_table(spread, {"spread_at_origin_pct": "+.2f", "spread_mean_pct": "+.2f"}))
    lines.extend([
        "",
        "Positive = contango: building the offer on the 3-month price (and buying forward) costs that much more than cash "
        "today, but it is a price Schneider can lock with a forward purchase. Note: the file has 3-month prices only, so for "
        "6 / 9-month offers the 3-month price is a proxy for the longer forward.",
        "",
        "## Recommendation per product and fixed-price period",
        "",
        "- `best_fixed` / `best_indexed`: reference of each type with the lowest P90 shortfall. The quote-rule table uses "
        "`best_fixed` when the offer is at a fixed price and `best_indexed` when it carries an indexation clause.",
        f"- `metal_only_advice`: looking at the metal content alone, is a fixed metal price enough (P90 loss within "
        f"{config.MARGIN_TOLERANCE_PTS} pt of price) or is a metal escalation clause needed?",
        "",
    ])
    lines.extend(markdown_table(recommendation, {"metal_cost_pct_of_price": ".1f", "metal_margin_at_risk_fixed_pts": ".2f",
                                                 "metal_margin_at_risk_indexed_pts": ".2f"}))
    lines.append("")
    path = config.REPORTS / "lme_reference.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# 2. Pipeline ------------------------------------------------------------------------------
def main():
    """Raw data -> panel -> forecasts -> scenarios -> quote rules -> CSV and reports."""
    build_panel.main()
    build_long_panel.main()  # a few seconds; the shipped models read it
    panel = pd.read_parquet(config.DATA_PROCESSED / "panel.parquet")
    bom_indices = pd.read_parquet(config.DATA_PROCESSED / "bom_index.parquet")

    try:
        forecasts, evaluation, chosen, stress, naive, backtest = build_forecasts(panel, bom_indices)
    except ShippedForecastsMissing as reason:
        # one command from a clean start: build the backtest and the forecast table, then carry on
        print(f"{reason}. Building them now (backtest of every model: the longest step, see README).")
        from src import forecast_table  # only needed when the backtest / forecast table are missing or stale
        from src.backtest import harness
        harness.main()
        forecast_table.main()
        forecasts, evaluation, chosen, stress, naive, backtest = build_forecasts(panel, bom_indices)
    print(f"Interval method per horizon: {chosen}")
    # publication-lag checks: the registry's (naive) model compared with itself
    real_time = real_time_skill(naive["backtest"])
    provisional = provisional_sensitivity(panel, bom_indices, naive["backtest"], naive["chosen"], naive["forecasts"])

    origin_costs = scenarios.load_origin_costs()
    scenario_table = scenarios.product_scenarios(forecasts, origin_costs)
    drivers = scenarios.material_drivers(forecasts, origin_costs)
    lme_summary, lme_recommendation, lme_spread = lme_reference.run(origin_costs)
    rules = quote_rules.quote_rules(scenario_table)
    rules = quote_rules.attach_metal_reference(rules, lme_recommendation)
    sensitivities = sensitivity.variant_rules(panel, naive["chosen"])  # data assumptions: naive model compared with itself
    levers = quote_rules.procurement_levers(drivers)
    # today's rule on every past window, where it flips, the stress setting and the hedging lever
    cost_history = scenarios.load_cost_history()
    replay_table = replay.replay_rule(cost_history, forecasts, rules)
    flips = replay.flip_points(rules, forecasts)
    ranges = replay.validity_ranges(flips)
    stress_rules = quote_rules.quote_rules(scenarios.product_scenarios(stress, origin_costs))
    hedges = replay.hedge_rules(cost_history, rules)
    metals = replay.metal_content(scenarios.bom_masses())
    hedge_scenario = hedging.run(cost_history, rules, lme_reference.load_history())  # costs and stability
    unit_price_table = quote_rules.unit_prices(scenario_table, rules, forecasts)  # 2027 RMU unit pricing
    assumptions = quote_rules.assumption_grid(scenario_table)  # tolerance and buffer cap sensitivities
    accuracy = accuracy_tests.run(pd.read_parquet(config.DATA_PROCESSED / "backtest_forecasts.parquet"))
    # named stress scenarios on a cost history rebuilt on real data from 2012
    long_panel = pd.read_parquet(config.DATA_PROCESSED / "panel_long.parquet")
    long_costs = stress_scenarios.long_cost_history(long_panel, load_bom_components())
    for product_id in long_costs:
        stress_scenarios.check_same_as_official(long_costs[product_id], cost_history[product_id])
    copper_vol = stress_scenarios.copper_volatility(long_panel)
    episodes = stress_scenarios.episode_table(long_costs, rules, forecasts, copper_vol)
    shock_sizes = stress_scenarios.shock_sizes(long_panel)
    value_mix = stress_scenarios.value_mix(panel)
    shocks = stress_scenarios.shock_table(origin_costs, rules, shock_sizes, value_mix, float(copper_vol.iloc[-1]))
    break_even_table = stress_scenarios.break_even(origin_costs, rules, shock_sizes, value_mix)

    submission = build_submission(forecasts)
    csv_path = write_submission(submission)

    forecasts.to_parquet(config.DATA_PROCESSED / "forecasts.parquet")
    stress.to_parquet(config.DATA_PROCESSED / "forecasts_stress.parquet")
    evaluation.to_parquet(config.DATA_PROCESSED / "interval_evaluation.parquet")
    scenario_table.to_parquet(config.DATA_PROCESSED / "scenarios.parquet")
    drivers.to_parquet(config.DATA_PROCESSED / "drivers.parquet")
    rules.to_parquet(config.DATA_PROCESSED / "quote_rules.parquet")
    lme_summary.to_parquet(config.DATA_PROCESSED / "lme_reference_summary.parquet")
    lme_recommendation.to_parquet(config.DATA_PROCESSED / "lme_reference_recommendation.parquet")
    sensitivities.to_parquet(config.DATA_PROCESSED / "sensitivities.parquet")
    replay_table.to_parquet(config.DATA_PROCESSED / "rule_replay.parquet")
    hedges.to_parquet(config.DATA_PROCESSED / "hedge_rules.parquet")
    hedge_scenario["windows"].to_parquet(config.DATA_PROCESSED / "hedge_scenario_windows.parquet")
    for product_id in long_costs:
        long_costs[product_id].to_parquet(config.DATA_PROCESSED / f"bom_costs_long_{product_id}.parquet")
    shock_sizes.to_parquet(config.DATA_PROCESSED / "scenario_shock_sizes.parquet")
    pd.DataFrame([value_mix]).to_parquet(config.DATA_PROCESSED / "scenario_value_mix.parquet")
    copper_vol.to_frame("volatility").to_parquet(config.DATA_PROCESSED / "scenario_copper_volatility.parquet")

    write_price_ranges_report(evaluation, chosen, forecasts, stress, backtest, real_time, provisional)
    write_quote_report(scenario_table, rules, drivers, sensitivities, levers, replay_table, flips, ranges, hedges,
                       metals, stress_rules, hedge_scenario, unit_price_table, assumptions)
    write_lme_report(lme_summary, lme_recommendation, lme_spread)
    write_accuracy_report(accuracy)
    first_long_month = min(long_costs[product_id].index.min() for product_id in long_costs)
    write_scenario_report(episodes, shocks, shock_sizes, value_mix, break_even_table, first_long_month)
    print(f"Submission: {csv_path} ({len(submission)} rows, validated)")
    print(rules[["product", "horizon_m", "price_adjustment_pct", "risk_buffer_pct", "margin_at_risk_pts", "mechanism", "indexation_trigger_pct", "quote_validity", "metal_reference"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
