"""Decision tool: test an ETO quote against the raw-material outlook.

Run locally (needs the confidential data, never deploy publicly):
    python -m src.run                                                       # once, builds data/processed
    python -m streamlit run streamlit_app.py --server.address localhost     # opens in the browser, this laptop only

Layout: the choices and the business settings sit in the left panel and apply to every tab. The tabs show the answer
first (Quote), then why (Cost outlook), the fourth lever (Hedging), shocks (Stress tests) and the assumptions
(Assumptions & method).
"""

from datetime import date, datetime  # quote sheet date and name

import altair as alt  # charts
import pandas as pd  # tables
import streamlit as st  # web app

import config  # defaults and paths
from src import hedging  # costed hedging scenario
from src import lme_reference  # LME cash and 3-month history (hedge carry)
from src import quote_rules  # offer terms
from src import replay  # today's rule on every past window, flip points, hedging lever
from src import scenarios  # BOM cost scenarios
from src import stress_scenarios  # named scenarios: real episodes, what-if shocks, break-even

PRODUCT_NAMES = {"RM6_NE_IQI_433520": "RM6 NE-IQI (SF6)", "RM_AIRSET_IIQ_24KV_IEC": "RM AirSeT (SF6-free)"}
PRODUCT_SHORT = {"RM6_NE_IQI_433520": "RM6 (SF6)", "RM_AIRSET_IIQ_24KV_IEC": "AirSeT (SF6-free)"}
BOM_COLUMNS = {product_id: f"{product_id}|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}"
               for product_id in PRODUCT_NAMES}
MATERIAL_NAMES = {
    "Carbon steel": "Carbon steel", "Carbon steel (to confirm)": "Carbon steel (assumed)",
    "Stainless steel": "Stainless steel 304", "Galvanised steel": "Galvanised steel (HDG)",
    "Copper": "Copper", "Aluminium": "Aluminium", "PET": "PET", "PBT": "PBT", "ETP": "Engineering plastics",
    "Epoxy": "Epoxy resin", "Brass": "Brass (CuZn37)", "Commodity plastic": "Commodity plastics (PE / PVC / PP)",
    "FLAT": "Other / unlabelled (held flat)",
}
PRODUCT_FILE = {"RM6_NE_IQI_433520": "RM6", "RM_AIRSET_IIQ_24KV_IEC": "AirSeT"}
TABS = [":material/request_quote: Quote", ":material/trending_up: Cost outlook", ":material/shield: Hedging",
        ":material/thunderstorm: Stress tests", ":material/tune: Assumptions & method"]

st.set_page_config(page_title="RM quote decision tool", page_icon=":material/request_quote:", layout="wide",
                   initial_sidebar_state="expanded")


# 1. Data -----------------------------------------------------------------------------
@st.cache_data(max_entries=4)
def load_outputs():
    """Read the pipeline outputs from data/processed (built by python -m src.run)."""
    folder = config.DATA_PROCESSED
    return {
        "standard": pd.read_parquet(folder / "forecasts.parquet"),
        "stress": pd.read_parquet(folder / "forecasts_stress.parquet"),
        "bom_index": pd.read_parquet(folder / "bom_index.parquet"),
        "origin_costs": scenarios.load_origin_costs(),
        "cost_history": scenarios.load_cost_history(),
        "lme_history": lme_reference.load_history(),
        "long_costs": {product_id: pd.read_parquet(folder / f"bom_costs_long_{product_id}.parquet")
                       for product_id in PRODUCT_NAMES},
        "shock_sizes": pd.read_parquet(folder / "scenario_shock_sizes.parquet"),
        "value_mix": pd.read_parquet(folder / "scenario_value_mix.parquet").iloc[0].to_dict(),
        "copper_vol": pd.read_parquet(folder / "scenario_copper_volatility.parquet")["volatility"],
        "masses": scenarios.bom_masses(),
        "lme_summary": pd.read_parquet(folder / "lme_reference_summary.parquet"),
        "lme_recommendation": pd.read_parquet(folder / "lme_reference_recommendation.parquet"),
        "sensitivities": pd.read_parquet(folder / "sensitivities.parquet"),
    }


st.title("Raw-material quote decision tool")
st.caption(f"Forecast origin {config.ORIGIN} · RM6 NE-IQI vs RM AirSeT · confidential, local use only")

if not (config.DATA_PROCESSED / "sensitivities.parquet").exists():
    st.error("No forecasts found. Run `python -m src.run` first.", icon=":material/error:")
    st.stop()
data = load_outputs()

# 2. Choices: left panel, shared by every tab ----------------------------------------------------
with st.sidebar:
    st.header("Your quote")
    product = st.segmented_control("Product", list(PRODUCT_NAMES.keys()), format_func=PRODUCT_SHORT.get,
                                   default="RM6_NE_IQI_433520", key="product")
    horizon = st.segmented_control("Fixed-price period (months)", config.HORIZONS, format_func=str, default=6,
                                   key="horizon")
    scenario = st.segmented_control("Raw-material scenario", list(config.SCENARIOS.keys()), default="upside",
                                    format_func={"downside": "down", "baseline": "base", "upside": "up"}.get,
                                    key="scenario",
                                    help="down = raw-material prices at P10, base = P50, up = P90 (the 1-in-10 rise)")
    range_setting = st.segmented_control("Price ranges", ["standard", "stress"], default="standard", key="ranges",
                                         help="standard = band chosen on backtest; stress = the 2021-22 shock repeats: "
                                              "P10 / P90 widened to the moves seen over the same horizon in 2021-22 "
                                              "(never narrower than standard)")

if product is None or horizon is None or scenario is None or range_setting is None:
    st.info("Pick one option in each control of the left panel.", icon=":material/touch_app:")
    st.stop()

with st.sidebar:
    with st.expander("Business settings", icon=":material/tune:"):
        price = st.number_input("Unit selling price (EUR)", min_value=1000.0, value=config.UNIT_PRICE_EUR[product],
                                step=100.0, key=f"price_{product}",
                                help="Default: a placeholder from the challenge's synthetic price benchmark (RM AirSeT "
                                     "+15%, an assumption). Replace with the real offer price.")
        tolerance = st.number_input("Margin loss accepted without a clause (pts)", min_value=0.0,
                                    value=config.MARGIN_TOLERANCE_PTS, step=0.1, key="tolerance",
                                    help="Margin you accept to lose to raw materials before asking for a clause. "
                                         "0.5 pt is about one year of Schneider's margin progress (public results). "
                                         "It also sets the clause trigger. See Assumptions & method.")
        max_buffer = st.number_input("Largest competitive risk buffer (% of price)", min_value=0.0,
                                     value=config.MAX_BUFFER_PCT, step=0.1, key="max_buffer",
                                     help="Largest buffer a customer accepts (assumption). See Assumptions & method.")
    st.caption("The choices and settings apply to every tab. Confidential data: keep this tool on this laptop.")

# 3. Computation (cheap: tables are already built) -----------------------------------------
forecasts = data[range_setting]
scenario_table = scenarios.product_scenarios(forecasts, data["origin_costs"])
drivers = scenarios.material_drivers(forecasts, data["origin_costs"])
prices = dict(config.UNIT_PRICE_EUR)
prices[product] = price
rules = quote_rules.quote_rules(scenario_table, prices=prices, tolerance_pts=tolerance, max_buffer_pct=max_buffer)
rules = quote_rules.attach_metal_reference(rules, data["lme_recommendation"])

rule = rules[(rules["product"] == product) & (rules["horizon_m"] == horizon)].iloc[0]
product_scenarios = scenario_table[(scenario_table["product"] == product) & (scenario_table["horizon_m"] == horizon)]
chosen = product_scenarios[product_scenarios["scenario"] == scenario].iloc[0]

quote_tab, outlook_tab, hedge_tab, stress_tab, method_tab = st.tabs(TABS, key="view")

# 4. Quote: the answer only, or both products side by side ---------------------------------------------
with quote_tab:
    compare = st.toggle("Compare RM6 and AirSeT", key="compare",
                        help="Both products side by side for the chosen period and scenario, each at its own selling "
                             "price.")
    if compare:
        st.subheader(f"RM6 vs AirSeT: {horizon}-month fixed-price period")
        st.caption(f"{scenario} scenario · {range_setting} ranges · each product at its own selling price: "
                   + ", ".join(f"{PRODUCT_SHORT[product_id]} {prices[product_id]:,.0f} EUR"
                               for product_id in PRODUCT_NAMES))
        for column, product_id in zip(st.columns(2), PRODUCT_NAMES):
            pair_rule = rules[(rules["product"] == product_id) & (rules["horizon_m"] == horizon)].iloc[0]
            pair_open = int(pair_rule["offer_open_months"])
            with column.container(border=True):
                st.markdown(f"**{PRODUCT_NAMES[product_id]}**: "
                            f"{quote_rules.MECHANISM_HEADLINES.get(pair_rule['mechanism'], pair_rule['mechanism'])}")
                with st.container(horizontal=True):
                    st.metric("Price to quote", f"{pair_rule['quoted_price_eur']:,.0f} EUR",
                              f"{pair_rule['quoted_price_eur'] / prices[product_id] * 100 - 100:+.2f}% vs list",
                              delta_color="off")
                    st.metric("Firm price for", pair_rule["quote_validity"] if pair_open > 0 else "none")
                    st.metric("Trigger", f"±{pair_rule['indexation_trigger_pct']:.1f}%")
                st.caption(quote_rules.advice_text(pair_rule, horizon, tolerance))
        st.markdown("**Both products, every fixed-price period**")
        both = pd.DataFrame({"horizon_m": config.HORIZONS})
        both_config = {"horizon_m": st.column_config.NumberColumn("Period (months)")}
        for product_id, short in PRODUCT_SHORT.items():
            part = rules[rules["product"] == product_id].set_index("horizon_m")
            both[f"{short}: rule"] = both["horizon_m"].map(part["mechanism"])
            both[f"{short}: buffer to P90"] = both["horizon_m"].map(part["risk_buffer_pct"])
            both_config[f"{short}: buffer to P90"] = st.column_config.NumberColumn(format="%.2f%%")
        st.dataframe(both, hide_index=True, alt="Quote rules of both products for every period",
                     column_config=both_config)
    else:
        mechanism = rule["mechanism"]
        st.subheader(f"Quote rule: {quote_rules.MECHANISM_HEADLINES.get(mechanism, mechanism)}")
        st.caption(f"{PRODUCT_NAMES[product]} · {horizon}-month fixed-price period · {scenario} scenario · "
                   f"{range_setting} ranges")
        open_months = int(rule["offer_open_months"])
        markup_pct = rule["quoted_price_eur"] / price * 100 - 100
        price_help = (f"List price {price:,.0f} EUR, expected raw-material drift (P50) "
                      f"{rule['price_adjustment_pct']:+.2f}%")
        if mechanism == "fixed price + buffer":
            price_help = price_help + f", risk buffer +{rule['risk_buffer_pct']:.2f}%"
        with st.container(horizontal=True):
            st.metric("Price to quote", f"{rule['quoted_price_eur']:,.0f} EUR", f"{markup_pct:+.2f}% vs list price",
                      delta_color="off", border=True, help=price_help)
            st.metric("Firm price possible for", rule["quote_validity"] if open_months > 0 else "none", border=True,
                      help="From the quote to the metal purchase, for this product. None = index from day one.")
            st.metric("Indexation trigger", f"±{rule['indexation_trigger_pct']:.1f}%", border=True,
                      help="Move of the BOM cost index after the quote that changes the price, up or down.")
        st.markdown(quote_rules.advice_text(rule, horizon, tolerance))
        st.caption(f"{quote_rules.metal_reference_words(rule['metal_reference'])} (see Assumptions & method).")
        sheet = quote_rules.quote_sheet(PRODUCT_NAMES[product], rule, rules[rules["product"] == product], horizon,
                                        scenario, range_setting, price, tolerance, max_buffer,
                                        datetime.now().strftime("%Y-%m-%d %H:%M"))
        st.download_button("Download the quote sheet", data=sheet,
                           file_name=f"quote_sheet_{PRODUCT_FILE[product]}_{horizon}m_{date.today():%Y-%m-%d}.txt",
                           mime="text/plain", icon=":material/download:", on_click="ignore", key="quote_sheet",
                           help="One page with the terms, the trigger, the rules for every period and the "
                                "assumptions, to attach to an offer.")

        st.markdown("**Rules for every fixed-price period**")
        summary = rules[rules["product"] == product][["horizon_m", "mechanism", "price_adjustment_pct",
                                                        "risk_buffer_pct", "margin_at_risk_pts",
                                                        "indexation_trigger_pct", "quoted_price_eur"]]
        st.dataframe(summary, hide_index=True, alt="Quote rules for the 3, 6 and 9-month fixed-price periods",
                     column_config={
            "horizon_m": st.column_config.NumberColumn("Period (months)"),
            "mechanism": "Mechanism",
            "price_adjustment_pct": st.column_config.NumberColumn("P50 adjustment", format="%+.2f%%"),
            "risk_buffer_pct": st.column_config.NumberColumn("Buffer to P90", format="%.2f%%"),
            "margin_at_risk_pts": st.column_config.NumberColumn("Margin at risk (pts)", format="%.2f"),
            "indexation_trigger_pct": st.column_config.NumberColumn("Index trigger", format="±%.1f%%"),
            "quoted_price_eur": st.column_config.NumberColumn("Quote price (EUR)", format="%.0f"),
        })
        with st.expander("2027 unit price by target month", icon=":material/calendar_month:"):
            st.caption("The price that keeps today's margin if raw materials end at P10 / P50 / P90, and the quote the "
                       "rule recommends today.")
            unit_table = quote_rules.unit_prices(scenario_table, rules, forecasts)
            unit_table = unit_table[unit_table["product"] == product]
            st.dataframe(unit_table[["target_month", "price_p10_eur", "price_p50_eur", "price_p90_eur", "mechanism",
                                     "quoted_price_eur"]], hide_index=True, alt="Unit price by target month",
                         column_config={
                "target_month": "Target month",
                "price_p10_eur": st.column_config.NumberColumn("Price at P10 (EUR)", format="%.0f"),
                "price_p50_eur": st.column_config.NumberColumn("Price at P50 (EUR)", format="%.0f"),
                "price_p90_eur": st.column_config.NumberColumn("Price at P90 (EUR)", format="%.0f"),
                "mechanism": "Rule",
                "quoted_price_eur": st.column_config.NumberColumn("Quote today (EUR)", format="%.0f"),
            })

# 5. Cost outlook: why ---------------------------------------------------------------------------------
with outlook_tab:
    with st.container(horizontal=True):
        st.metric("RM cost per unit today", f"{rule['rm_cost_now_eur']:,.0f} EUR", border=True,
                  help="Mass x EUR/t of the priced BOM materials + unpriced mass held flat")
        st.metric(f"RM cost in {horizon} months ({scenario})", f"{chosen['rm_cost_eur']:,.0f} EUR",
                  f"{chosen['index_change_pct']:+.1f}%", delta_color="inverse", border=True)
        st.metric("Margin impact if price fixed today", f"{-chosen['delta_eur'] / price * 100:+.2f} pts", border=True)
        st.metric("Margin at risk (P90)", f"{rule['margin_at_risk_pts']:.2f} pts", border=True)

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader("BOM cost index outlook")
            history = data["bom_index"][BOM_COLUMNS[product]].dropna()
            history = history[history.index >= history.index[-1] - pd.DateOffset(months=36)]
            last_value = float(history.iloc[-1])
            history_frame = pd.DataFrame({"month": history.index, "index": history.to_numpy()})
            fan_rows = [{"month": history.index[-1], "p10": last_value, "p50": last_value, "p90": last_value}]
            rows = forecasts[forecasts["target_id"] == product]
            for _, row in rows.iterrows():
                fan_rows.append({"month": row["target_month"], "p10": row["p10"], "p50": row["p50"], "p90": row["p90"]})
            fan = pd.DataFrame(fan_rows)
            base = alt.Chart(history_frame).mark_line(strokeWidth=2).encode(
                x=alt.X("month:T", title=None),
                y=alt.Y("index:Q", title=f"BOM index ({config.INDEX_BASE_YEAR} = 100)", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("month:T", format="%Y-%m"), alt.Tooltip("index:Q", format=".1f")])
            band = alt.Chart(fan).mark_area(opacity=0.25).encode(
                x="month:T", y="p10:Q", y2="p90:Q",
                tooltip=[alt.Tooltip("month:T", format="%Y-%m"), alt.Tooltip("p10:Q", format=".1f"),
                         alt.Tooltip("p50:Q", format=".1f"), alt.Tooltip("p90:Q", format=".1f")])
            median = alt.Chart(fan).mark_line(strokeDash=[4, 3], strokeWidth=2).encode(x="month:T", y="p50:Q")
            st.altair_chart(base + band + median, alt="BOM cost index: last 36 months and the P10-P90 forecast band")
            st.caption("Solid: history. Band: P10-P90 forecast, dashed: P50.")

    with right:
        with st.container(border=True):
            st.subheader(f"Scenarios at {horizon} months")
            view = product_scenarios[["scenario", "index_change_pct", "rm_cost_eur", "delta_eur"]].copy()
            view["margin_impact_pts"] = -view["delta_eur"] / price * 100
            view["price_to_hold_margin"] = price + view["delta_eur"]
            st.dataframe(view, hide_index=True, alt="Raw-material cost scenarios", column_config={
                "scenario": "Scenario",
                "index_change_pct": st.column_config.NumberColumn("RM cost change", format="%+.1f%%"),
                "rm_cost_eur": st.column_config.NumberColumn("RM cost (EUR)", format="%.0f"),
                "delta_eur": st.column_config.NumberColumn("Change (EUR)", format="%+.0f"),
                "margin_impact_pts": st.column_config.NumberColumn("Margin impact (pts)", format="%+.2f"),
                "price_to_hold_margin": st.column_config.NumberColumn("Price to hold margin (EUR)", format="%.0f"),
            })

    with st.container(border=True):
        st.subheader(f"Cost drivers: EUR per material ({scenario}, {horizon} months)")
        table = drivers[(drivers["product"] == product) & (drivers["horizon_m"] == horizon)
                        & (drivers["scenario"] == scenario)].copy()
        table["material"] = [MATERIAL_NAMES.get(key, key) for key in table["material"]]
        table = table.sort_values("cost_now_eur", ascending=False)
        st.dataframe(table[["material", "driver", "cost_now_eur", "cost_eur", "delta_eur"]], hide_index=True,
                     alt="Raw-material cost per material", column_config={
            "material": "Material", "driver": "Price driver",
            "cost_now_eur": st.column_config.NumberColumn("Cost today (EUR)", format="%.0f"),
            "cost_eur": st.column_config.NumberColumn("Cost in scenario (EUR)", format="%.0f"),
            "delta_eur": st.column_config.NumberColumn("Change (EUR)", format="%+.0f"),
        })
        top_down = float(chosen["delta_eur"])
        bottom_up = float(table["delta_eur"].sum())
        st.caption(f"Sum of material changes {bottom_up:+,.0f} EUR vs product-level {scenario} {top_down:+,.0f} EUR. "
                   "In P10 / P90 scenarios the sum overstates the move, because materials rarely hit their extremes "
                   "together.")

    with st.expander("Procurement levers for negotiation", icon=":material/handshake:"):
        levers = quote_rules.procurement_levers(drivers, prices=prices, horizon=horizon)
        levers = levers[levers["product"] == product]
        levers = levers.assign(material=[MATERIAL_NAMES.get(key, key) for key in levers["material"]])
        st.dataframe(levers[["material", "driver", "cost_share_pct", "eur_at_risk_p90", "margin_pts_at_risk", "lever"]],
                     hide_index=True, alt="Procurement levers per material", column_config={
            "cost_share_pct": st.column_config.NumberColumn("Cost share", format="%.0f%%"),
            "eur_at_risk_p90": st.column_config.NumberColumn("EUR at risk (P90 - P50)", format="%.0f"),
            "margin_pts_at_risk": st.column_config.NumberColumn("Margin pts at risk", format="%.2f"),
            "lever": st.column_config.TextColumn("Lever", width="large"),
        })

# 6. Hedging: the fourth lever --------------------------------------------------------------------------
with hedge_tab:
    st.caption("A strategic recommendation: we do not assume any current hedging policy at Schneider. With an "
               f"assumed win rate of about {config.WIN_RATE:.0%}, an option fits while an offer is open (the most it "
               "costs is its premium); after signature, a forward.")
    hedges = replay.hedge_rules({product: data["cost_history"][product]}, rules, tolerance_pts=tolerance,
                                max_buffer_pct=max_buffer)
    hedge_names = [name for name in hedges["hedge"].unique() if name != "no hedge"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        hedge_choice = st.segmented_control("What is hedged", hedge_names, default=hedge_names[0],
                                            key="hedge_choice",
                                            help="LME metals = copper, brass (copper + zinc) and aluminium futures. "
                                                 "+ carbon steel = steel HRC futures as well (thinner market, basis risk "
                                                 "vs CRU coil).")
        units = st.number_input("Units in the order", min_value=1, value=100, step=10, key="units", width=180)
    if hedge_choice is None:
        hedge_choice = hedge_names[0]
    without = hedges[hedges["hedge"] == "no hedge"]
    hedged = hedges[(hedges["hedge"] == hedge_choice) & (hedges["locked"] == "at the quote")]
    hedged_late = hedges[(hedges["hedge"] == hedge_choice) & (hedges["locked"] == "at signature")]
    metals = replay.metal_content({product: data["masses"][product]}).iloc[0]
    copper_tonnes = units * metals["copper_kg_per_unit"] / 1000
    with st.container(horizontal=True):
        st.metric("Fixed-price validity, no hedge", without["quote_validity"].iloc[0], border=True)
        st.metric("Locked at the quote", hedged["quote_validity"].iloc[0], border=True,
                  help=f"Hedged share of the RM cost today: {hedged['hedged_share_pct'].iloc[0]:.0f}%. The order is "
                       "not certain on that day: a forward on a lost offer is a bet; an option is not.")
        st.metric("Locked at signature", hedged_late["quote_validity"].iloc[0], border=True,
                  help=f"The customer signs on the offer's last day and the metal is bought "
                       f"{config.METAL_PURCHASE_LAG_MONTHS} month later: the hedge only covers that last month.")
        st.metric("Copper to hedge for this order", f"{copper_tonnes:,.1f} t", border=True,
                  help=f"{metals['copper_kg_per_unit']:.1f} kg per unit (incl. the copper in brass); one LME lot = "
                       f"{config.LME_LOT_TONNES:.0f} t, i.e. about {metals['units_per_copper_lot']:.0f} units")

    hedge_scenario = hedging.run({product: data["cost_history"][product]}, rules, data["lme_history"],
                                 hedge_set=hedge_choice, tolerance_pts=tolerance, max_buffer_pct=max_buffer)
    with st.container(border=True):
        st.subheader("When does hedging beat a bigger buffer?")
        st.caption(f"Markup a firm {horizon}-month price must include to cover the 1-in-10 bad case, all costs included")
        firm = hedge_scenario["firm_price"][hedge_scenario["firm_price"]["horizon_m"] == horizon]
        st.dataframe(firm[["strategy", "markup_pct", "buffer_pct", "mechanism", "saving_vs_buffer_pct"]],
                     hide_index=True, alt="Markup a firm price needs with each protection", column_config={
            "strategy": "Protection",
            "markup_pct": st.column_config.NumberColumn("Markup needed (% of price)", format="%.2f"),
            "buffer_pct": st.column_config.NumberColumn("of which buffer", format="%.2f"),
            "mechanism": "Rule",
            "saving_vs_buffer_pct": st.column_config.NumberColumn("Saving vs buffer alone", format="%+.2f"),
        })
        windows = hedge_scenario["windows"][hedge_scenario["windows"]["horizon_m"] == horizon]
        orders = hedging.win_rate_break_even(windows)
        first = orders.iloc[0]
        if first["price_lower_pts"] <= 0:
            orders_text = "Options do not lower the firm price here: a buffer alone is simpler."
        elif orders["offers_per_extra_order"].isna().any():
            orders_text = (f"Options make the firm price {first['price_lower_pts']:.2f} pt cheaper and earn at least "
                           "as much per order: they win even with the same win rate.")
        else:
            orders_text = (f"Options make the firm price {first['price_lower_pts']:.2f} pt cheaper for the same "
                           f"protection. With the same win rate, the bigger buffer would earn "
                           f"{first['margin_lower_pts']:.2f} pt more per order won (the customer pays for the "
                           f"protection), so the options pay off if the lower price wins one more order every "
                           f"{orders['offers_per_extra_order'].min():,.0f} to {orders['offers_per_extra_order'].max():,.0f} "
                           f"offers (order margin 20 to 40% of the price, unknown; assumed win rate "
                           f"{config.WIN_RATE:.0%}). No quote data to check it: Schneider's quote history would.")
        st.markdown(orders_text)

    st.markdown("**Locking the metal: at the quote or at signature**")
    comparison = without[["horizon_m", "margin_at_risk_pts", "mechanism"]].rename(
        columns={"margin_at_risk_pts": "risk_none", "mechanism": "rule_none"}).merge(
        hedged[["horizon_m", "margin_at_risk_pts", "mechanism"]].rename(
            columns={"margin_at_risk_pts": "risk_quote", "mechanism": "rule_quote"}), on="horizon_m").merge(
        hedged_late[["horizon_m", "margin_at_risk_pts", "mechanism"]].rename(
            columns={"margin_at_risk_pts": "risk_signature", "mechanism": "rule_signature"}), on="horizon_m")
    st.dataframe(comparison, hide_index=True, alt="Margin at risk by lock date", column_config={
        "horizon_m": st.column_config.NumberColumn("Period (months)"),
        "risk_none": st.column_config.NumberColumn("Margin at risk, no hedge (pts)", format="%.2f"),
        "rule_none": "Rule, no hedge",
        "risk_quote": st.column_config.NumberColumn("Locked at the quote (pts)", format="%.2f"),
        "rule_quote": "Rule, locked at the quote",
        "risk_signature": st.column_config.NumberColumn("Locked at signature (pts)", format="%.2f"),
        "rule_signature": "Rule, locked at signature",
    })
    st.caption("Replay of every past window since 2016 (today's BOM at the prices of the time), the same method with and "
               "without the hedge. A hedge only protects from the day it is placed: with the metal bought about a month "
               "after signature, most of the risk is while the offer is open.")

    with st.expander("Past windows in detail: the margin with each strategy", icon=":material/history:"):
        st.markdown(f"**Costed scenario, {horizon} months:** margin impact in points of price (> 0 = better than planned)")
        strategy_columns = {}
        for strategy in hedging.STRATEGIES:
            strategy_columns[strategy] = st.column_config.NumberColumn(strategy.capitalize(), format="%+.2f")
        paths = hedge_scenario["paths"][hedge_scenario["paths"]["horizon_m"] == horizon]
        path_settings = {"case": "Past window", "quote_month": "Quote", "purchase_month": "Metal bought",
                         "cost_move_pct": st.column_config.NumberColumn("RM cost move", format="%+.1f%%"),
                         "customer_price_move_pts": st.column_config.NumberColumn("Customer price, clause (pts)",
                                                                                  format="%+.2f")}
        path_settings.update(strategy_columns)
        st.dataframe(paths[["case", "quote_month", "purchase_month", "cost_move_pct"] + hedging.STRATEGIES
                           + ["customer_price_move_pts"]], hide_index=True, alt="Three telling past windows",
                     column_config=path_settings)
        spread = hedge_scenario["stability"][hedge_scenario["stability"]["horizon_m"] == horizon]
        st.dataframe(spread[["strategy", "mean_pts", "std_pts", "worst_decile_pts", "worst_pts",
                             "losing_over_tolerance_pct", "customer_price_std_pts"]], hide_index=True,
                     alt="Margin stability of each strategy over every past window", column_config={
            "strategy": "Every window since 2016",
            "mean_pts": st.column_config.NumberColumn("Average (pts)", format="%+.2f"),
            "std_pts": st.column_config.NumberColumn("Spread of margin (std, pts)", format="%.2f"),
            "worst_decile_pts": st.column_config.NumberColumn("Average of the worst 10% (pts)", format="%+.2f"),
            "worst_pts": st.column_config.NumberColumn("Worst (pts)", format="%+.2f"),
            "losing_over_tolerance_pct": st.column_config.NumberColumn(f"Losing > {tolerance:.1f} pt", format="%.0f%%"),
            "customer_price_std_pts": st.column_config.NumberColumn("Spread of customer price (pts)", format="%.2f"),
        })
        cost = hedge_scenario["costs"][hedge_scenario["costs"]["horizon_m"] == horizon].iloc[0]
        st.caption(f"A forward placed today: carry {cost['carry_pct']:+.2f}% (LME 3-month vs cash), fees and margin "
                   f"funding included {cost['forward_total_pct']:+.2f}% of the hedged notional = "
                   f"{cost['forward_total_pts']:+.3f} pts of price. A call option: {cost['option_premium_pct']:.2f}% = "
                   f"{cost['option_total_pts']:.3f} pts for one order; covering every open offer with an assumed "
                   f"{config.WIN_RATE:.0%} win rate: {cost['option_every_offer_pts']:.2f} pts per order won. Margin "
                   f"calls can reach {cost['margin_call_peak_pct']:.0f}% of the notional when metals fall (cash, "
                   "recovered at purchase). Averages favour hedges because metals rose over 2016-26; the real cost is "
                   "the windfall given up when metals fall. Steel futures have no carry data here.")

# 7. Stress tests: named scenarios and the 10-year replay ---------------------------------------------------
with stress_tab:
    st.subheader("Named scenarios: what would it do to this quote?")
    kind = st.segmented_control("Scenario type", ["Real episodes", "What-if shocks"], default="Real episodes",
                                key="scenario_kind",
                                help="Real episodes: each material's own move from a past start month, applied to today's "
                                     "costs (real prices from 2012). What-if shocks: each factor moves by its own 1-in-20 "
                                     "six-month move, other things equal.")
    if kind is None:
        kind = "Real episodes"
    product_rules = rules[rules["product"] == product]
    long_costs = data["long_costs"][product]
    today_costs = long_costs.iloc[-1]
    if kind == "Real episodes":
        episode_names = [name for _, name, _, _ in config.SCENARIO_EPISODES]
        episode_name = st.selectbox("Episode", episode_names, index=episode_names.index("2020-21 reopening surge"),
                                    key="episode")
        _, _, episode_start, episode_event = [e for e in config.SCENARIO_EPISODES if e[1] == episode_name][0]
        episodes = stress_scenarios.episode_table({product: long_costs}, product_rules, forecasts, data["copper_vol"])
        episodes = episodes[episodes["scenario"] == episode_name]
        st.caption(f"From {episode_start}: {episode_event}. Each material repeats its own move of that time.")
        st.dataframe(episodes[["horizon_m", "cost_change_pct", "no_protection_pts", "todays_rule_pts",
                               "customer_pays_pts", "metals_locked_at_quote_pts", "metals_locked_at_signature_pts",
                               "option_pts", "option_every_offer_pts"]], hide_index=True,
                     alt="Margin in the chosen episode with each protection", column_config={
            "option_pts": st.column_config.NumberColumn("Option, sized to win rate (pts)", format="%+.2f"),
            "option_every_offer_pts": st.column_config.NumberColumn("Option on every offer (pts)", format="%+.2f"),
            "horizon_m": st.column_config.NumberColumn("Period (months)"),
            "cost_change_pct": st.column_config.NumberColumn("RM cost change", format="%+.1f%%"),
            "no_protection_pts": st.column_config.NumberColumn("Margin, no protection (pts)", format="%+.2f"),
            "todays_rule_pts": st.column_config.NumberColumn("Margin, today's rule (pts)", format="%+.2f"),
            "customer_pays_pts": st.column_config.NumberColumn("Customer pays, clause (pts)", format="%+.2f"),
            "metals_locked_at_quote_pts": st.column_config.NumberColumn("Metals locked at quote (pts)", format="%+.2f"),
            "metals_locked_at_signature_pts": st.column_config.NumberColumn("Locked at signature (pts)",
                                                                            format="%+.2f"),
        })
        changes = stress_scenarios.episode_changes(long_costs, episode_start, horizon, today_costs)
    else:
        shock_names = [name for name, _, _ in config.SCENARIO_SHOCKS]
        shock_name = st.selectbox("Shock", shock_names, key="shock")
        _, shock_story, directions = [s for s in config.SCENARIO_SHOCKS if s[0] == shock_name][0]
        factor_moves = stress_scenarios.scenario_factor_moves(directions, data["shock_sizes"])
        changes = stress_scenarios.shock_changes(today_costs, factor_moves, data["value_mix"])
        locked_changes = stress_scenarios.shock_changes(today_costs, factor_moves, data["value_mix"],
                                                        locked=stress_scenarios.LME_COMPONENTS)
        st.caption(f"{shock_story.capitalize()}. "
                   + ", ".join(f"{factor} {value * 100:+.0f}%" for factor, value in factor_moves.items())
                   + " (each factor's own 1-in-20 six-month move); other prices unchanged.")
        premium_rate = stress_scenarios.option_premium_rate(float(data["copper_vol"].iloc[-1]),
                                                            config.SCENARIO_SHOCK_MONTHS)
        unprotected_pts = -changes.sum() / price * 100
        option_pts = -stress_scenarios.with_option(changes, today_costs, premium_rate) / price * 100
        with st.container(horizontal=True):
            st.metric("RM cost change", f"{changes.sum() / today_costs.sum() * 100:+.1f}%", border=True)
            st.metric("Margin, no protection", f"{unprotected_pts:+.2f} pts", border=True)
            st.metric("Margin, LME metals locked before", f"{-locked_changes.sum() / price * 100:+.2f} pts", border=True)
            st.metric("With an option (sized to the win rate)", f"{option_pts:+.2f} pts", border=True,
                      help=f"A {config.SCENARIO_SHOCK_MONTHS}-month call on copper, brass and aluminium, premium "
                           f"included. Every offer covered in full: "
                           f"{stress_scenarios.every_offer(unprotected_pts, option_pts):+.2f} pts.")
    if changes is not None:
        detail = stress_scenarios.contributions(changes, price)
        detail["material"] = [MATERIAL_NAMES.get(key, key) for key in detail["material"]]
        st.dataframe(detail, hide_index=True, alt="Cost change per material in the scenario", column_config={
            "material": "Material",
            "change_eur": st.column_config.NumberColumn("Cost change (EUR per unit)", format="%+.0f"),
            "margin_pts": st.column_config.NumberColumn("Margin impact (pts)", format="%+.2f"),
            "share_of_change_pct": st.column_config.NumberColumn("Share of the change", format="%.0f%%"),
        })
        st.caption("The materials' changes add up exactly to the product's change (no double counting).")
    with st.expander("Break-even: which move uses up the margin tolerance?", icon=":material/balance:"):
        break_even_table = stress_scenarios.break_even({product: today_costs.to_dict()}, product_rules,
                                                       data["shock_sizes"], data["value_mix"], tolerance_pts=tolerance)
        st.dataframe(break_even_table[break_even_table["times_1_in_20"] < 10][
                         ["factor", "break_even_move_pct", "one_in_20_move_pct", "times_1_in_20"]], hide_index=True,
                     alt="Break-even move of each price factor", column_config={
            "factor": "Price factor",
            "break_even_move_pct": st.column_config.NumberColumn(f"Move that costs {tolerance:.1f} pt", format="%+.0f%%"),
            "one_in_20_move_pct": st.column_config.NumberColumn("Its 1-in-20 six-month move", format="%+.0f%%"),
            "times_1_in_20": st.column_config.NumberColumn("Break-even / 1-in-20", format="%.2f"),
        })
        st.caption("Fixed price with no protection. Below 1: a 1-in-20 move of that factor alone uses up the tolerance.")
    with st.expander("How today's rule would have fared (every window since 2016)", icon=":material/history:"):
        replayed = replay.replay_rule(data["cost_history"], forecasts, product_rules)
        period_columns = ["beaten_all_pct"] + [f"beaten_{label}_pct" for label, _, _ in config.REPLAY_PERIODS]
        column_settings = {"horizon_m": st.column_config.NumberColumn("Period (months)"), "mechanism": "Rule"}
        for column in period_columns:
            label = column.replace("beaten_", "").replace("_pct", "")
            column_settings[column] = st.column_config.NumberColumn(f"P90 beaten {label}", format="%.0f%%")
        column_settings["loss_worst_2021-22_pts"] = st.column_config.NumberColumn(
            "Worst loss beyond quote 2021-22 (pts)", format="%.2f")
        st.dataframe(replayed[["horizon_m", "mechanism"] + period_columns + ["loss_worst_2021-22_pts"]],
                     hide_index=True, alt="Today's rule replayed on every past window", column_config=column_settings)
        st.caption("Share of past windows whose cost rise beat today's P90 (design 10%). The products' walk-forward "
                   "backtest starts in 2022; this replay covers 2017-21 as well. Empty loss = indexation caps it at "
                   "the tolerance.")

# 8. Assumptions and method ---------------------------------------------------------------------------------
with method_tab:
    st.subheader("Why these settings")
    st.markdown(
        f"- **Margin loss accepted without a clause** (default {config.MARGIN_TOLERANCE_PTS:.1f} pt of price): about "
        "one year of Schneider's margin progress (adjusted EBITA margin +0.5 pt in 2025, target +0.5 to +0.8 pt in "
        "2026, public results). It also sets the clause trigger.\n"
        f"- **Largest competitive buffer** (default {config.MAX_BUFFER_PCT:.0f}% of price): an assumption on the "
        "largest markup a customer accepts before the price stops being competitive; a larger cap gives longer firm "
        "prices.\n"
        "- **Competitiveness is a threshold, not a curve.** The challenge has no quote data (won or lost by price), and "
        f"the {config.WIN_RATE:.0%} win rate is an assumption. With Schneider's quote history (price offered, firm or "
        "indexed, validity, competitor, won or lost), the win rate could be measured against the price, and the buffer "
        "set to maximise the expected margin.\n"
        "- **Selling prices** are placeholders from the challenge's synthetic price benchmark: enter the real offer "
        "price in the left panel.")

    with st.expander("Where the rule flips: raw materials as a share of the price", icon=":material/swap_vert:"):
        flips = replay.flip_points(rules, forecasts, tolerance_pts=tolerance, max_buffer_pct=max_buffer)
        ranges = replay.validity_ranges(flips)
        flips = flips[flips["product"] == product]
        holds = ranges[ranges["product"] == product].iloc[0]
        st.dataframe(flips[["horizon_m", "fixed_up_to_pct", "fixed_with_buffer_up_to_pct"]], hide_index=True,
                     alt="Raw-material share of the price at which the rule flips", column_config={
            "horizon_m": st.column_config.NumberColumn("Period (months)"),
            "fixed_up_to_pct": st.column_config.NumberColumn("Fixed price up to", format="%.1f%%"),
            "fixed_with_buffer_up_to_pct": st.column_config.NumberColumn("Fixed + buffer up to", format="%.1f%%"),
        })
        if holds["validity_months"] > 0:
            holds_text = (f"The fixed-price validity stays at {holds['validity_months']} months for a share between "
                          f"{holds['holds_from_pct']:.1f}% and {holds['holds_to_pct']:.1f}%.")
        else:
            holds_text = (f"No fixed-price period at this share: a fixed price needs a share below "
                          f"{holds['holds_from_pct']:.1f}%.")
        st.caption(f"RM cost = {holds['rm_share_now_pct']:.1f}% of the price today. {holds_text} Bought-in parts can "
                   "pass part of their metal cost through, so the exposed share can be higher than the priced BOM.")

    with st.expander("Copper / aluminium: which LME reference to quote on", icon=":material/insights:"):
        st.caption("Every past quote month replayed: shortfall = LME cash paid at delivery / reference - 1 "
                   "(positive = margin lost).")
        lme_view = data["lme_summary"][data["lme_summary"]["horizon_m"] == horizon]
        st.dataframe(lme_view, hide_index=True, alt="LME reference backtest", column_config={
            "bias_pct": st.column_config.NumberColumn("Bias", format="%+.1f%%"),
            "mae_pct": st.column_config.NumberColumn("MAE", format="%.1f%%"),
            "p90_shortfall_pct": st.column_config.NumberColumn("P90 shortfall", format="%.1f%%"),
            "worst_shortfall_pct": st.column_config.NumberColumn("Worst", format="%.1f%%"),
            "share_loss_over_5pct": st.column_config.NumberColumn("Offers losing > 5%", format="%.0f%%"),
        })

    with st.expander("Sensitivity to data assumptions (BOM version, Other mass, plastic levels)",
                     icon=":material/compare_arrows:"):
        sens = data["sensitivities"]
        sens = sens[(sens["product"] == product) & (sens["horizon_m"] == horizon)]
        st.dataframe(sens.drop(columns=["product", "horizon_m"]), hide_index=True,
                     alt="Sensitivity of the rule to data assumptions", column_config={
            "rm_cost_pct_of_price": st.column_config.NumberColumn("RM cost / price", format="%.1f%%"),
            "p90_index_change_pct": st.column_config.NumberColumn("P90 cost change", format="%+.1f%%"),
            "margin_at_risk_pts": st.column_config.NumberColumn("Margin at risk (pts)", format="%.2f"),
            "indexation_trigger_pct": st.column_config.NumberColumn("Index trigger", format="±%.1f%%"),
        })
        st.caption("Computed at the default selling prices and thresholds (python -m src.run).")

    with st.expander("Method and limits", icon=":material/info:"):
        st.markdown(
            "- RM cost = BOM mass x EUR/t (CRU steel, LME copper / aluminium, assumed plastic levels scaled by the EU "
            f"plastics PPI). EUR values and cost weights at {config.COST_BASE_MONTH}.\n"
            f"- BOM: the latest BOM file of the challenge ({config.BOM_VERSION}). Brass = 63% copper + 37% zinc; "
            "epoxy = the client's epoxy price; unpriced mass held flat.\n"
            "- Product-level ranges come from the BOM cost index forecast; material ranges from each material "
            "forecast.\n"
            "- Only the raw-material content is modelled: conversion, labour and purchased-part margins are assumed "
            "stable.\n"
            "- Selling prices are placeholders; enter the real offer price in the left panel."
        )
