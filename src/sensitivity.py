"""Data-assumption sensitivities carried all the way to the quote rules.

Data assumptions that could matter to the result get a sensitivity. Each variant
rebuilds the BOM cost index, forecasts it with the registry's (naive) model and
the interval method chosen on its backtest, the same for every variant (the
official rules use the shipped forecasts, config.USE_SHIPPED_FORECASTS), and
recomputes the quote rules. Variants:
    main                  latest BOM, unpriced mass held flat, assumed plastic levels
    bom_xlsx_18nov        previous BOM version (xlsx)
    bom_csv_12nov         earlier BOM version (csv)
    other_renormalised    unpriced mass moves like the priced basket (instead of flat)
    plastics_minus30      assumed plastic EUR/t levels -30%
    plastics_plus30       assumed plastic EUR/t levels +30%
"""

import pandas as pd  # tables

import config  # BOM settings and sensitivity sizes
from src import bom  # BOM cost index
from src import quote_rules  # offer terms
from src import scenarios  # BOM cost scenarios
from src.data import load_bom  # BOM components
from src.forecast import official_forecasts, run_backtests  # the registry's model (the naive benchmark)

PLASTIC_COLUMNS = ["PLASTIC_PET", "PLASTIC_PBT", "PLASTIC_ETP", "PLASTIC_COMMODITY"]


# 1. Variant definitions ------------------------------------------------------------------
def variant_settings():
    """Return {variant: (bom version, flat method, plastic level factor)}."""
    size = config.PLASTIC_LEVEL_SENSITIVITY
    return {
        "main": (config.BOM_VERSION, config.FLAT_COST_METHOD, 1.0),
        "bom_xlsx_18nov": ("xlsx", config.FLAT_COST_METHOD, 1.0),
        "bom_csv_12nov": ("csv", config.FLAT_COST_METHOD, 1.0),
        "other_renormalised": (config.BOM_VERSION, "renormalise", 1.0),
        "plastics_minus30": (config.BOM_VERSION, config.FLAT_COST_METHOD, 1.0 - size),
        "plastics_plus30": (config.BOM_VERSION, config.FLAT_COST_METHOD, 1.0 + size),
    }


def scaled_plastics(panel, factor):
    """Copy of the panel with the assumed plastic EUR/t levels multiplied by `factor`."""
    scaled = panel.copy()
    for column in PLASTIC_COLUMNS:
        scaled[column] = panel[column] * factor
    return scaled


def variant_indices(panel):
    """Return {variant: {product: (index Series, cost DataFrame)}}."""
    settings = variant_settings()
    result = {}
    for variant in settings:
        version, method, factor = settings[variant]
        variant_panel = scaled_plastics(panel, factor)
        products = load_bom.build_components(version, [])
        result[variant] = {}
        for product_id in products:
            index, costs = bom.bom_index(variant_panel, products[product_id], method=method)
            result[variant][product_id] = (index, costs)
    return result


# 2. Forecast and quote rules per variant -----------------------------------------------------
def variant_rules(panel, chosen_methods, prices=None):
    """Quote rules for every variant: one row per variant x product x horizon."""
    indices = variant_indices(panel)
    rows = []
    for variant in indices:
        targets = {}
        model_ids = {}
        costs_by_product = {}
        for product_id in indices[variant]:
            index, costs = indices[variant][product_id]
            target_id = f"{product_id}|{variant}"
            targets[target_id] = (index.dropna(), "bom_index", "EU")
            model_ids[target_id] = product_id
            costs_by_product[target_id] = costs
        backtest = run_backtests(targets, panel, model_ids)
        forecasts = official_forecasts(targets, panel, backtest, chosen_methods, model_ids)

        origin_costs = scenarios.cost_at_origin(costs_by_product)
        scenario_table = scenarios.product_scenarios(forecasts, origin_costs)
        variant_prices = {}
        for target_id in targets:
            product_id = model_ids[target_id]
            if prices is None:
                variant_prices[target_id] = config.UNIT_PRICE_EUR[product_id]
            else:
                variant_prices[target_id] = prices[product_id]
        rules = quote_rules.quote_rules(scenario_table, prices=variant_prices)
        for _, rule in rules.iterrows():
            product_id = model_ids[rule["product"]]
            upside = scenario_table[(scenario_table["product"] == rule["product"]) & (scenario_table["horizon_m"] == rule["horizon_m"])
                                    & (scenario_table["scenario"] == "upside")].iloc[0]
            rows.append({
                "variant": variant, "product": product_id, "horizon_m": rule["horizon_m"],
                "rm_cost_pct_of_price": rule["rm_cost_now_eur"] / rule["price_eur"] * 100,
                "p90_index_change_pct": upside["index_change_pct"],
                "margin_at_risk_pts": rule["margin_at_risk_pts"],
                "mechanism": rule["mechanism"],
                "indexation_trigger_pct": rule["indexation_trigger_pct"],
            })
    return pd.DataFrame(rows)


def material_change(table):
    """Return the variant rows whose mechanism differs from the `main` variant (empty = robust)."""
    main = table[table["variant"] == "main"]
    changed = []
    for _, row in table.iterrows():
        if row["variant"] == "main":
            continue
        reference = main[(main["product"] == row["product"]) & (main["horizon_m"] == row["horizon_m"])].iloc[0]
        if row["mechanism"] != reference["mechanism"]:
            changed.append(row)
    return pd.DataFrame(changed)
