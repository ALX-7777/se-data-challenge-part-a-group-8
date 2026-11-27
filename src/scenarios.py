"""BOM cost scenarios: raw-material cost per product unit (EUR) at P10 / P50 / P90.

Scenario names follow raw-material prices:
    downside = RM prices at P10 (cheaper), baseline = P50, upside = P90 (dearer).

Top-down: the product cost moves with its BOM index forecast (one calibrated
distribution per product). Bottom-up: each material moves with its own forecast,
which explains the change in EUR per material. Summing every material's P90
overstates the product P90 because materials rarely all hit P90 together; the
decision tool shows the sum next to the product-level change (Cost outlook tab).
"""

import pandas as pd  # tables

import config  # scenarios and BOM settings
from src.data import load_bom  # BOM components

# component key -> forecast target whose ratio moves its EUR/t level
COMPONENT_DRIVER = {
    "Carbon steel": "L01", "Carbon steel (to confirm)": "L01",
    "Stainless steel": "L02", "Galvanised steel": "L03",
    "Copper": "D01", "Aluminium": "D02",
    "PET": "S11", "PBT": "S11", "ETP": "S11",
    # Epoxy is not a CSV target: its change follows the EU plastics PPI here
    # (its cost level is the client epoxy price). Brass follows copper, which makes up most of its value
    # (63 % copper by mass, and copper costs several times more than zinc per tonne).
    "Epoxy": "S11", "Commodity plastic": "S11", "Brass": "D01",
}


def cost_at_origin(costs_by_product):
    """Return {product: {component: EUR per unit at the last month}} from the BOM cost tables."""
    result = {}
    for product_id in costs_by_product:
        costs = costs_by_product[product_id]
        last_row = costs.iloc[-1]
        components = {}
        for name in last_row.index:
            components[name] = float(last_row[name])
        result[product_id] = components
    return result


def forecast_ratio(forecasts, target_id, horizon, quantile_column):
    """Forecast level / last observed level for one target, horizon and quantile."""
    row = forecasts[(forecasts["target_id"] == target_id) & (forecasts["horizon_m"] == horizon)].iloc[0]
    return float(row[quantile_column] / row["last_value"])


def product_scenarios(forecasts, origin_costs):
    """Top-down scenario table: one row per product x horizon x scenario."""
    rows = []
    for product_id in origin_costs:
        cost_now = sum(origin_costs[product_id].values())
        for h in config.HORIZONS:
            for scenario in config.SCENARIOS:
                column = f"p{int(config.SCENARIOS[scenario] * 100)}"
                ratio = forecast_ratio(forecasts, product_id, h, column)
                rows.append({
                    "product": product_id, "horizon_m": h, "scenario": scenario,
                    "index_change_pct": (ratio - 1.0) * 100,
                    "rm_cost_now_eur": cost_now,
                    "rm_cost_eur": cost_now * ratio,
                    "delta_eur": cost_now * (ratio - 1.0),
                })
    return pd.DataFrame(rows)


def material_drivers(forecasts, origin_costs):
    """Bottom-up table: EUR change per material, per product x horizon x scenario."""
    rows = []
    for product_id in origin_costs:
        for h in config.HORIZONS:
            for scenario in config.SCENARIOS:
                column = f"p{int(config.SCENARIOS[scenario] * 100)}"
                for component in origin_costs[product_id]:
                    cost_now = origin_costs[product_id][component]
                    if component == "FLAT":
                        ratio = 1.0
                        driver = "held flat"
                    else:
                        driver = COMPONENT_DRIVER[component]
                        ratio = forecast_ratio(forecasts, driver, h, column)
                    rows.append({
                        "product": product_id, "horizon_m": h, "scenario": scenario,
                        "material": component, "driver": driver,
                        "cost_now_eur": cost_now, "cost_eur": cost_now * ratio,
                        "delta_eur": cost_now * (ratio - 1.0),
                    })
    return pd.DataFrame(rows)


def load_cost_history():
    """Read the main BOM cost tables written by build_panel: {product: month x component, EUR per unit}."""
    costs_by_product = {}
    for product_ref in config.PRODUCT_IDS:
        product_id = config.PRODUCT_IDS[product_ref]
        costs_by_product[product_id] = pd.read_parquet(config.DATA_PROCESSED / f"bom_costs_{product_id}.parquet")
    return costs_by_product


def load_origin_costs():
    """Cost per component at the origin, from the main BOM cost tables."""
    return cost_at_origin(load_cost_history())


def bom_masses(version=None):
    """Return {product: {component: mass_kg}} for display in the decision tool."""
    if version is None:
        version = config.BOM_VERSION
    products = load_bom.build_components(version, [])
    result = {}
    for product_id in products:
        masses = {}
        for component in products[product_id]:
            masses[component["key"]] = component["mass_kg"]
        result[product_id] = masses
    return result
