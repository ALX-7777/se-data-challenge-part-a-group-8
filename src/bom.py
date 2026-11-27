"""BOM material cost per unit and cost-weighted BOM index.

Weighting is by cost (mass x EUR/t), not by mass: one kg of copper moves the
product cost far more than one kg of steel.
Masses are fixed (today's BOM); prices move. Reference date for EUR values and
cost weights: config.COST_BASE_MONTH (the origin).
"""

import pandas as pd  # time series arithmetic

import config  # base dates and flat-cost method
from src.checks import to_month_start  # align the cost base month


def material_costs(panel, components, log=None):
    """Return a DataFrame of EUR cost per product unit for each priced component.

    Cost = mass_kg / 1000 x level (EUR/t). Missing levels at the ragged edge are
    carried forward by at most one month (e.g. CRU stainless ends in 2026-08).
    """
    costs = {}
    for component in components:
        if component["kind"] != "priced":
            continue
        level = panel[component["level_series"]]
        filled = level.ffill(limit=1)
        n_filled = int(filled.notna().sum() - level.notna().sum())
        if n_filled > 0 and log is not None:
            log.append(("bom", f"{component['level_series']}: {n_filled} month(s) carried forward for the BOM cost (ragged edge)."))
        costs[component["key"]] = component["mass_kg"] / 1000.0 * filled
    frame = pd.DataFrame(costs)
    return frame.dropna()


def flat_cost(priced_costs, components, base_month):
    """Constant EUR cost for the flat component.

    Its EUR/kg is set to the average EUR/kg of the priced basket in the cost base
    month (config.COST_BASE_MONTH = the origin), then held constant (zero inflation
    on the unknown part). If the base month is missing, the last month before it is used.
    """
    flat_mass = 0.0
    priced_mass = 0.0
    for component in components:
        if component["kind"] == "flat":
            flat_mass = flat_mass + component["mass_kg"]
        else:
            priced_mass = priced_mass + component["mass_kg"]
    base_rows = priced_costs[priced_costs.index <= to_month_start(base_month)]
    base_cost = float(base_rows.sum(axis=1).iloc[-1])
    eur_per_kg = base_cost / priced_mass
    return flat_mass * eur_per_kg


def bom_index(panel, components, method=None, base_year=None, log=None):
    """Return (index Series with base-year average = 100, cost DataFrame in EUR).

    method 'flat': the flat component is included at constant cost (valued at
    config.COST_BASE_MONTH prices).
    method 'renormalise': only priced materials are used.
    `base_year` is a display base only: it rescales the index, never the EUR costs.
    """
    if method is None:
        method = config.FLAT_COST_METHOD
    if base_year is None:
        base_year = config.INDEX_BASE_YEAR

    costs = material_costs(panel, components, log)
    if method == "flat":
        costs["FLAT"] = flat_cost(costs, components, config.COST_BASE_MONTH)
    elif method != "renormalise":
        raise ValueError(f"Unknown method: {method}")

    total = costs.sum(axis=1)
    base_value = total[total.index.year == base_year].mean()
    index = total / base_value * 100.0
    return index, costs
