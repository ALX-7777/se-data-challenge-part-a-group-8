"""Tests of the timing and quote-rule refinements (no data needed, except the last one).

Publication lag, LME reference backtest, base date of the cost index, metal
reference in the quote rules, procurement levers, sensitivity variants.
"""

import numpy as np  # synthetic numbers
import pandas as pd  # tables
import pytest  # test framework

import config  # settings under test
from src import bom  # flat cost at the base month
from src import lme_reference  # LME reference backtest
from src import quote_rules  # metal reference and levers
from src.backtest.harness import backtest_series  # rolling-origin loop
from src.checks import assert_published, real_time_view  # publication-lag guards
from src.forecast import lag_of  # lag per target


def monthly_frame(n_months, columns, start="2016-11-01"):
    """Synthetic positive monthly panel."""
    index = pd.date_range(start, periods=n_months, freq="MS")
    data = {}
    for column in columns:
        data[column] = 100 * np.exp(np.cumsum(np.full(n_months, 0.01)))
    return pd.DataFrame(data, index=index)


# 1. Publication lag -------------------------------------------------------------------
def test_real_time_view_masks_unpublished_months():
    panel = monthly_frame(40, ["S09", "E01"])
    origin = panel.index[-1]
    view = real_time_view(panel, origin, {"S09": 2})
    assert view["S09"].last_valid_index() == origin - pd.DateOffset(months=2)
    assert view["E01"].last_valid_index() == origin  # market price: no lag


def test_assert_published_raises_on_unpublished_value():
    panel = monthly_frame(40, ["S09"])
    with pytest.raises(ValueError):
        assert_published(panel, panel.index[-1], {"S09": 2})


def test_backtest_context_respects_publication_lag():
    seen = []

    def spy_model(train_log, h, origin, context=None):
        """Record the last S09 date the model sees."""
        seen.append((context["S09"].last_valid_index(), origin))
        last = float(train_log.iloc[-1])
        return {0.1: last, 0.5: last, 0.9: last}

    context_panel = monthly_frame(60, ["S09"])
    series = monthly_frame(60, ["X"])["X"]
    backtest_series(series, "X", {"spy": spy_model}, [3], 36, context_panel)
    lag = config.PUBLICATION_LAG_MONTHS["S09"]
    for last_seen, origin in seen:
        if config.APPLY_PUBLICATION_LAG:
            assert last_seen <= origin - pd.DateOffset(months=lag)


def test_lag_of_targets():
    assert lag_of("S09") == 2
    assert lag_of("L01") == 0


# 2. LME reference backtest ---------------------------------------------------------------
def lme_prices():
    """Cash rises 1% a month; 3-month = cash + 0.5%."""
    index = pd.date_range("2016-01-01", periods=24, freq="MS")
    cash = pd.Series(1000 * 1.01 ** np.arange(24), index=index)
    return pd.DataFrame({"cash": cash, "three_m": cash * 1.005})


def test_reference_values():
    prices = lme_prices()
    quote = prices.index[5]
    assert lme_reference.reference_value(prices, "cash_at_quote", quote, 3) == pytest.approx(prices["cash"].iloc[5])
    assert lme_reference.reference_value(prices, "3m_at_quote", quote, 3) == pytest.approx(prices["three_m"].iloc[5])
    assert lme_reference.reference_value(prices, "cash_avg3_at_quote", quote, 3) == pytest.approx(prices["cash"].iloc[3:6].mean())
    assert lme_reference.reference_value(prices, "indexed_cash_m1", quote, 3) == pytest.approx(prices["cash"].iloc[7])
    assert lme_reference.reference_value(prices, "indexed_cash_avg3_m1", quote, 3) == pytest.approx(prices["cash"].iloc[5:8].mean())


def test_reference_missing_month_returns_none():
    prices = lme_prices()
    assert lme_reference.reference_value(prices, "cash_avg3_at_quote", prices.index[0], 3) is None


def test_rising_market_indexed_beats_fixed():
    summary = lme_reference.summarise(lme_reference.evaluate_references({"CU": lme_prices()}, [3]))
    fixed = summary[summary["reference"] == "cash_at_quote"].iloc[0]
    indexed = summary[summary["reference"] == "indexed_cash_m1"].iloc[0]
    assert fixed["bias_pct"] == pytest.approx((1.01 ** 3 - 1) * 100)
    assert indexed["p90_shortfall_pct"] < fixed["p90_shortfall_pct"]
    # every reference scored on the same quote months
    assert summary["n"].nunique() == 1


def test_recommend_products_without_copper():
    summary = lme_reference.summarise(lme_reference.evaluate_references({"CU": lme_prices(), "AL": lme_prices()}))
    origin_costs = {"P": {"Aluminium": 10.0, "Carbon steel": 500.0}}
    table = lme_reference.recommend(summary, origin_costs, prices={"P": 10000.0}, tolerance_pts=0.5)
    assert set(table["best_fixed"]) == {"AL 3m_at_quote"}
    assert set(table["metal_only_advice"]) == {"fixed metal price is enough"}


# 3. Quote rules: metal reference follows the mechanism --------------------------------------
def test_metal_reference_follows_mechanism():
    rules = pd.DataFrame({"product": ["P", "P"], "horizon_m": [3, 9], "mechanism": ["fixed price + buffer", "indexation clause"]})
    recommendation = pd.DataFrame({"product": ["P", "P"], "horizon_m": [3, 9],
                                   "best_fixed": ["CU 3m_at_quote", "CU 3m_at_quote"],
                                   "best_indexed": ["CU indexed_cash_m1", "CU indexed_cash_m1"]})
    table = quote_rules.attach_metal_reference(rules, recommendation)
    assert list(table["metal_reference"]) == ["price on CU 3m_at_quote", "index on CU indexed_cash_m1"]


def test_procurement_levers_rank_and_skip_flat():
    rows = []
    for material, up in [("Copper", 50.0), ("Carbon steel", 10.0), ("FLAT", 0.0)]:
        for scenario, delta in [("downside", -up), ("baseline", 0.0), ("upside", up)]:
            rows.append({"product": "P", "horizon_m": 9, "scenario": scenario, "material": material,
                         "driver": "x", "cost_now_eur": 100.0, "delta_eur": delta})
    table = quote_rules.procurement_levers(pd.DataFrame(rows), prices={"P": 10000.0}, horizon=9)
    assert list(table["material"]) == ["Copper", "Carbon steel"]
    assert table["margin_pts_at_risk"].iloc[0] == pytest.approx(0.5)
    assert table["lever"].iloc[0] == config.PROCUREMENT_LEVERS["Copper"]


# 4. Base date ----------------------------------------------------------------------------------
def test_flat_cost_uses_base_month_prices():
    index = pd.date_range("2026-07-01", periods=3, freq="MS")
    priced = pd.DataFrame({"A": [100.0, 200.0, 300.0]}, index=index)
    components = [{"kind": "priced", "mass_kg": 10.0}, {"kind": "flat", "mass_kg": 5.0}]
    # 300 EUR for 10 kg at 2026-09 -> 30 EUR/kg -> 5 kg flat = 150 EUR
    assert bom.flat_cost(priced, components, "2026-09") == pytest.approx(150.0)


# 5. Sensitivity variants (data needed) ----------------------------------------------------------
def test_main_variant_matches_main_bom_index(built):
    from src import sensitivity  # imported here: needs the panel
    variants = sensitivity.variant_indices(built["panel"])
    for product_id in variants["main"]:
        index = variants["main"][product_id][0]
        main = built["bom_index"][f"{product_id}|{config.BOM_VERSION}|{config.FLAT_COST_METHOD}"]
        assert np.allclose(index.dropna().to_numpy(), main.dropna().to_numpy())
