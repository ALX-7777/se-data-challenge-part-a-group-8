"""Tests for today's quote rule replayed on history, the flip points and the hedging lever (no data needed)."""

import numpy as np  # synthetic numbers
import pandas as pd  # tables
import pytest  # approx comparisons

import config  # horizons, brass share, LME lot
from src import quote_rules  # the official rule
from src import replay  # replay, flip points, hedging


def two_component_costs():
    """EUR per unit: copper doubles during 2021 then stays high; steel is flat."""
    months = pd.date_range("2019-01-01", "2023-12-01", freq="MS")
    copper = pd.Series(100.0, index=months)
    in_2021 = (months >= "2021-01-01") & (months <= "2021-12-01")
    copper[in_2021] = 100.0 * 2 ** (np.arange(1, 13) / 12)
    copper[months > "2021-12-01"] = 200.0
    return pd.DataFrame({"Copper": copper, "Carbon steel": 100.0}, index=months)


def test_window_moves_are_labelled_by_their_last_month():
    costs = two_component_costs()
    moves = replay.window_moves(costs, 3)
    assert moves.index.min() == costs.index.min() + pd.DateOffset(months=3)
    assert moves.index.max() == costs.index.max()  # no window ends after the last month
    total = costs.sum(axis=1)
    assert moves[pd.Timestamp("2021-06-01")] == pytest.approx(total["2021-06-01"] / total["2021-03-01"] - 1)


def test_a_hedged_component_keeps_its_quote_date_cost():
    costs = two_component_costs()
    assert np.allclose(replay.window_moves(costs, 6, hedged=["Copper"]), 0.0)  # copper locked, steel flat
    # unhedged, the steepest 6 months: copper 200 / sqrt(2) -> 200 with steel at 100
    assert replay.window_moves(costs, 6).max() == pytest.approx(300.0 / (200.0 / 2 ** 0.5 + 100.0) - 1)


def test_a_late_lock_lets_the_metal_move_until_then():
    costs = two_component_costs()
    late = replay.window_moves(costs, 6, hedged=["Copper"], lock_after=5)
    total = costs.sum(axis=1)
    month = pd.Timestamp("2021-12-01")  # window 2021-06 -> 2021-12, copper locked in 2021-11
    expected = (100.0 + costs.loc["2021-11-01", "Copper"]) / total["2021-06-01"] - 1
    assert late[month] == pytest.approx(expected)
    assert replay.lock_month("at the quote", 6) == 0
    assert replay.lock_month("at signature", 6) == 6 - config.METAL_PURCHASE_LAG_MONTHS


def test_replay_counts_todays_p90_and_the_loss_beyond_the_buffer():
    forecasts = pd.DataFrame([{"target_id": "P", "horizon_m": 3, "effective_h": 3, "last_value": 100.0,
                               "p50": 100.0, "p90": 110.0}])
    rules = pd.DataFrame([{"product": "P", "horizon_m": 3, "rm_cost_now_eur": 1000.0, "price_eur": 10000.0,
                           "mechanism": "fixed price + buffer", "indexation_trigger_pct": 5.0}])
    row = replay.replay_rule({"P": two_component_costs()}, forecasts, rules).iloc[0]
    total = two_component_costs().sum(axis=1)
    moves = (total.shift(-3) / total - 1).dropna()
    assert row["windows"] == len(moves)
    assert row["beaten_all_pct"] == pytest.approx((moves > 0.10).mean() * 100)
    assert row["rose_beyond_trigger_all_pct"] == pytest.approx((moves > 0.05).mean() * 100)
    # the quote covers the P90 (+10 %); beyond it the loss is the extra rise x RM share of price (10 %)
    assert row["loss_worst_all_pts"] == pytest.approx((moves.max() - 0.10) * 0.10 * 100)


def test_flip_points_match_the_rule():
    """Just below the flip share the price stays fixed with a buffer; just above it, the rule indexes."""
    forecasts = pd.DataFrame([{"target_id": "P", "horizon_m": 6, "effective_h": 6, "last_value": 100.0,
                               "p50": 102.0, "p90": 118.0}])
    rules = pd.DataFrame([{"product": "P", "horizon_m": 6, "rm_cost_now_eur": 1000.0, "price_eur": 10000.0}])
    flip = replay.flip_points(rules, forecasts, tolerance_pts=0.5, max_buffer_pct=1.0).iloc[0]
    for factor, expected in [(0.99, "fixed price + buffer"), (1.01, "indexation clause")]:
        rm_cost = 10000.0 * flip["fixed_with_buffer_up_to_pct"] / 100 * factor
        rule = quote_rules.rule_for_horizon(rm_cost, rm_cost * 0.02, rm_cost * 0.18, -rm_cost * 0.10, 10000.0, 0.5, 1.0)
        assert rule["mechanism"] == expected


def test_validity_range_brackets_todays_share():
    flips = pd.DataFrame({"product": "P", "horizon_m": [3, 6, 9], "rm_share_now_pct": 10.0,
                          "fixed_up_to_pct": [5.0, 2.0, 1.0], "fixed_with_buffer_up_to_pct": [15.0, 8.0, 4.0]})
    row = replay.validity_ranges(flips).iloc[0]
    assert row["validity_months"] == 3
    assert row["holds_from_pct"] == 8.0 and row["holds_to_pct"] == 15.0


def test_hedging_the_only_moving_metal_allows_a_fixed_price():
    rules = pd.DataFrame({"product": "P", "horizon_m": config.HORIZONS, "rm_cost_now_eur": 3000.0, "price_eur": 10000.0})
    table = replay.hedge_rules({"P": two_component_costs()}, rules, hedge_sets={"no hedge": [], "copper": ["Copper"]},
                               tolerance_pts=0.5, max_buffer_pct=1.0)
    hedged = table[(table["hedge"] == "copper") & (table["locked"] == "at the quote")]
    late = table[(table["hedge"] == "copper") & (table["locked"] == "at signature")]
    unhedged = table[table["hedge"] == "no hedge"]
    assert (late["margin_at_risk_pts"].to_numpy() > hedged["margin_at_risk_pts"].to_numpy()).all()  # locked later, less cover
    assert np.allclose(hedged["margin_at_risk_pts"], 0.0)
    assert set(hedged["quote_validity"]) == {f"{max(config.HORIZONS)} months"}
    assert (unhedged["margin_at_risk_pts"].to_numpy() >= hedged["margin_at_risk_pts"].to_numpy()).all()


def test_metal_content_counts_the_copper_in_brass():
    row = replay.metal_content({"P": {"Copper": 20.0, "Brass": 10.0, "Aluminium": 2.0}}).iloc[0]
    assert row["copper_kg_per_unit"] == pytest.approx(20.0 + config.BRASS_COPPER_SHARE * 10.0)
    assert row["units_per_copper_lot"] == pytest.approx(config.LME_LOT_TONNES * 1000 / row["copper_kg_per_unit"])
