"""Tests for the named stress scenarios: real episodes, what-if shocks, break-even (no data needed)."""

import numpy as np  # synthetic prices
import pandas as pd  # tables
import pytest  # approx comparisons

import config  # scenario settings
from src import stress_scenarios  # scenarios

MIX = {"copper_in_brass": 0.7, "nickel_in_stainless": 0.2}  # value share of copper in brass, of nickel in stainless


def cost_history():
    """EUR per unit over 24 months: copper +5 % a month, steel -2 % a month, FLAT constant."""
    months = pd.date_range("2020-01-01", periods=24, freq="MS")
    steps = np.arange(24)
    return pd.DataFrame({"Copper": 100.0 * 1.05 ** steps, "Carbon steel": 200.0 * 0.98 ** steps, "FLAT": 50.0},
                        index=months)


def test_an_episode_applies_each_materials_own_move_to_todays_cost():
    costs = cost_history()
    today = pd.Series({"Copper": 500.0, "Carbon steel": 300.0, "FLAT": 200.0})
    changes = stress_scenarios.episode_changes(costs, "2020-03-01", 6, today)
    assert changes["Copper"] == pytest.approx(500.0 * (1.05 ** 6 - 1))
    assert changes["Carbon steel"] == pytest.approx(300.0 * (0.98 ** 6 - 1))
    assert changes["FLAT"] == pytest.approx(0.0)
    table = stress_scenarios.contributions(changes, price=10000.0)
    assert table["change_eur"].sum() == pytest.approx(changes.sum())  # contributions add up
    assert table["share_of_change_pct"].sum() == pytest.approx(100.0)


def test_an_episode_outside_the_history_is_skipped():
    assert stress_scenarios.episode_changes(cost_history(), "2021-09-01", 9) is None  # would end after the last month
    assert stress_scenarios.episode_changes(cost_history(), "2019-01-01", 3) is None


def test_locked_metals_stop_moving_when_they_are_locked():
    costs = cost_history()
    today = costs.iloc[-1]
    at_quote = stress_scenarios.episode_changes(costs, "2020-03-01", 6, today, locked=["Copper"], lock_after=0)
    at_signature = stress_scenarios.episode_changes(costs, "2020-03-01", 6, today, locked=["Copper"], lock_after=5)
    free = stress_scenarios.episode_changes(costs, "2020-03-01", 6, today)
    assert at_quote["Copper"] == pytest.approx(0.0)
    assert at_signature["Copper"] == pytest.approx(today["Copper"] * (1.05 ** 5 - 1))
    assert at_quote["Carbon steel"] == pytest.approx(free["Carbon steel"])  # the rest still moves


def test_a_weaker_euro_makes_dollar_metals_dearer():
    moves = stress_scenarios.component_moves({"eur_usd": -0.10}, MIX)
    assert moves["Copper"] == pytest.approx(1 / 0.9 - 1)  # +11.1 %
    assert moves["Aluminium"] == pytest.approx(1 / 0.9 - 1)
    assert moves["Brass"] == pytest.approx(1 / 0.9 - 1)  # copper and zinc are both priced in dollars
    assert moves["Carbon steel"] == 0.0 and moves["Epoxy"] == 0.0
    assert moves["Stainless steel"] == pytest.approx(0.2 * (1 / 0.9 - 1))  # its nickel part only


def test_factor_moves_reach_the_right_materials():
    moves = stress_scenarios.component_moves({"copper": 0.30, "nickel": 0.50, "steel": 0.20, "plastics": 0.10}, MIX)
    assert moves["Copper"] == pytest.approx(0.30)
    assert moves["Brass"] == pytest.approx(0.7 * 0.30)  # zinc did not move
    assert moves["Stainless steel"] == pytest.approx(0.2 * 0.50 + 0.8 * 0.20)
    assert moves["Galvanised steel"] == pytest.approx(0.20)
    for name in config.PLASTIC_COMPONENTS:
        assert moves[name] == pytest.approx(0.10)
    assert moves["FLAT"] == 0.0


def test_shock_sizes_are_each_factors_own_one_in_twenty_move():
    months = pd.date_range("2000-01-01", periods=200, freq="MS")
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(index=months)
    for series_id, _ in config.SCENARIO_FACTORS.values():
        panel[series_id] = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.03, len(months))))
    sizes = stress_scenarios.shock_sizes(panel)
    copper = panel[config.SCENARIO_FACTORS["copper"][0]]
    changes = (copper / copper.shift(config.SCENARIO_SHOCK_MONTHS) - 1).dropna()
    assert sizes.loc["copper", "rise"] == pytest.approx(np.quantile(changes, config.SCENARIO_SHOCK_QUANTILE))
    assert (sizes["fall"] < 0).all() and (sizes["rise"] > 0).all()


def test_break_even_is_the_move_that_costs_the_tolerance():
    origin_costs = {"P": {"Copper": 500.0, "Carbon steel": 300.0, "FLAT": 200.0}}
    rules = pd.DataFrame([{"product": "P", "rm_cost_now_eur": 1000.0, "price_eur": 10000.0}])
    sizes = pd.DataFrame({"fall": -0.10, "rise": 0.40}, index=list(config.SCENARIO_FACTORS))
    table = stress_scenarios.break_even(origin_costs, rules, sizes, MIX, tolerance_pts=0.5).set_index("factor")
    # 0.5 pt of a 10,000 EUR price = 50 EUR = a 10 % rise of the 500 EUR of copper
    assert table.loc["copper", "break_even_move_pct"] == pytest.approx(10.0)
    assert table.loc["copper", "times_1_in_20"] == pytest.approx(0.25)
    # the euro: the copper part (500 EUR) must cost 50 EUR more: 1 / (1 + x) = 1.1
    assert table.loc["eur_usd", "break_even_move_pct"] == pytest.approx((1 / 1.1 - 1) * 100)
    changes = stress_scenarios.shock_changes(pd.Series(origin_costs["P"]), {"copper": 0.10}, MIX)
    assert changes.sum() / 10000.0 * 100 == pytest.approx(0.5)


def test_todays_rule_in_a_scenario():
    official = pd.Series({"last_value": 100.0, "p50": 101.0, "p90": 110.0})
    buffered = pd.Series({"rm_cost_now_eur": 1000.0, "price_eur": 10000.0, "mechanism": "fixed price + buffer",
                          "indexation_trigger_pct": 5.0})
    margin, customer = stress_scenarios.rule_impact(0.20, official, buffered)
    assert margin == pytest.approx(-(0.20 - 0.10) * 0.1 * 100) and customer == 0.0  # the quote covered +10 %
    clause = buffered.copy()
    clause["mechanism"] = "indexation clause"
    margin, customer = stress_scenarios.rule_impact(0.20, official, clause)
    assert margin == pytest.approx(-0.5) and customer == pytest.approx(1.5)  # capped at the trigger, the rest passed on
    margin, customer = stress_scenarios.rule_impact(-0.20, official, clause)
    assert margin == pytest.approx(0.5) and customer == pytest.approx(-1.5)  # both ways


def test_long_cost_history_must_match_the_official_one():
    official = cost_history()
    longer = pd.concat([official.iloc[:1].set_axis([pd.Timestamp("2019-12-01")]), official])
    stress_scenarios.check_same_as_official(longer, official)  # identical on the common months: no error
    wrong = longer.copy()
    wrong.loc["2020-06-01", "Copper"] *= 1.01
    with pytest.raises(ValueError):
        stress_scenarios.check_same_as_official(wrong, official)


def test_an_option_caps_the_rise_keeps_the_fall_and_costs_its_premium():
    today = pd.Series({"Copper": 500.0, "Aluminium": 100.0, "Carbon steel": 300.0, "FLAT": 100.0})
    rise = pd.Series({"Copper": 150.0, "Aluminium": 20.0, "Carbon steel": 30.0, "FLAT": 0.0})
    fall = pd.Series({"Copper": -100.0, "Aluminium": -10.0, "Carbon steel": 30.0, "FLAT": 0.0})
    premium = 0.03 * (500.0 + 100.0)  # paid on the covered metals, whatever happens
    assert stress_scenarios.with_option(rise, today, 0.03) == pytest.approx(30.0 + premium)  # only steel moves
    assert stress_scenarios.with_option(fall, today, 0.03) == pytest.approx(-110.0 + 30.0 + premium)  # the fall is kept


def test_every_offer_holds_one_over_the_win_rate_options_per_order_won():
    # one option earns +0.6 pt net in this scenario: 1 / win rate of them are held per order won
    assert stress_scenarios.every_offer(-2.0, -1.4) == pytest.approx(-2.0 + 0.6 / config.WIN_RATE)
    # in a calm market each option loses its premium (0.1 pt): the bill is premium / win rate
    assert stress_scenarios.every_offer(0.0, -0.1) == pytest.approx(-0.1 / config.WIN_RATE)


def test_option_premium_grows_with_volatility_and_time():
    cheap = stress_scenarios.option_premium_rate(0.10, 3)
    assert stress_scenarios.option_premium_rate(0.20, 3) > cheap
    assert stress_scenarios.option_premium_rate(0.10, 9) > cheap
    assert cheap > config.HEDGE_FEES_PCT / 100  # the premium, not only the fees


def test_copper_volatility_only_looks_back():
    months = pd.date_range("2010-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(1)
    panel = pd.DataFrame({"D01": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.04, 60)))}, index=months)
    base = stress_scenarios.copper_volatility(panel)
    changed = panel.copy()
    changed.loc[changed.index > "2013-06-01", "D01"] *= 3.0  # rewrite the future
    later = stress_scenarios.copper_volatility(changed)
    assert later.loc["2013-06-01"] == pytest.approx(base.loc["2013-06-01"])
