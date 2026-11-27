"""Tests for the costed hedging scenario (no data needed)."""

import math  # normal distribution

import numpy as np  # synthetic paths
import pandas as pd  # tables
import pytest  # approx comparisons and fixtures

import config  # cost assumptions
from src import hedging  # hedging scenario
from src import quote_rules  # the official rule

SHARE = 0.1        # RM cost = 10 % of the selling price
TRIGGER_PCT = 5.0  # indexation trigger


def costs_and_lme(copper_path, spread=0.0):
    """Copper follows `copper_path` (EUR per unit) and steel is flat at 100; LME 3-month = cash x (1 + spread)."""
    months = pd.date_range("2019-01-01", periods=len(copper_path), freq="MS")
    costs = pd.DataFrame({"Copper": copper_path, "Carbon steel": 100.0}, index=months)
    lme = {"CU": pd.DataFrame({"cash": 10000.0, "three_m": 10000.0 * (1 + spread)}, index=months),
           "AL": pd.DataFrame({"cash": 2000.0, "three_m": 2000.0 * (1 + spread)}, index=months)}
    return costs, lme


def results_for(costs, lme, horizon=6, volatility=0.2):
    vol = pd.Series(volatility, index=costs.index)
    return hedging.window_results(costs, horizon, ["Copper"], lme, vol, SHARE, TRIGGER_PCT)


@pytest.fixture
def no_frictions(monkeypatch):
    monkeypatch.setattr(config, "HEDGE_FEES_PCT", 0.0)
    monkeypatch.setattr(config, "HEDGE_INITIAL_MARGIN_PCT", 0.0)
    monkeypatch.setattr(config, "HEDGE_FUNDING_RATE_PCT", 0.0)


def test_at_the_money_premium_is_black_76():
    expected = 2 * 0.5 * (1 + math.erf(0.1 / math.sqrt(2))) - 1  # sigma = 20 %, one year: 2 N(0.1) - 1
    assert hedging.atm_option_premium(0.2, 1.0) == pytest.approx(expected)
    assert hedging.atm_option_premium(0.0, 1.0) == 0.0
    assert hedging.atm_option_premium(0.3, 1.0) > hedging.atm_option_premium(0.2, 1.0)
    assert hedging.atm_option_premium(0.2, 2.0) > hedging.atm_option_premium(0.2, 1.0)


def test_forward_hedge_locks_the_hedged_metal(no_frictions):
    costs, lme = costs_and_lme(np.linspace(100.0, 200.0, 13))  # copper doubles in a year, steel flat
    results = results_for(costs, lme)
    assert (results["no protection"] < 0).all()
    assert np.allclose(results["forward at quote"], 0.0)  # the margin is the one planned


def test_forward_gives_up_the_windfall_and_the_option_keeps_it(no_frictions):
    costs, lme = costs_and_lme(np.linspace(200.0, 100.0, 13))  # copper halves: a windfall without a hedge
    results = results_for(costs, lme)
    assert (results["no protection"] > 0).all()
    assert np.allclose(results["forward at quote"], 0.0)
    premium_pts = results["premium_pct"] / 100 * results["hedged_share_pct"] / 100 * SHARE * 100
    assert np.allclose(results["call option"], results["no protection"] - premium_pts)


def test_contango_makes_the_forward_cost_more(no_frictions):
    costs, lme = costs_and_lme(np.full(13, 100.0), spread=0.01)  # flat prices, 3-month 1 % above cash
    results = results_for(costs, lme)
    assert np.allclose(results["carry_pct"], 2.0)  # 6 months = two rolled 3-month contracts
    assert (results["forward at quote"] < 0).all() and np.allclose(results["no protection"], 0.0)


def test_clause_caps_the_margin_and_moves_the_customer_price(no_frictions):
    costs, lme = costs_and_lme(np.linspace(100.0, 300.0, 13))
    results = results_for(costs, lme)
    assert (results["indexation clause"].abs() <= TRIGGER_PCT / 100 * SHARE * 100 + 1e-12).all()
    moves = results["cost_move_pct"] / 100
    passed = moves - moves.clip(-TRIGGER_PCT / 100, TRIGGER_PCT / 100)
    assert np.allclose(results["customer_price_move_pts"], passed * SHARE * 100)


def test_a_hedge_only_uses_its_quote_month():
    """Rewriting the spread and the volatility after a quote month leaves that window unchanged."""
    costs, lme = costs_and_lme(np.linspace(100.0, 150.0, 25), spread=0.005)
    quote = costs.index[5]
    vol = pd.Series(0.2, index=costs.index)
    base = hedging.window_results(costs, 3, ["Copper"], lme, vol, SHARE, TRIGGER_PCT)
    later_lme = {tag: frame.copy() for tag, frame in lme.items()}
    later_lme["CU"].loc[later_lme["CU"].index > quote, "three_m"] = 20000.0  # a huge contango afterwards
    later_vol = vol.copy()
    later_vol[later_vol.index > quote] = 2.0
    later = hedging.window_results(costs, 3, ["Copper"], later_lme, later_vol, SHARE, TRIGGER_PCT)
    placed_at_quote = ["no protection", "forward at quote", "call option", "indexation clause"]
    before = base[base["quote_month"] == quote][placed_at_quote].to_numpy()
    after = later[later["quote_month"] == quote][placed_at_quote].to_numpy()
    assert np.allclose(before, after)


def test_forward_at_signature_only_covers_the_last_month(no_frictions):
    """Locked when the order is certain: the metal has already moved for horizon - 1 months."""
    copper = np.linspace(100.0, 220.0, 13)  # +10 per month, steel flat at 100
    costs, lme = costs_and_lme(copper)
    results = results_for(costs, lme, horizon=6)
    first = results.iloc[0]
    lock = 6 - config.METAL_PURCHASE_LAG_MONTHS
    expected = -((100.0 + copper[lock]) / (100.0 + copper[0]) - 1.0) * SHARE * 100
    assert first["forward at signature"] == pytest.approx(expected)
    assert (results["forward at quote"] > results["forward at signature"]).all()  # earlier lock, more protection
    assert (results["forward at signature"] > results["no protection"]).all()


def test_option_on_every_offer_is_the_option_result_scaled_by_the_win_rate(no_frictions):
    """1 / win rate options per order won: that many premiums, that many payouts."""
    costs, lme = costs_and_lme(np.linspace(100.0, 200.0, 13))
    results = results_for(costs, lme)
    one_option_net = results["call option"] - results["no protection"]
    expected = results["no protection"] + one_option_net / config.WIN_RATE
    assert np.allclose(results["option on every offer"], expected)
    calm_costs, calm_lme = costs_and_lme(np.full(13, 100.0))
    calm = results_for(calm_costs, calm_lme)
    assert np.allclose(calm["option on every offer"], calm["call option"] / config.WIN_RATE)  # only premiums are lost


def test_firm_price_markup_is_the_bad_case_cost_rise_and_follows_the_rule():
    """Markup = 1-in-10 bad-case cost rise; mechanism = the official rule; saving = vs a buffer alone."""
    rng = np.random.default_rng(4)
    bare = rng.normal(-0.2, 1.0, 200)  # margin impact of an unprotected fixed price, points of price
    results = pd.DataFrame({"no protection": bare, "forward at quote": bare * 0.5,
                            "forward at signature": bare * 0.9, "call option": bare * 0.6 - 0.1})
    table = hedging.firm_price_cost(results, share=0.1, tolerance_pts=0.5, max_buffer_pct=1.0).set_index("strategy")
    assert table.loc["no protection", "markup_pct"] == pytest.approx(-np.quantile(bare, 0.1))
    p10, p50 = np.quantile(bare, [0.1, 0.5])
    assert table.loc["no protection", "buffer_pct"] == pytest.approx(p50 - p10)
    assert table.loc["no protection", "price_adjustment_pct"] == pytest.approx(-p50)
    assert table.loc["no protection", "saving_vs_buffer_pct"] == pytest.approx(0.0)
    assert table.loc["forward at quote", "saving_vs_buffer_pct"] > table.loc["forward at signature", "saving_vs_buffer_pct"] > 0
    rule = quote_rules.rule_for_horizon(10.0, -p50, -p10, -np.quantile(bare, 0.9), 100.0, 0.5, 1.0)
    assert table.loc["no protection", "mechanism"] == rule["mechanism"]


def test_win_rate_break_even_equalises_the_expected_profit_per_offer():
    """At the win rate it returns, the option's lower price earns as much per offer as the bigger buffer."""
    rng = np.random.default_rng(5)
    bare = pd.Series(rng.normal(-0.2, 1.0, 300))  # margin impact of an unprotected fixed price, points of price
    option = bare.clip(lower=-0.5) - 0.15  # the option caps the bad cases and costs a premium
    results = pd.DataFrame({"no protection": bare, "call option": option})
    row = hedging.win_rate_break_even(results, order_margins_pct=(20.0,), win_rate=0.25).iloc[0]
    markup_bare, markup_option = -np.quantile(bare, 0.1), -np.quantile(option, 0.1)
    average_bare, average_option = markup_bare + bare.mean(), markup_option + option.mean()
    assert row["price_lower_pts"] == pytest.approx(markup_bare - markup_option)
    assert row["margin_lower_pts"] == pytest.approx(average_bare - average_option)
    needed = row["win_rate_needed_pct"] / 100
    assert needed * (20 + average_option) == pytest.approx(0.25 * (20 + average_bare))  # same profit per offer
    assert row["offers_per_extra_order"] == pytest.approx(1 / (needed - 0.25))
    wider = hedging.win_rate_break_even(results, order_margins_pct=(20.0, 40.0), win_rate=0.25)
    assert wider["offers_per_extra_order"].iloc[1] > wider["offers_per_extra_order"].iloc[0]  # fatter margin: easier


def test_no_extra_order_is_needed_when_the_option_earns_as_much_anyway():
    bare = pd.Series(np.linspace(-2.0, 1.0, 101))
    results = pd.DataFrame({"no protection": bare, "call option": bare + 0.5})  # better in every window
    row = hedging.win_rate_break_even(results, order_margins_pct=(30.0,), win_rate=0.25).iloc[0]
    assert np.isnan(row["offers_per_extra_order"])


def test_worst_decile_is_the_average_of_the_worst_tenth():
    values = np.arange(-10.0, 10.0)  # 20 windows: the worst two are -10 and -9
    results = pd.DataFrame({strategy: values for strategy in hedging.STRATEGIES})
    results["customer_price_move_pts"] = 0.0
    table = hedging.stability(results).set_index("strategy")
    assert table.loc["no protection", "worst_decile_pts"] == pytest.approx(-9.5)


def test_three_paths_pick_the_largest_rise_the_median_and_the_largest_fall():
    months = pd.date_range("2020-01-01", periods=5, freq="MS")
    results = pd.DataFrame({"quote_month": months, "purchase_month": months + pd.DateOffset(months=6),
                            "cost_move_pct": [5.0, -20.0, 0.0, 30.0, 1.0], "customer_price_move_pts": 0.0})
    for strategy in hedging.STRATEGIES:
        results[strategy] = 0.0
    paths = hedging.three_paths(results)
    assert list(paths["cost_move_pct"]) == [30.0, 1.0, -20.0]
