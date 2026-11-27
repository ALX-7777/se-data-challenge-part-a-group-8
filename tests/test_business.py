"""Tests for price ranges, quote rules and the submission validator (no data needed)."""

import numpy as np  # synthetic numbers
import pandas as pd  # tables
import pytest  # approx comparisons

import config  # targets and horizons
from src import forecast  # stress forecasts
from src import intervals  # price ranges
from src import quote_rules  # offer terms
from src.submission import COLUMNS, validate_submission  # CSV checks


# 1. Price ranges --------------------------------------------------------------------
def test_weighted_quantile_equal_weights_matches_median():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert intervals.weighted_quantile(values, [1, 1, 1, 1, 1], 0.5) == pytest.approx(3.0)


def test_weighted_quantile_follows_heavy_weight():
    values = [0.0, 10.0]
    assert intervals.weighted_quantile(values, [1, 99], 0.5) > 5.0


def test_apply_offsets_keeps_order():
    p10, p50, p90 = intervals.apply_offsets(100.0, 0.05, 0.10)  # both offsets positive
    assert p10 <= p50 <= p90


def test_calibration_never_uses_unobserved_errors():
    """An error whose target month is after the origin must not enter the pool."""
    origins = pd.date_range("2018-01-01", periods=60, freq="MS")
    backtest = pd.DataFrame({
        "series": "X", "horizon": 3, "origin": origins,
        "target_month": origins + pd.DateOffset(months=3),
        "actual": 100.0, "p50": 100.0, "p10": 90.0, "p90": 110.0,
    })
    # make every error that is NOT yet observed at the last origin huge
    last_origin = origins[-1]
    late = backtest["target_month"] > last_origin
    backtest.loc[late, "actual"] = 1000.0
    pool = backtest[backtest["target_month"] <= last_origin]
    _, high = intervals.calibrated_offsets(pool, "conformal_weighted", last_origin, pd.Series(dtype=float))
    assert high == pytest.approx(0.0)


def biased_pool():
    """60 past errors that are all about +10 % (a forecast that was too low for years), with some spread."""
    origins = pd.date_range("2018-01-01", periods=60, freq="MS")
    spread = np.linspace(-0.05, 0.05, 60)
    return pd.DataFrame({
        "origin": origins, "target_month": origins + pd.DateOffset(months=3),
        "actual": 100.0 * np.exp(0.10 + spread), "p50": 100.0,
    }), origins


def test_signed_conformal_carries_the_past_bias():
    pool, origins = biased_pool()
    low, high = intervals.calibrated_offsets(pool, "conformal_weighted", origins[-1] + pd.DateOffset(months=3), pd.Series(dtype=float))
    assert low > 0 and high > 0  # the whole band sits above the P50: the past bias is imposed on the future


def test_centred_conformal_calibrates_the_spread_only():
    pool, origins = biased_pool()
    origin = origins[-1] + pd.DateOffset(months=3)
    low, high = intervals.calibrated_offsets(pool, "conformal_weighted_centred", origin, pd.Series(dtype=float))
    assert low < 0 < high
    sigma = pd.Series(0.02, index=pd.date_range("2017-01-01", origin, freq="MS"))
    low, high = intervals.calibrated_offsets(pool, "conformal_vol_centred", origin, sigma)
    assert low < 0 < high
    assert high - low == pytest.approx(0.08, abs=0.01)  # 80 % of a 10-pt uniform spread, sigma unchanged


def test_a_challenger_is_never_chosen():
    """Challengers were designed after seeing the results: scored, but never eligible."""
    rows = []
    for method, loss in [("model", 0.03), ("conformal_weighted", 0.04), ("conformal_vol", 0.05),
                         ("conformal_weighted_centred", 0.01), ("conformal_vol_centred", 0.02)]:
        rows.append({"horizon": 3, "method": method, "log_pinball": loss})
    assert intervals.choose_methods(pd.DataFrame(rows)) == {3: "model"}


def test_centred_vol_floor_stops_the_explosion():
    """Errors made when the volatility was almost zero must not blow up the band."""
    pool, origins = biased_pool()
    origin = origins[-1] + pd.DateOffset(months=3)
    sigma = pd.Series(0.02, index=pd.date_range("2017-01-01", origin, freq="MS"))
    sigma[sigma.index < "2020-01-01"] = 1e-6  # a smooth index: no volatility for years
    low_raw, high_raw = intervals.calibrated_offsets(pool, "conformal_vol", origin, sigma)
    low, high = intervals.calibrated_offsets(pool, "conformal_vol_centred", origin, sigma)
    assert high_raw - low_raw > 100 * (high - low)
    assert high - low < 0.2


# 1b. Stress band (2021-22 shock) -------------------------------------------------------
def shock_levels():
    """A price flat at 100, up 50 % during 2021, back down in 2022, flat afterwards."""
    months = pd.date_range("2016-01-01", "2026-09-01", freq="MS")
    levels = pd.Series(100.0, index=months)
    in_2021 = (months >= "2021-01-01") & (months <= "2021-12-01")
    levels[in_2021] = 100.0 * np.exp(np.log(1.5) * np.arange(1, 13) / 12)
    in_2022 = (months >= "2022-01-01") & (months <= "2022-12-01")
    levels[in_2022] = 150.0 * np.exp(-np.log(1.5) * np.arange(1, 13) / 12)
    return levels


def test_stress_band_is_never_narrower_than_the_official_band():
    levels = shock_levels()
    origin = pd.Timestamp("2026-09-01")
    p10, p50, p90 = intervals.stress_interval(95.0, 100.0, 105.0, levels, 3, origin)
    assert p50 == 100.0
    assert p90 > 105.0 and p10 < 95.0  # 2021-22 moved more than +-5 % in 3 months
    wide = intervals.stress_interval(10.0, 100.0, 1000.0, levels, 3, origin)
    assert wide == (10.0, 100.0, 1000.0)  # a band already wider than the shock is kept


def test_stress_band_uses_the_shock_moves():
    levels = shock_levels()
    moves = intervals.shock_moves(levels, 6, pd.Timestamp("2026-09-01"))
    assert len(moves) == 24  # 6-month moves ending in each month of 2021-22
    assert moves.max() == pytest.approx(np.log(1.5) / 2)  # 6 of the 12 rising months


def test_stress_moves_never_end_after_the_origin():
    levels = shock_levels()
    origin = pd.Timestamp("2021-06-01")
    levels_with_future = levels.copy()
    levels_with_future[levels_with_future.index > origin] = 1e6  # rewrite the future
    moves = intervals.shock_moves(levels_with_future, 3, origin)
    assert moves.index.max() <= origin
    assert np.allclose(moves, intervals.shock_moves(levels, 3, origin))


def test_stress_band_keeps_the_official_band_without_enough_shock_moves():
    """A series that starts after the shock has no 2021-22 moves: the official band is kept."""
    months = pd.date_range("2022-10-01", "2026-09-01", freq="MS")
    levels = pd.Series(100.0, index=months)
    assert intervals.stress_interval(95.0, 100.0, 105.0, levels, 3, pd.Timestamp("2026-09-01")) == (95.0, 100.0, 105.0)


def test_stress_forecasts_use_the_effective_horizon():
    """A series published with a lag is stressed over the months from its last value to the target."""
    levels = shock_levels()
    row = {"target_id": "X", "target_type": "material", "region": "EU", "horizon_m": 3, "effective_h": 4,
           "target_month": "2026-12", "last_obs_month": "2026-08", "last_value": 100.0,
           "p10": 99.0, "p50": 100.0, "p90": 101.0, "model_name": "m", "interval_method": "model"}
    stressed = forecast.stress_forecasts(pd.DataFrame([row]), {"X": levels}).iloc[0]
    origin = pd.Timestamp(config.ORIGIN + "-01")
    expected = intervals.stress_interval(99.0, 100.0, 101.0, levels, 4, origin)
    assert (stressed["p10"], stressed["p50"], stressed["p90"]) == pytest.approx(expected)
    three_months = intervals.stress_interval(99.0, 100.0, 101.0, levels, 3, origin)
    assert stressed["p90"] > three_months[2]  # 4 months of the 2021 rise move more than 3


def test_missing_backtest_is_reported_so_src_run_can_build_it(monkeypatch, tmp_path):
    """From a clean start the shipped forecasts are missing: src.run catches this error and builds them."""
    monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path)
    with pytest.raises(forecast.ShippedForecastsMissing):
        forecast.load_shipped({}, {})


def test_stress_setting_never_relaxes_a_quote_rule():
    """A wider P90 with the same P50 can only raise the margin at risk and move the rule towards indexation."""
    order = {"fixed price": 0, "fixed price + buffer": 1, "indexation clause": 2}
    for delta_p50 in [-50.0, 0.0, 40.0]:
        for delta_p90 in [10.0, 60.0, 120.0, 300.0]:
            if delta_p90 < delta_p50:
                continue
            for widen in [0.0, 30.0, 200.0]:
                base = quote_rules.rule_for_horizon(1000.0, delta_p50, delta_p90, -delta_p90, 10000.0, 0.5, 1.0)
                stressed = quote_rules.rule_for_horizon(1000.0, delta_p50, delta_p90 + widen, -delta_p90 - widen,
                                                        10000.0, 0.5, 1.0)
                assert stressed["margin_at_risk_pts"] >= base["margin_at_risk_pts"]
                assert order[stressed["mechanism"]] >= order[base["mechanism"]]


# 2. Quote rules ------------------------------------------------------------------------
def test_small_risk_gives_fixed_price():
    rule = quote_rules.rule_for_horizon(1000.0, 0.0, 10.0, -10.0, 10000.0, 0.5, 1.0)
    assert rule["mechanism"] == "fixed price"


def test_medium_risk_gives_buffer():
    rule = quote_rules.rule_for_horizon(1000.0, 0.0, 80.0, -50.0, 10000.0, 0.5, 1.0)
    assert rule["mechanism"] == "fixed price + buffer"
    assert rule["quoted_price_eur"] == pytest.approx(10080.0)


def test_large_risk_gives_indexation():
    rule = quote_rules.rule_for_horizon(1000.0, 0.0, 300.0, -50.0, 10000.0, 0.5, 1.0)
    assert rule["mechanism"] == "indexation clause"
    # 0.5 pt of a 10,000 EUR price = 50 EUR = 5% of a 1,000 EUR RM cost
    assert rule["indexation_trigger_pct"] == pytest.approx(5.0)


def test_quote_validity_is_longest_fixed_horizon():
    rows = []
    deltas = {3: 20.0, 6: 80.0, 9: 300.0}
    for h in [3, 6, 9]:
        for scenario, delta in [("downside", -deltas[h]), ("baseline", 0.0), ("upside", deltas[h])]:
            rows.append({"product": "P", "horizon_m": h, "scenario": scenario, "rm_cost_now_eur": 1000.0, "delta_eur": delta})
    table = quote_rules.quote_rules(pd.DataFrame(rows), prices={"P": 10000.0}, tolerance_pts=0.5, max_buffer_pct=1.0)
    assert set(table["quote_validity"]) == {"6 months"}
    # the metal is bought about a month after signature: the offer itself stays open one month less
    assert set(table["offer_open_months"]) == {6 - config.METAL_PURCHASE_LAG_MONTHS}


def test_unit_prices_pass_the_cost_change_through():
    """2027 RMU unit pricing: price that keeps today's margin = today's price + the RM cost change."""
    rows = []
    for scenario, delta in [("downside", -40.0), ("baseline", 5.0), ("upside", 120.0)]:
        rows.append({"product": "P", "horizon_m": 6, "scenario": scenario, "rm_cost_now_eur": 1000.0, "delta_eur": delta})
    scenario_table = pd.DataFrame(rows)
    rules = quote_rules.quote_rules(scenario_table, prices={"P": 10000.0}, tolerance_pts=0.5, max_buffer_pct=1.0)
    forecasts = pd.DataFrame([{"target_id": "P", "horizon_m": 6, "target_month": pd.Timestamp("2027-03-01")}])
    row = quote_rules.unit_prices(scenario_table, rules, forecasts).iloc[0]
    assert row["target_month"] == "2027-03"
    assert (row["price_p10_eur"], row["price_p50_eur"], row["price_p90_eur"]) == (9960.0, 10005.0, 10120.0)
    assert row["quoted_price_eur"] == pytest.approx(rules.iloc[0]["quoted_price_eur"])


def test_assumption_grid_matches_the_rules_and_a_bigger_cap_never_shortens_validity():
    rows = []
    for h, delta in [(3, 60.0), (6, 120.0), (9, 180.0)]:
        for scenario, value in [("downside", -delta / 2), ("baseline", 5.0), ("upside", delta)]:
            rows.append({"product": "P", "horizon_m": h, "scenario": scenario, "rm_cost_now_eur": 1000.0, "delta_eur": value})
    scenario_table = pd.DataFrame(rows)
    grid = quote_rules.assumption_grid(scenario_table, prices={"P": 10000.0}, tolerances=(0.5,), caps=(0.5, 1.0, 2.0))
    official = quote_rules.quote_rules(scenario_table, prices={"P": 10000.0}, tolerance_pts=0.5, max_buffer_pct=1.0)
    row = grid[grid["buffer_cap_pct"] == 1.0].iloc[0]
    assert row["quote_validity"] == official["quote_validity"].iloc[0]
    assert row["6_months"] == quote_rules.MECHANISM_SHORT[official.set_index("horizon_m").loc[6, "mechanism"]]
    months = [int(label.split()[0]) if label[0].isdigit() else 0 for label in grid["quote_validity"]]
    assert months == sorted(months)  # caps grow down the grid: the firm-price period never shrinks


def quote_row(mechanism, open_months=2, buffer_pct=0.50):
    """One quote_rules row, as the decision tool passes it to advice_text / quote_sheet."""
    return pd.Series({"mechanism": mechanism, "offer_open_months": open_months,
                      "quote_validity": f"{open_months + 1} months" if open_months else "< 3 months: index from day one",
                      "indexation_trigger_pct": 5.0, "risk_buffer_pct": buffer_pct, "price_adjustment_pct": 0.10,
                      "quoted_price_eur": 10_060.0, "metal_reference": "LME cash, month before delivery"})


def test_advice_text_says_what_to_put_in_the_offer():
    clause = quote_rules.advice_text(quote_row("indexation clause", buffer_pct=2.00), 6, 0.5, lag_months=1)
    assert clause.startswith("Do not fix the price for 6 months") and "3 months at most" in clause and "±5.0%" in clause
    from_day_one = quote_rules.advice_text(quote_row("indexation clause", open_months=0), 6, 0.5, lag_months=1)
    assert "index from day one" in from_day_one
    buffered = quote_rules.advice_text(quote_row("fixed price + buffer"), 3, 0.5, lag_months=1)
    assert buffered.startswith("Fix the price for 3 months with a risk buffer of 0.50%")
    plain = quote_rules.advice_text(quote_row("fixed price"), 3, 0.5, lag_months=1)
    assert "no buffer is needed" in plain and "0.5-point" in plain


def test_metal_reference_in_plain_words():
    assert quote_rules.metal_reference_words("index on CU indexed_cash_m1, AL indexed_cash_m1") == (
        "Copper and aluminium indexed on the LME cash average of the month before delivery")
    mixed = quote_rules.metal_reference_words("price on CU 3m_at_quote, AL cash_at_quote")
    assert mixed.startswith("Copper priced on the LME 3-month") and "; aluminium priced on the LME cash" in mixed
    assert quote_rules.metal_reference_words("no reference") == "no reference"


def test_quote_sheet_has_the_terms_every_period_and_the_assumptions():
    rule = quote_row("fixed price + buffer")
    product_rules = pd.DataFrame([dict(quote_row(m, buffer_pct=b), horizon_m=h) for h, m, b in
                                  [(9, "indexation clause", 3.00), (3, "fixed price + buffer", 0.50),
                                   (6, "indexation clause", 2.00)]])
    sheet = quote_rules.quote_sheet("Product P", rule, product_rules, 3, "upside", "standard", 10_000.0, 0.5, 1.0,
                                    "2026-11-25 14:00", lag_months=1)
    assert sheet.startswith("RAW-MATERIAL QUOTE SHEET\nProduct P · 3-month fixed-price period")
    assert "QUOTE RULE: FIRM PRICE WITH A RISK BUFFER" in sheet
    assert "10,060 EUR (+0.60% vs list price 10,000 EUR)" in sheet
    assert "0.50% of the price, included in the price to quote" in sheet
    assert quote_rules.advice_text(rule, 3, 0.5, lag_months=1)[:40] in sheet.replace("\n  ", " ")
    rows = [line for line in sheet.splitlines() if line.strip().endswith("EUR") and "months" in line[:12]]
    assert [line.split()[0] for line in rows] == ["3", "6", "9"]  # every period, in order
    assert "largest competitive buffer 1.0% of price" in sheet.replace("\n  ", " ")
    clause = quote_rules.quote_sheet("Product P", quote_row("indexation clause", buffer_pct=2.00), product_rules,
                                     6, "upside", "standard", 10_000.0, 0.5, 1.0, "2026-11-25 14:00", lag_months=1)
    assert "not used: 2.00% would be needed to cover P90, above the 1.0% cap" in clause


def test_offer_open_months():
    assert quote_rules.offer_open_months([], lag_months=1) == 0  # index from day one
    assert quote_rules.offer_open_months([3], lag_months=1) == 2
    assert quote_rules.offer_open_months([3, 6], lag_months=1) == 5


# 3. Submission validator ------------------------------------------------------------------
def valid_table():
    """A minimal valid submission built from config."""
    rows = []
    origin = pd.Timestamp(config.ORIGIN + "-01")
    targets = []
    for series_id in config.SUBMISSION_SERIES:
        targets.append((series_id, "material", config.MATERIAL_TARGETS[series_id]))
    for product_ref in config.PRODUCT_IDS:
        targets.append((config.PRODUCT_IDS[product_ref], "bom_index", "EU"))
    for target_id, target_type, region in targets:
        for h in config.HORIZONS:
            rows.append({
                "team_id": config.TEAM_ID, "target_type": target_type, "target_id": target_id, "region": region,
                "origin_month": config.ORIGIN, "horizon_m": h,
                "target_month": f"{origin + pd.DateOffset(months=h):%Y-%m}",
                "unit": "index (origin=100)", "p10": 95.0, "p50": 100.0, "p90": 105.0,
                "model_name": "random_walk+model", "ai_tools": config.AI_TOOLS,
            })
    return pd.DataFrame(rows)[COLUMNS]


def test_valid_submission_passes():
    assert validate_submission(valid_table()) == []


def test_crossed_quantiles_fail():
    table = valid_table()
    table.loc[0, "p10"] = 120.0
    assert len(validate_submission(table)) > 0


def test_missing_row_fails():
    table = valid_table().iloc[1:].reset_index(drop=True)
    assert len(validate_submission(table)) > 0


def test_wrong_target_month_fails():
    table = valid_table()
    table.loc[0, "target_month"] = "2027-01"
    assert len(validate_submission(table)) > 0


def test_committed_submission_is_valid():
    """The CSV in outputs/ (if present) must pass the validator - also run in CI."""
    path = config.SUBMISSION_FILE
    if not path.exists():
        pytest.skip("no submission file yet")
    table = pd.read_csv(path, dtype={"origin_month": str, "target_month": str})
    assert validate_submission(table) == []
    assert np.all(table["p10"] <= table["p90"])
