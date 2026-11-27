"""Smoke test of the decision tool (skipped when the pipeline outputs are absent, e.g. in CI)."""

import pytest  # test framework

import config  # paths

pytestmark = pytest.mark.skipif(not (config.DATA_PROCESSED / "sensitivities.parquet").exists(),
                                reason="run python -m src.run first (data is not in git)")


def test_app_runs_for_every_product_and_horizon():
    from streamlit.testing.v1 import AppTest  # headless Streamlit runner

    app = AppTest.from_file(str(config.ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert len(app.exception) == 0
    # the answer first: five tabs, Quote first; the choices sit in the left panel and apply to every tab
    labels = [tab.label for tab in app.tabs]
    assert len(labels) == 5 and labels[0].endswith("Quote")
    assert sorted(widget.key for widget in app.sidebar.segmented_control) == ["horizon", "product", "ranges", "scenario"]
    # the hedging tab says when the option's lower firm price pays for itself (RM6, 6 months by default)
    assert any("one more order every" in block.value for block in app.markdown)
    # the quote sheet can be downloaded; the comparison shows both products side by side, then the single view returns
    assert len(app.get("download_button")) == 1
    app.toggle(key="compare").set_value(True).run()
    assert len(app.exception) == 0
    assert app.subheader[0].value.startswith("RM6 vs AirSeT")
    assert sum(name in block.value for block in app.markdown for name in ["RM6 NE-IQI", "RM AirSeT"]) >= 2
    app.toggle(key="compare").set_value(False).run()
    for product in ["RM6_NE_IQI_433520", "RM_AIRSET_IIQ_24KV_IEC"]:
        for horizon in config.HORIZONS:
            app.segmented_control(key="product").set_value(product).run()
            app.segmented_control(key="horizon").set_value(horizon).run()
            assert len(app.exception) == 0
            assert app.subheader[0].value.startswith("Quote rule:")
    # stress setting (no fixed-price period left) and the hedging lever's choices
    app.segmented_control(key="ranges").set_value("stress").run()
    assert len(app.exception) == 0
    for hedge_name in config.HEDGE_SETS:
        app.segmented_control(key="hedge_choice").set_value(hedge_name).run()
        assert len(app.exception) == 0
    # named scenarios: a real episode is shown by default; then every what-if shock
    app.segmented_control(key="scenario_kind").set_value("What-if shocks").run()
    assert len(app.exception) == 0
    for shock_name, _, _ in config.SCENARIO_SHOCKS:
        app.selectbox(key="shock").set_value(shock_name).run()
        assert len(app.exception) == 0
