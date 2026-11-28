# X-HEC x Schneider Electric Data Challenge 2026: Group 8

**Group 8:** Ryan Balech, Alix Bernal, Romaissae Melhaoui, Anaïs Storp.

Raw-material (RM) price forecasting engine. It produces +3 / +6 / +9 month P10 / P50 / P90 forecasts of every priceable BOM material proxy and rolls them into cost-weighted BOM indices for **RM6 NE-IQI** (SF6) and **RM AirSeT** (SF6-free). It then turns the outlook into ETO quote rules: price adjustment, risk buffer, indexation trigger and quote validity, under downside / baseline / upside RM scenarios.

## Setup

Python 3.12 with the pinned versions in `requirements.txt`.

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Windows (PowerShell):

```bash
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

With [uv](https://docs.astral.sh/uv/) instead (installs Python 3.12 if needed): `uv venv --python 3.12 .venv` then `uv pip install --python .venv -r requirements.txt`. If the repo sits in a OneDrive / iCloud folder, add `UV_LINK_MODE=copy`.

LightGBM needs the OpenMP library on macOS (`brew install libomp` before the first run) and, on Windows, the Microsoft Visual C++ Redistributable if Visual Studio is not installed.

## Data

Data is **not** in this repository (confidential and licensed). Copy the challenge files into `data/raw/` (gitignored) under these names:

| Put this file from the challenge material | here |
|---|---|
| content of the data folder; the code reads `rm_prices_monthly_wide.csv`, `energy_prices_monthly_wide.csv`, `source_catalog.csv`, `energy_source_catalog.csv`, `bom_materials.csv` (12 Nov BOM) and `RM_Prices_XHEC_Challenge.xlsx` (18 Nov BOM) | `data/raw/challenge/` |
| `RM_Prices_XHEC_Challenge_v1.xlsx` (latest BOM, 20 Nov) | `data/raw/challenge/RM_Prices_XHEC_Challenge_v1.xlsx` |
| `Copia de Europe Steel INDEXES.xlsx` (only 3 sheets are ever read) | `data/raw/europe_steel_indexes.xlsx` |
| `LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx` | `data/raw/lme_cu_al_eur.xlsx` |
| `Epoxy for student.xlsx` | `data/raw/epoxy.xlsx` |

Never commit data: `/data/`, spreadsheets, CSVs and parquet files are gitignored. The only exception is the official forecast CSV in `outputs/`.

Public data (longer histories, macro inputs) is downloaded by a script, not copied by hand: `python -m src.data.fetch_external` writes `data/raw/external/` (FRED: IMF metal and energy prices since 1992, EUR/USD since 1999, US producer price indices, US industrial production, dollar index, 10-year yield; Eurostat: the five EU producer price indices of the challenge since 2000, identical to the challenge values where both exist; the run lists sources and licences in `reports/external_data_log.md`). The challenge values are never changed: older months are only added in front of them.

Daily prices are downloaded the same way: `python -m src.data.fetch_daily` writes `data/raw/external/daily_*.csv` and `daily_manifest.csv` (LME cash prices of copper, aluminium, nickel and zinc from Westmetall's public tables; EUR/USD, Brent and WTI from FRED, public domain; licences in `config.DAILY_SERIES`). Every day after the origin month is dropped before saving. They give the month-end ratios (last price of the month / monthly mean): our targets are monthly averages, so the naive forecast that starts from where the month ended is better. Without these files the panel is built without the ratios and the models that need them abstain.

The Chronos model (Apache-2.0) is downloaded from Hugging Face on first use (about 0.8 GB, cached in your user folder). For a CPU-only PyTorch, install it first with `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

## Run

Use `.venv/bin/python` on macOS / Linux and `.venv\Scripts\python` on Windows:

```bash
python -m src.data.fetch_daily       # internet, again after every change of ORIGIN: daily LME, EUR/USD, Brent, WTI -> data/raw/external/daily_*.csv
python -m src.data.fetch_external    # once, internet: FRED / Eurostat history -> data/raw/external/
python -m src.run                    # THE ONE COMMAND: everything below, then ranges, scenarios, quote rules, validated CSV
python -m streamlit run streamlit_app.py --server.address localhost   # decision tool: opens in the browser, this laptop only (confidential data)
python -m pytest                     # unit, leakage, data-layer, panel, business and app tests
```

`python -m src.run` chains these steps; each can also be run on its own:

```bash
python -m src.data.build_panel       # clean monthly panel + month-end ratios + BOM indices + reports/data_quality_log.md
python -m src.data.build_long_panel  # long-history panel (older months in front) + reports/external_data_log.md
python -m src.backtest.harness       # every model, the combination and what we ship -> reports/backtest.md (src.run calls it only when it is missing or a target's last value changed: after adding or refreshing files in data/raw/external/, run these four steps in order, then src.run)
python -m src.forecast_table         # every model at the origin -> data/processed/forecast_table.parquet + reports/forecast_summary.md
```

**Next month:** set `ORIGIN` in `config.py` to the new last month, put the new data in `data/raw/`, run `python -m src.data.fetch_daily` again (each daily file stops at the last day of the origin set when it was downloaded), run `python -m src.run`, then delete the previous month's CSV from `outputs/` (CI validates every forecast CSV there against the current `ORIGIN`). Checked on 25 Nov with the origin moved back to 2026-08 (see "Reproducibility and CI").

The panel tests rebuild the panel in memory from `data/raw/` with the current code. Without the data they are **skipped with an explicit message**; `python -m pytest --require-data` turns that skip into a failure.

Key settings are in `config.py`: `ORIGIN = "2026-09"`, `ALLOW_POST_ORIGIN_DATA = False`, `BOM_VERSION = "xlsx_20nov"`.

## Start the decision tool

The decision tool is a local web page that turns the forecasts into an offer: the price to quote, how long the price can stay firm, the indexation trigger, the cost outlook, hedging and stress tests.

1. Once: set up the environment (Setup), copy the challenge files into `data/raw/` (Data), then download the public data and build the tool's data with `python -m src.run` (Run). The run writes `data/processed/`, which the tool reads; run it again after new data.
2. Start it from the repository folder:

   ```bash
   .venv\Scripts\python -m streamlit run streamlit_app.py --server.address localhost   # Windows
   .venv/bin/python -m streamlit run streamlit_app.py --server.address localhost       # macOS / Linux
   ```

   The tool opens in your browser after a few seconds. If it does not, open the address printed in the terminal (normally http://localhost:8501). The first time, Streamlit may ask for an email in the terminal: press Enter to skip.
3. Use it: the left panel holds the choices (product, fixed-price period, raw-material scenario, standard or stress ranges, and the business settings: selling price, margin tolerance, buffer cap), and they apply to every tab. The tabs go from the answer to the detail: **Quote**, **Cost outlook**, **Hedging**, **Stress tests**, **Assumptions & method**. The Quote tab can download a one-page quote sheet.
4. Stop it with Ctrl+C in the terminal, or close the terminal window.

If the page says "No forecasts found", run `python -m src.run` first. `--server.address localhost` keeps the tool on your computer: it reads confidential data, so never deploy it online.

## Approach

1. **Data layer** (`src/data/`): one monthly panel (month start), USD converted to EUR with the ECB rate, cut at the origin **2026-09** (`config.ALLOW_POST_ORIGIN_DATA = False`). Every fix is in `reports/data_quality_log.md`.
2. **BOM cost index** (`src/bom.py`): weighted by **cost** (mass x EUR/t), not by mass (one kg of copper moves the cost far more than one kg of steel). BOM = the latest version (20 Nov, `RM_Prices_XHEC_Challenge_v1.xlsx`): epoxy = client epoxy price, brass = 63 % copper + 37 % zinc, PE / PVC / PP = assumed level x EU plastics PPI; unpriced mass ("Other" and unidentified remainders) is held flat. The 18 Nov xlsx and 12 Nov csv are kept as sensitivities (`src/sensitivity.py`). **One base date:** every EUR value and cost weight is taken at the origin (`config.COST_BASE_MONTH = 2026-09`); forecasts are origin = 100; the 2021 = 100 base is only used to display history.
3. **Point forecasts** (`src/models/`, `config.FINAL_MODELS`): one model per series, by how its price is formed, each with a rolling-origin backtest that replays what was known at every date (`src/backtest/harness.py`, `reports/backtest.md`). Traded prices (metals, CRU coil) and the cost indices start from where the month ended (`rw_month_end`); the price indices follow their market with a delay (`pass_through_plus_long`, ridge on the long Eurostat / BLS history); stainless follows nickel (`stainless_nowcast`, 3 months); iron ore and epoxy use the random walk. Machine learning (LightGBM), a foundation model (Chronos) and combinations were tested and did not beat these rules. `config.USE_SHIPPED_FORECASTS` feeds them to the ranges, scenarios and CSV below.
4. **Price ranges** (`src/intervals.py`): P10 / P90 re-calibrated on each model's own backtest errors. Three methods are compared walk-forward, and the one with the lowest pinball loss is used (the models' own bands, at every horizon); two later challengers are scored but never chosen. The report shows which side misses (above P90 / below P10) by group and period. The decision tool's *stress* setting replays the 2021-22 shock: each band is widened to the moves the series made over the same horizon in 2021-22 (`config.STRESS_WINDOW`).
5. **Scenarios and quote rules** (`src/scenarios.py`, `src/quote_rules.py`, `src/stress_scenarios.py`): BOM cost in EUR per unit at P10 / P50 / P90, EUR change per material, margin at risk, offer terms per fixed-price period, and a procurement-lever table for negotiation.
   - **Validity**: a fixed-price period runs from the quote to the purchase of the metal, assumed about a month after signature (when the metal is bought depends on the client; `config.METAL_PURCHASE_LAG_MONTHS`). The offer itself can stay open one month less (`offer_open_months`).
   - **Today's rule replayed on history** (`src/replay.py`): every past 3 / 6 / 9-month window of the products' cost (today's BOM at the prices of the time, from 2016-11) meets today's P90, buffer and trigger. This covers 2017-21, which the cost-index backtest (from 2022-03) does not. The report also gives the RM share of the price at which each rule flips, and the rules under the stress setting.
   - **Hedging lever**: the same replay with copper, brass and aluminium (optionally carbon steel) locked by futures / forwards, **at the quote or at signature**: residual margin at risk, fixed-price validity, and tonnes of copper per order (decision tool). A hedge only protects from the day it is placed: locked at signature it covers the last month only.
   - **2027 unit prices** (`quote_rules.unit_prices`): per product and target month (2026-12, 2027-03, 2027-06), the unit price that keeps today's margin at P10 / P50 / P90, and the price the rule recommends.
   - **Costed hedging scenario** (`src/hedging.py`): no protection vs forward at the quote vs forward at signature vs call option (sized to the win rate, assumed at about 30 %, `config.WIN_RATE`: one premium per order won) vs option on every offer (every open offer covered: premium / win rate per order won) vs indexation clause on every past window, with the forward's carry from the LME 3-month vs cash spread, fees and margin funding (assumptions in `config.py`), the three telling windows (largest rise, median, largest fall), the stability each strategy buys, and **when hedging beats a bigger buffer** (markup a firm price needs with each protection; in the decision tool, how many more orders the option's lower price must win to pay for itself, `hedging.win_rate_break_even`). The report also shows what the rules become if the margin tolerance or the buffer cap change. Hedging is a recommendation: we do not assume any current hedging policy at Schneider.
   - **Named stress scenarios** (`src/stress_scenarios.py`, `reports/stress_scenarios.md`): seven real episodes (2015 China slowdown, 2016 steel rebound, 2018 trade war, Covid, the 2020-21 surge, the war in Ukraine, the 2025-26 copper run), each material repeating its own move on today's costs, on a cost history rebuilt on real prices from 2012-05; nine what-if shocks (copper, steel, nickel, oil, euro, dollar, copper with a weak euro, boom, recession), each factor moving by its own 1-in-20 six-month move; and the break-even move per factor. Dates and sizes are fixed in `config.py`. No random simulation: the worst paths of the history all start in 2020-21, so random draws would only redraw that episode.
   - **Copper / aluminium reference** (`src/lme_reference.py`): every past quote month is replayed to test which LME price (cash, 3-month, 3-month average, indexed on the month before delivery...) best protects margin. Fixed offers are priced on the best fixed reference, indexed offers on the best indexed one (`reports/lme_reference.md`).
   - **Sensitivities** (`src/sensitivity.py`): earlier BOM version, "Other" mass moving with the priced basket, plastic levels -/+30%, each carried through to the quote rules.
   - **Publication lag**: the official forecast uses the data as provided (every target's September 2026 value is known at the origin; only CRU stainless ends in August). The real-life delays (Eurostat PPI +2 months, BLS PPI +1, `config.PUBLICATION_LAG_MONTHS`) are reported as a sensitivity with the naive model: the forecast without the provisional months, and the error when the last months are not yet published.
6. **Submission** (`src/submission.py`): builds the CSV in the organisers' format and validates it (columns, rows, dates, p10 <= p50 <= p90).
7. **Decision tool** (`streamlit_app.py`, local only): the choices sit in the left panel (product, fixed-price period, scenario, standard / stress ranges, business settings with why 0.5 pt and 1 %) and apply to five tabs: **Quote** (the answer: rule in plain words, price to quote, firm-price validity, trigger, every period, 2027 unit prices; a downloadable one-page quote sheet; a switch to compare RM6 and AirSeT side by side), **Cost outlook**, **Hedging**, **Stress tests**, **Assumptions & method**. Look: `.streamlit/config.toml` (light theme, built-in fonts, developer toolbar hidden). `--server.address localhost` keeps it on this laptop: by default Streamlit also accepts other devices on the network.

## Adding a forecasting model

Every model has one signature (see `src/models/context.py`): it receives everything known at the origin, nothing later, and returns log values.

```python
def my_model(context):
    # context.history: log of the target up to the origin; context.horizon: months ahead (3, 6 or 9);
    # context.known: every panel series as known at the origin
    return {0.1: log_p10, 0.5: log_p50, 0.9: log_p90}
```

1. Put it in `src/models/` and register it in `MODELS` in `src/models/registry.py`.
2. Backtest it with every other model: `python -m src.backtest.harness` (`reports/backtest.md`).
3. To ship it for a series, name it in `config.FINAL_MODELS`, then run `python -m src.backtest.harness --reuse` (only the models with no saved forecasts are backtested), `python -m src.forecast_table`, and `python -m src.run` (ranges, scenarios, quote rules, the CSV and the tool's data). `src.run` rebuilds the backtest and the forecast table by itself only when they are missing or a target's last value changed, not after a change of `config.FINAL_MODELS` or of the downloads in `data/raw/external/`.

The naive baselines of `src/model_registry.py` (signature `model(train_log, h, origin, context=None)`) feed the publication-lag checks and the data-assumption sensitivities.

## Reproducibility and CI

- One command (`python -m src.run`) rebuilds everything from `data/raw/` (the challenge files and the two public downloads). Versions are pinned in `requirements.txt` (Python 3.12).
- Checked on 25 Nov from a fresh clone with a new environment and an empty `data/processed/`: `python -m src.run` rebuilt the committed forecast CSV (`outputs/team_08_forecast_202609.csv`) identically, and `python -m pytest --require-data` passes.
- Handover check ("next month"), 25 Nov: in a copy with `ORIGIN = "2026-08"` and an empty `data/processed/`, `python -m src.run` alone rebuilt everything (panel, long panel, backtest, forecast table) and wrote a validated `team_08_forecast_202608.csv` (57 rows), with no code change. The products' ranges moved by less than half a point between the August and September forecasts.
- GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request:
  - installs the pinned requirements
  - runs the tests (data-dependent tests skip themselves, because the data is not in git)
  - validates the committed forecast CSV and uploads it as an artifact
- No-leakage tests: models never see data after the origin, interval calibration only uses errors already observed, and exogenous inputs are only seen as published at each origin (publication lags: `src/backtest/vintage.py`, `checks.assert_published`).

## Repository layout

```
config.py              all settings and assumptions
src/data/              loaders + build_panel.py
src/bom.py             cost-weighted BOM index
src/model_registry.py  naive baselines per series (publication-lag checks, sensitivities)
src/intervals.py       calibrated P10 / P90
src/forecast.py        official forecasts at the origin
src/scenarios.py       BOM cost scenarios and EUR drivers
src/quote_rules.py     offer terms and procurement levers
src/replay.py          today's rule on every past window, where it flips, hedging lever
src/hedging.py         costed hedging scenario: forward (at quote / at signature), option, clause, no protection
src/stress_scenarios.py named scenarios: real episodes, what-if shocks, break-even moves
src/lme_reference.py   which LME price copper / aluminium offers are built on
src/sensitivity.py     data assumptions carried through to the quote rules
src/submission.py      CSV builder and validator
src/run.py             one-command pipeline
streamlit_app.py       decision tool
src/combination.py     combination of the models by their past record
src/accuracy_tests.py  accuracy tests: Diebold-Mariano, Christoffersen, error bars
src/backtest/          baselines, metrics, rolling-origin harness, what was known at each origin (vintage.py)
src/models/            forecasting models: what a model receives (context.py), regressions (regression.py), market models (market.py),
                       volatility regimes and mean reversion (regimes.py), Chronos (foundation.py), LightGBM (gradient_boosting.py),
                       the list of models (registry.py)
src/forecast_table.py  forecasts at the official origin, same code as the backtest
src/checks.py          leakage guards
tests/                 pytest suite
reports/               written by the run, kept local (not in this repository)
outputs/               the official forecast CSV
```

## Data limits

- Licensed L-series are replaced by CRU levels (German CR / HDG coil, stainless 304 base + alloy). These are proxies, not Schneider's contract prices.
- No EUR/t source exists for plastics. 2021 levels are assumed (PET 1,300, PBT / ETP 3,000 EUR/t) and scaled by the EU plastics PPI.
- The BOM is approximate and was supplied in three versions that differ; the latest (20 Nov) is the reference, and the gaps (total masses across versions and against the product datasheet) are documented rather than resolved; the new RM AirSeT masses are derived (share x total), not measured. A small part of the mass is unpriced ("Other" + remainder; no finer breakdown exists) and held flat. The earlier versions' effect on the quote rules is reported as a sensitivity.
- No series exists for L04-L08 (plastic contract prices, Rotterdam Cu / Al premiums): plastics use assumed levels x EU PPI, metals use LME without premium.
- The LME file only has cash and 3-month prices: for 6 / 9-month offers the 3-month price stands in for the longer forward.
- Only raw-material content is modelled. Conversion costs, labour and purchased-part margins are assumed stable.
- Selling prices in the quote rules are placeholders (`config.UNIT_PRICE_EUR`, from the challenge's synthetic price benchmark; the benchmark file itself is not needed).
- Eurostat / BLS revise recent months: the last 2 (Eurostat) / 1 (BLS) months are flagged provisional and the forecast without them is reported in `reports/price_ranges.md`. Stainless ends 2026-08 (forecast from its last month).

## Licences

| Item | Licence / terms | In git? |
|---|---|---|
| IMF, BLS, Federal Reserve and U.S. EIA series via FRED; ECB | free with attribution (IMF, ECB) or public domain (BLS, Federal Reserve, U.S. EIA) | no (raw data never committed) |
| Eurostat, Ember | CC BY 4.0 | no |
| Bank of Japan, JEPX | free, source cited | no |
| CRU, MEPS steel prices | licensed, not redistributable | no; only the L01-L03 forecasts in the CSV |
| LME prices (Westmetall) | LME data terms, internal analysis only | no |
| Schneider BOM | confidential | no |
| pandas, numpy, altair | BSD-3-Clause | - |
| openpyxl, pytest | MIT | - |
| pyarrow, streamlit | Apache-2.0 | - |
| scipy, torch | BSD-3-Clause | - |
| LightGBM | MIT | - |
| chronos-forecasting, Chronos-Bolt weights (Amazon, Hugging Face) | Apache-2.0 | no (weights downloaded on first use) |
| Forecasting models, ranges, quote rules, replay, hedging | own code (`src/`) | yes |

## Compute and CO2

Measured on 25 Nov on one laptop, CPU only (no GPU):

- from a clean start, `python -m src.run` takes about 17 minutes (51 minutes of CPU time over several cores); the backtest of every model, including the Chronos foundation model, is most of it;
- when the backtest is already built (the usual case), `python -m src.run` takes about 3 minutes; rebuilding the backtest alone takes about 11 minutes once the Chronos results are cached;
- energy: with the laptop at about 40 W under load, a full run from scratch uses about 0.01 kWh, roughly 0.5 g CO2e on the French grid (about 50 g CO2e per kWh);
- one-off: the Chronos weights (about 0.8 GB) are downloaded once from Hugging Face.

## Reports

`python -m src.run` writes its reports to `reports/`: data quality log, backtest, accuracy and its uncertainty, price ranges, quote rules, stress scenarios, LME reference, forecast summary, public data log. They stay local and are not in this repository, because they quote the confidential bill of materials.

## AI tool disclosure

Code was written with the help of **Claude Code** (Anthropic). Every output is reviewed and validated by the team, and the AI tools used are also listed in the `ai_tools` column of the CSV.
