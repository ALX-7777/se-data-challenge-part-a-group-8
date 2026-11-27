"""Central configuration for the X-HEC x Schneider Electric RM forecasting engine.

Every choice that the organisers (or we) may want to change lives here, so the
rest of the code never hard-codes a date, a path or an assumption.
"""

from pathlib import Path  # build file paths that work on every OS

# 1. Paths ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"                 # confidential / licensed inputs (gitignored)
CHALLENGE_DIR = DATA_RAW / "challenge"           # content of data.zip
DATA_PROCESSED = ROOT / "data" / "processed"     # derived data (gitignored, contains licensed values)
REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"

RAW_FILES = {
    "rm_wide": CHALLENGE_DIR / "rm_prices_monthly_wide.csv",
    "energy_wide": CHALLENGE_DIR / "energy_prices_monthly_wide.csv",
    "rm_catalog": CHALLENGE_DIR / "source_catalog.csv",
    "energy_catalog": CHALLENGE_DIR / "energy_source_catalog.csv",
    "bom_csv": CHALLENGE_DIR / "bom_materials.csv",
    "bom_xlsx": CHALLENGE_DIR / "RM_Prices_XHEC_Challenge.xlsx",
    "bom_xlsx_20nov": CHALLENGE_DIR / "RM_Prices_XHEC_Challenge_v1.xlsx",  # the organisers' file name (20 Nov BOM)
    "steel": DATA_RAW / "europe_steel_indexes.xlsx",
    "lme": DATA_RAW / "lme_cu_al_eur.xlsx",
    "epoxy": DATA_RAW / "epoxy.xlsx",
}

# 2. Forecast set-up ----------------------------------------------------------
ORIGIN = "2026-09"                 # last month of data used for the official forecast
ALLOW_POST_ORIGIN_DATA = False     # organisers may change this; False = hard cut at ORIGIN
HORIZONS = [3, 6, 9]               # months ahead
QUANTILES = [0.1, 0.5, 0.9]        # P10 / P50 / P90
TEAM_ID = "team_08"                # our team id (format of the brief: team_07)
AI_TOOLS = "claude-code"           # disclosed in the CSV and README

# 3. Steel workbook: only these sheets may ever be read ----------------------
# No other sheet of the workbook is ever opened.
STEEL_ALLOWED_SHEETS = ["CRU Flat", "CRU Stainless", "MEPS"]

# 4. BOM ----------------------------------------------------------------------
# The latest BOM (20 Nov) is the reference. The 18 Nov xlsx and the 12 Nov csv are kept as sensitivities.
BOM_VERSION = "xlsx_20nov"         # "xlsx_20nov" (20 Nov, default), "xlsx" (18 Nov) or "csv" (12 Nov)
BOM_VERSIONS = ["xlsx_20nov", "xlsx", "csv"]  # every version gets its BOM index (main + sensitivities)
BRASS_COPPER_SHARE = 0.63          # brass priced as CuZn37: 63 % copper + 37 % zinc (no brass series supplied)
FLAT_COST_METHOD = "flat"          # "flat": unpriced mass kept at constant cost; "renormalise": dropped

# Base dates.
# One rule: every EUR figure and every cost weight is taken at the forecast origin
# (COST_BASE_MONTH). INDEX_BASE_YEAR is only a display base for history charts
# (2021 = 100, same base as the Eurostat PPIs); it never changes a weight or a EUR value.
COST_BASE_MONTH = ORIGIN           # reference date for EUR costs, cost weights and the flat EUR/kg
INDEX_BASE_YEAR = 2021             # history charts only: 2021 average = 100

PRODUCT_IDS = {
    "RM6_NE_IQI_433520": "RM6_NE_IQI_433520",
    "RMAirSeT IIQ 24kV IEC": "RM_AIRSET_IIQ_24KV_IEC",
}

# Assumed 2021 average levels for plastics (EUR/t); no free EUR/t source exists.
# They are scaled over time with the EU plastics PPI (S11). Assumption, flagged.
PLASTIC_LEVEL_2021_EUR_T = {
    "PET": 1300.0,
    "PBT": 3000.0,
    "ETP": 3000.0,
    "COMMODITY": 1300.0,           # PE / PVC / PP (20 Nov BOM): same level as PET
}

# BOM material label -> price series giving its EUR/t level
BOM_LEVEL_SERIES = {
    "Carbon steel": "L01",
    "Carbon steel (to confirm)": "L01",
    "Stainless steel": "L02",
    "Galvanised steel": "L03",
    "Copper": "D01",
    "Aluminium": "D02",
    "PET": "PLASTIC_PET",
    "PBT": "PLASTIC_PBT",
    "ETP": "PLASTIC_ETP",
    # 20 Nov BOM
    "Epoxy": "EPOXY_LINKED",                    # client epoxy resin price, linked to S11 before 2018
    "Brass": "BRASS_PROXY",                     # BRASS_COPPER_SHARE x copper + rest x zinc, EUR
    "Commodity plastic": "PLASTIC_COMMODITY",   # PE, PVC, PP
}

# 5. Forecast targets ---------------------------------------------------------
# region: EU = European purchase proxy, WW = world market driver
MATERIAL_TARGETS = {
    "D01": "EU", "D02": "EU",
    "S07": "EU", "S08": "EU", "S09": "EU", "S10": "EU", "S11": "EU",
    "L01": "EU", "L02": "EU", "L03": "EU",
    "S01": "WW", "S02": "WW", "S03": "WW", "S04": "WW", "S05": "WW",
    "S12": "WW", "S13": "WW",
}
EXTRA_BACKTEST_SERIES = ["EPOXY"]  # backtested and forecast in the reports; not a CSV target

# LME cash and 3-month prices (EUR) for the copper and aluminium targets (lme_forward model)
LME_FORWARD = {
    "D01": ("LME_CU_CASH_EUR", "LME_CU_3M_EUR"), "S01": ("LME_CU_CASH_EUR", "LME_CU_3M_EUR"),
    "D02": ("LME_AL_CASH_EUR", "LME_AL_3M_EUR"), "S02": ("LME_AL_CASH_EUR", "LME_AL_3M_EUR"),
}

# Producer price indices: smoothed, and 0-2 months behind market prices
PRICE_INDEX_TARGETS = ["S07", "S08", "S09", "S10", "S11", "S12", "S13"]

# Market driver of each price index (pass-through model), chosen from economics
# and the lead-lag of monthly changes, not tuned on the backtest
PASS_THROUGH_DRIVERS = {
    "S07": ["D01"],        # EU copper PPI <- LME copper in EUR (same month)
    "S08": ["D02"],        # EU aluminium PPI <- LME aluminium in EUR (1 month)
    "S09": ["CRU_DE_HR"],  # EU iron & steel PPI <- CRU hot-rolled coil Germany (1 month)
    "S10": ["CRU_DE_HR"],  # German iron & steel PPI <- same (1 month)
    "S11": ["ED01"],       # EU plastics PPI <- Brent in EUR (1-2 months)
    "S12": ["CRU_DE_HR"],  # US steel mill PPI <- global steel cycle, CRU HR coil (2 months)
    "S13": ["E02"],        # US plastics PPI <- WTI crude (1 month)
    "EPOXY": ["ED01"],     # epoxy resin <- Brent in EUR (1 month)
}

# 6. Series added on top of the challenge CSVs (id -> description, unit, source)
EXTRA_SERIES_INFO = {
    "L01": ("CR coil, Germany, domestic, monthly average of weekly quotes", "EUR/t", "CRU (licensed)"),
    "L02": ("Stainless 304 CR-2mm, Germany, base price + alloy surcharge", "EUR/t", "CRU (licensed)"),
    "L03": ("HDG coil, Germany, domestic, monthly average of weekly quotes", "EUR/t", "CRU (licensed)"),
    "CRU_DE_HR": ("HR coil, Germany, monthly average", "EUR/t", "CRU (licensed)"),
    "CRU_FR_CR": ("CR coil, France, spot", "EUR/t", "CRU (licensed)"),
    "CRU_FR_HDG": ("HDG coil, France, spot", "EUR/t", "CRU (licensed)"),
    "CRU_FR_SS304": ("Stainless 304 CR-2mm, France, base + alloy", "EUR/t", "CRU (licensed)"),
    "MEPS_DE_CR": ("CR coil, Germany", "EUR/t", "MEPS (licensed)"),
    "MEPS_DE_HDG": ("HDG coil, Germany", "EUR/t", "MEPS (licensed)"),
    "MEPS_FR_CR": ("CR coil, France", "EUR/t", "MEPS (licensed)"),
    "MEPS_FR_HDG": ("HDG coil, France", "EUR/t", "MEPS (licensed)"),
    "LME_CU_CASH_EUR": ("LME copper cash, monthly average", "EUR/t", "Westmetall / LME"),
    "LME_CU_3M_EUR": ("LME copper 3-month, monthly average", "EUR/t", "Westmetall / LME"),
    "LME_AL_CASH_EUR": ("LME aluminium cash, monthly average", "EUR/t", "Westmetall / LME"),
    "LME_AL_3M_EUR": ("LME aluminium 3-month, monthly average", "EUR/t", "Westmetall / LME"),
    "LME_CU_STOCK": ("LME copper stocks, monthly mean", "t", "Westmetall / LME"),
    "LME_AL_STOCK": ("LME aluminium stocks, monthly mean", "t", "Westmetall / LME"),
    "EPOXY": ("Epoxy resin, Europe", "EUR/t", "Challenge file (Epoxy for student)"),
    "EPOXY_BENZENE": ("Benzene, Europe", "EUR/t", "Challenge file (Epoxy for student)"),
    "EPOXY_ACETONE": ("Acetone, Europe", "EUR/t", "Challenge file (Epoxy for student)"),
    "EPOXY_ECH": ("Epichlorohydrin, Europe", "EUR/t", "Challenge file (Epoxy for student)"),
    "EPOXY_OTHER": ("Other epoxy costs, Europe", "EUR/t", "Challenge file (Epoxy for student)"),
    "S03_EUR": ("Nickel LME converted with S06", "EUR/t", "Derived S03 / S06"),
    "S04_EUR": ("Iron ore converted with S06", "EUR/dmt", "Derived S04 / S06"),
    "S05_EUR": ("Zinc LME converted with S06", "EUR/t", "Derived S05 / S06"),
    "PLASTIC_PET": ("PET level, assumed 2021 level scaled by S11", "EUR/t", "Assumption x S11"),
    "PLASTIC_PBT": ("PBT level, assumed 2021 level scaled by S11", "EUR/t", "Assumption x S11"),
    "PLASTIC_ETP": ("ETP level, assumed 2021 level scaled by S11", "EUR/t", "Assumption x S11"),
    "PLASTIC_COMMODITY": ("PE / PVC / PP level, assumed 2021 level scaled by S11", "EUR/t", "Assumption x S11"),
    "EPOXY_LINKED": ("Epoxy resin, Europe; before its first month, linked to S11", "EUR/t", "Challenge file + S11"),
    "BRASS_PROXY": ("Brass CuZn37 = 0.63 x copper EUR + 0.37 x zinc EUR", "EUR/t", "Derived D01, S05_EUR"),
}

# 7. Backtest ------------------------------------------------------------------
BACKTEST_MIN_TRAIN = 36            # months of history before the first backtest origin

# Publication lag (months after the end of the reference month before the value is
# public). At an origin T, a series with lag L is only known up to T - L.
# Market prices (LME, IMF monthly averages of daily prices, ECB FX, CRU / MEPS weekly
# assessments, Ember day-ahead power) are known at month end: lag 0, not listed.
# Sources: Eurostat STS release calendar (PPI about 5 weeks after the month),
# BLS PPI release schedule (mid-following month), Bank of Japan CGPI (about day 10).
PUBLICATION_LAG_MONTHS = {
    "S07": 2, "S08": 2, "S09": 2, "S10": 2, "S11": 2,   # Eurostat PPI
    "E13": 2, "E14": 2, "E15": 2, "E16": 2,             # Eurostat PPI energy
    "E20": 3, "E21": 3, "ED06": 3,                      # Eurostat crude imports (about 3 months)
    "S12": 1, "S13": 1, "E17": 1, "E18": 1,             # US BLS PPI
    "E04": 1, "E19": 1,                                 # Bank of Japan CGPI
}
# True: models see context features (the `context` panel) only as published at each
# origin, in the backtest AND the official forecast. The target's own history is not
# masked (the data as provided is known at the origin); the cost of a real-time
# view of the target is reported in reports/price_ranges.md.
APPLY_PUBLICATION_LAG = True
# Last months of these series are provisional at the origin (Eurostat / BLS revise
# them). Kept in the official forecast (the organisers supplied them), flagged in the
# quality log, and a forecast without them is reported as a sensitivity.
PROVISIONAL_MONTHS = {
    "S07": 2, "S08": 2, "S09": 2, "S10": 2, "S11": 2,
    "S12": 1, "S13": 1,
}

# 8. Point-forecast model choice ------------------------------------------------
# Models live in src/model_registry.py; POINT_MODEL_OVERRIDES: series id -> model name
# (empty: POINT_MODEL_DEFAULT for every series).
POINT_MODEL_DEFAULT = "random_walk"
POINT_MODEL_OVERRIDES = {}
# True: the official P50 and the range calibration use the shipped
# models (config.FINAL_MODELS, rows "final" of src.backtest.harness / src.forecast_table;
# src.run builds them if missing or made on other data; after a change of FINAL_MODELS, rerun
# src.backtest.harness --reuse and src.forecast_table). The registry's model above still feeds the publication-lag checks and
# the data-assumption sensitivities. False: everything uses the registry's model (as before).
USE_SHIPPED_FORECASTS = True

# 9. Price ranges (P10 / P90) ----------------------------------------------------
INTERVAL_METHODS = ["model", "conformal_weighted", "conformal_vol"]  # candidates: the best pinball per horizon is used
# Challengers: scored and reported, never chosen, because they were designed after seeing
# the results. They remove the median of the past errors: they calibrate the spread, not the past bias
# (the 2022 crash pulled the signed conformal bands down afterwards).
INTERVAL_CHALLENGERS = ["conformal_weighted_centred", "conformal_vol_centred"]
INTERVAL_METHOD_OVERRIDE = None    # e.g. "conformal_vol" to force one method; None = best per horizon
INTERVAL_HALF_LIFE = 24            # months; recent errors weigh more in conformal_weighted
INTERVAL_MIN_CALIBRATION = 24      # past errors needed before an interval can be calibrated
EWMA_LAMBDA = 0.94                 # RiskMetrics decay for the volatility used by conformal_vol
# Stress ranges (decision tool): the 2021-22 shock repeats. P10 / P90 = the wider of the
# official band and today's P50 x the 10th / 90th percentile of the series' own moves over the same
# horizon, for the moves that ended in this window (same idea as the banks' "stressed VaR").
STRESS_WINDOW = ("2021-01-01", "2022-12-01")
STRESS_MIN_MOVES = 12              # fewer moves in the window -> the official band is kept

# 10. Submission CSV ---------------------------------------------------------------
SUBMISSION_SERIES = list(MATERIAL_TARGETS.keys())   # every priceable BOM proxy / driver
EUR_TONNE_SERIES = ["D01", "D02", "L01", "L02", "L03"]  # reported in EUR/t; others as index (origin=100)
SUBMISSION_FILE = OUTPUTS / f"{TEAM_ID}_forecast_{ORIGIN.replace('-', '')}.csv"

# 11. Quote rules (business assumptions, all editable in the decision tool) -------
# Unit selling prices: placeholders. RM6 = Schneider P50 2026 of the challenge's synthetic price benchmark;
# RM AirSeT = RM6 + 15% premium. ASSUMPTIONS, to be replaced by real offer prices.
UNIT_PRICE_EUR = {
    "RM6_NE_IQI_433520": 12233.0,
    "RM_AIRSET_IIQ_24KV_IEC": 14068.0,
}
MARGIN_TOLERANCE_PTS = 0.5         # margin erosion (pts of price) we accept without any clause
MAX_BUFFER_PCT = 1.0               # largest risk buffer (% of price) assumed still competitive; above -> indexation
SCENARIOS = {"downside": 0.1, "baseline": 0.5, "upside": 0.9}  # RM price scenario -> quantile
# What a fixed-price period covers: from the quote to the purchase of the metal. When the metal is bought
# depends on the client; ASSUMPTION: about a month after the contract is signed. So a price fixed for
# h months lets the offer itself stay open h - 1 months.
METAL_PURCHASE_LAG_MONTHS = 1
WIN_RATE = 0.30                    # share of offers that become orders (assumption)

# 11b. Today's quote rule replayed on history, and the hedging lever (src/replay.py) -----
# The products' walk-forward backtest starts in 2022-03; their cost (today's BOM at the prices of the
# time) goes back to 2016-11, so every past window can test today's rule.
REPLAY_PERIODS = [("2017-19", 2017, 2019), ("2020", 2020, 2020), ("2021-22", 2021, 2022), ("2023-26", 2023, 2026)]
HEDGE_SETS = {  # BOM components whose price is locked with futures / forwards, at the quote or at signature
    "LME metals": ["Copper", "Brass", "Aluminium"],  # liquid LME contracts (brass = copper + zinc)
    "LME metals + carbon steel": ["Copper", "Brass", "Aluminium", "Carbon steel", "Galvanised steel"],  # + steel HRC futures: thinner, basis risk vs CRU coil
}
LME_LOT_TONNES = 25.0              # one LME copper (or aluminium) lot

# 11c. Costed hedging scenario (src/hedging.py) ----------------------------------------
# Six ways to sell, replayed on every past window (hedging.STRATEGIES): no protection, forward at quote,
# forward at signature, call option, option on every offer, indexation clause. The forward's carry is the LME 3-month vs cash spread at the quote
# date (rolled for 6 / 9 months); the other costs below are ASSUMPTIONS, editable here.
HEDGE_SCENARIO_SET = "LME metals"  # what the scenario hedges (config.HEDGE_SETS)
LME_CARRY_TAGS = {"Copper": "CU", "Brass": "CU", "Aluminium": "AL"}  # forward spread used per hedged component
HEDGE_FEES_PCT = 0.05              # broker + exchange fees, round trip, % of the hedged notional
HEDGE_INITIAL_MARGIN_PCT = 10.0    # cash deposited with the clearing house, % of the notional (LME copper: roughly 5-15 %)
HEDGE_FUNDING_RATE_PCT = 4.0       # cost of that cash, and of an option premium paid upfront, % per year
OPTION_VOL_MONTHS = 24             # option premium: volatility of monthly LME copper changes over this many months

# 11d. Named stress scenarios (src/stress_scenarios.py) ---------------------------------
# Dates and sizes are fixed HERE, before any result is looked at.
# Real episodes: each material's own % move over 3 / 6 / 9 months from the start month, applied to
# today's cost of that material (today's bill of materials and cost shares). Real data only: the cost
# history is rebuilt from 2012-05 (first month of the CRU coil series supplied by the organisers).
# The start month is the month of the public event, or the month before it.
SCENARIO_EPISODES = [  # (key, name, start month, the public event)
    ("china_2015", "2015 China slowdown", "2015-06", "Chinese stock crash (June 2015), yuan devaluation (August 2015)"),
    ("steel_2016", "2016 steel rebound", "2016-02", "China announces steel capacity cuts (February 2016)"),
    ("trade_war_2018", "2018 US-China trade war", "2018-06", "first US tariffs on Chinese goods (6 July 2018)"),
    ("covid_2020", "2020 Covid-19", "2020-01", "WHO emergency (30 January 2020), lockdowns from March"),
    ("reopening_2020", "2020-21 reopening surge", "2020-11", "first vaccine results (9 November 2020)"),
    ("ukraine_2022", "2022 war in Ukraine", "2022-02", "invasion of Ukraine (24 February 2022)"),
    ("copper_2025", "2025-26 copper record run", "2025-09", "the twelve months before the forecast origin"),
]
# What-if shocks: each price factor moves by its own "1-in-20" six-month move, measured on its own
# history (95th percentile of 6-month % changes for a rise, 5th for a fall), so that every what-if is
# about equally rare. "Other things equal": the factors not listed do not move. No horizon: the shock
# happens between the quote and the purchase of the metal.
SCENARIO_SHOCK_MONTHS = 6
SCENARIO_SHOCK_QUANTILE = 0.95
SCENARIO_FACTORS = {  # factor: (long-panel series, what it is)
    "copper": ("S01", "LME copper, USD"),
    "aluminium": ("S02", "LME aluminium, USD"),
    "zinc": ("S05", "LME zinc, USD"),
    "nickel": ("S03", "LME nickel, USD"),
    "steel": ("L01", "CRU cold-rolled coil, Germany"),
    "plastics": ("S11", "EU producer prices of plastics"),
    "epoxy": ("EPOXY", "epoxy resin, Europe"),
    "eur_usd": ("S06", "US dollars per euro"),
}
SCENARIO_SHOCKS = [  # (name, the story, {factor: "rise" | "fall"})
    ("Copper supply crisis", "strike, export ban or sanctions in a producing country", {"copper": "rise"}),
    ("European steel crisis", "energy shock or trade barriers on steel", {"steel": "rise"}),
    ("Nickel crisis", "export ban or sanctions on a producer; hits the stainless surcharge", {"nickel": "rise"}),
    ("Oil shock", "conflict in an oil-producing region; hits plastics and epoxy", {"plastics": "rise", "epoxy": "rise"}),
    ("Euro falls against the dollar", "metals are priced in dollars: they cost more in euros", {"eur_usd": "fall"}),
    ("Dollar falls against the euro", "the mirror case: metals cost less in euros", {"eur_usd": "rise"}),
    ("Copper crisis with a weak euro", "the two together", {"copper": "rise", "eur_usd": "fall"}),
    ("Commodity boom", "every material rises at once",
     {"copper": "rise", "aluminium": "rise", "zinc": "rise", "nickel": "rise", "steel": "rise", "plastics": "rise", "epoxy": "rise"}),
    ("Global recession", "demand collapses: every material falls, the dollar rises",
     {"copper": "fall", "aluminium": "fall", "zinc": "fall", "nickel": "fall", "steel": "fall", "plastics": "fall", "epoxy": "fall",
      "eur_usd": "fall"}),
]
STAINLESS_NICKEL_CONTENT = 0.08    # stainless 304 holds about 8 % nickel by mass: the part of its price that follows nickel
PLASTIC_COMPONENTS = ["PET", "PBT", "ETP", "Commodity plastic"]  # BOM keys priced with the plastics index

# 12. LME reference for copper / aluminium offers (src/lme_reference.py) ------------------
# Which price should a 3 / 6 / 9-month offer be built on? Each reference is tested on
# every past quote month; the cost actually paid = LME cash monthly average of the
# delivery month. Fixed references are simple for the customer; indexed ones need a clause.
LME_REFERENCES = {
    "cash_at_quote": "fixed: LME cash monthly average of the quote month",
    "3m_at_quote": "fixed: LME 3-month monthly average of the quote month (hedgeable forward)",
    "cash_avg3_at_quote": "fixed: average of the last 3 LME cash monthly averages",
    "indexed_cash_m1": "indexed: LME cash average of the month before delivery",
    "indexed_cash_avg3_m1": "indexed: average of the 3 LME cash months before delivery",
}
LME_FIXED_REFERENCES = ["cash_at_quote", "3m_at_quote", "cash_avg3_at_quote"]
LME_METALS = {"Copper": "CU", "Aluminium": "AL"}   # BOM component key -> LME column tag

# 13. Sensitivities carried into the quote rules (src/sensitivity.py) -------------------
PLASTIC_LEVEL_SENSITIVITY = 0.30   # assumed plastic EUR/t levels moved by -30% / +30%

# 14. Procurement levers per material (used for the negotiation table) -----------------
PROCUREMENT_LEVERS = {
    "Copper": "Buy LME 3-month forward (or ask supplier for a fixed-price forward) at order intake; index supply contracts on LME cash monthly average",
    "Aluminium": "Same as copper on LME aluminium; negotiate the Rotterdam premium separately (L07 not available)",
    "Carbon steel": "Quarterly contracts indexed on a CRU / MEPS CR coil index; volume commitment against a cap",
    "Carbon steel (to confirm)": "As carbon steel; confirm the material with the plant BOM first",
    "Stainless steel": "Separate base price and alloy surcharge (nickel-driven); fix base price, pass surcharge through",
    "Galvanised steel": "Index on CRU / MEPS HDG coil; zinc coating extra follows LME zinc",
    "PET": "Annual contract indexed on the EU plastics PPI with a cap / floor",
    "PBT": "Annual contract indexed on the EU plastics PPI with a cap / floor; dual-source the grade",
    "ETP": "Identify the grades first (basket unknown), then index on the EU plastics PPI",
    "Epoxy": "Quarterly contract indexed on the epoxy resin price (or on Brent / benzene with a lag); second source",
    "Brass": "Index on LME copper and zinc (CuZn37 weights) or buy machined parts with a metal clause",
    "Commodity plastic": "PE / PVC / PP: annual price, no clause",
}

# Combination of the models by their past record (src/combination.py).
# Fixed before looking at the results, not tuned on the backtest.
COMBINATION_ANCHOR = "random_walk"  # always a candidate; the combination falls back to it
COMBINATION_TOP_K = 3               # equal-weight average of the 3 best candidates
COMBINATION_MIN_ERRORS = 24         # past errors a model needs before it can enter (as the interval calibration)
COMBINATION_HALF_LIFE = 24          # months: recent errors weigh more (as the interval calibration)

# 15. External public data: longer histories -------------------------------------
# Downloaded by `python -m src.data.fetch_external` into data/raw/external/
# (gitignored), then spliced in front of the challenge data by
# `python -m src.data.build_long_panel`. The challenge values are never changed.
EXTERNAL_DIR = DATA_RAW / "external"
LONG_PANEL_START = "1990-01"
IMF_LICENCE = "IMF Primary Commodity Prices via FRED: free use with attribution to the IMF"
EUROSTAT_LICENCE = "Eurostat: free reuse with acknowledgement of the source (Commission Decision 2011/833/EU)"
EXTERNAL_SERIES = {
    # panel column: (source, code, licence)
    "S01": ("FRED", "PCOPPUSDM", IMF_LICENCE),
    "S02": ("FRED", "PALUMUSDM", IMF_LICENCE),
    "S03": ("FRED", "PNICKUSDM", IMF_LICENCE),
    "S04": ("FRED", "PIORECRUSDM", IMF_LICENCE),
    "S05": ("FRED", "PZINCUSDM", IMF_LICENCE),
    "S06": ("FRED", "EXUSEU", "Federal Reserve H.10 via FRED: public domain"),
    "E23": ("FRED", "EXUSEU", "Federal Reserve H.10 via FRED: public domain"),
    "E01": ("FRED", "POILBREUSDM", IMF_LICENCE),
    "E02": ("FRED", "POILWTIUSDM", IMF_LICENCE),
    "E05": ("FRED", "PNGASEUUSDM", IMF_LICENCE),
    "E08": ("FRED", "PCOALAUUSDM", IMF_LICENCE),
    "S12": ("FRED", "WPU1017", "US BLS via FRED: public domain"),
    "S13": ("FRED", "PCU325211325211", "US BLS via FRED: public domain"),
    # EU producer price indices: the same Eurostat series as the challenge (identical values on 2016-11 -> 2026-09)
    "S07": ("Eurostat", "sts_inppd_m/EU27_2020/C2444", EUROSTAT_LICENCE),
    "S08": ("Eurostat", "sts_inppd_m/EU27_2020/C2442", EUROSTAT_LICENCE),
    "S09": ("Eurostat", "sts_inppd_m/EU27_2020/C241", EUROSTAT_LICENCE),
    "S10": ("Eurostat", "sts_inppd_m/DE/C241", EUROSTAT_LICENCE),
    "S11": ("Eurostat", "sts_inppd_m/EU27_2020/C2016", EUROSTAT_LICENCE),
}
# New columns (not in the challenge data): macro indicators, used as model inputs only
EXTERNAL_FEATURES = {
    "X_US_INDPRO": ("FRED", "INDPRO", "Federal Reserve G.17 via FRED: public domain"),
    "X_USD_BROAD": ("FRED", "TWEXBGSMTH", "Federal Reserve H.10 via FRED: public domain"),
    "X_US_10Y": ("FRED", "GS10", "Federal Reserve H.15 via FRED: public domain"),
}
# Derived series recomputed on the older months: column -> (numerator, denominator)
LONG_DERIVED = {
    "D01": ("S01", "S06"), "D02": ("S02", "S06"),
    "S03_EUR": ("S03", "S06"), "S04_EUR": ("S04", "S06"), "S05_EUR": ("S05", "S06"),
    "ED01": ("E01", "E23"),
}

# 16. Daily prices and month-end ratios ------------------------------------------
# Our metal, coil and energy series are monthly AVERAGES. If the daily price is a
# random walk, the best forecast of a future monthly average is the last daily
# price of the month, not the month's average (Working, 1960). The month-end
# ratio "last daily price / mean of the month" is that correction. Daily prices:
# `python -m src.data.fetch_daily` (internet, once), cut at the origin's last day.
WESTMETALL_LICENCE = ("Westmetall public market-data tables (LME cash settlement prices, data (c) London Metal "
                      "Exchange); used for research")
DAILY_SERIES = {
    # name: (source, code, licence)
    "LME_CU": ("Westmetall", "LME_Cu_cash", WESTMETALL_LICENCE),
    "LME_AL": ("Westmetall", "LME_Al_cash", WESTMETALL_LICENCE),
    "LME_NI": ("Westmetall", "LME_Ni_cash", WESTMETALL_LICENCE),
    "LME_ZN": ("Westmetall", "LME_Zn_cash", WESTMETALL_LICENCE),
    "EURUSD": ("FRED", "DEXUSEU", "Federal Reserve H.10 via FRED: public domain"),
    "BRENT": ("FRED", "DCOILBRENTEU", "U.S. EIA via FRED: public domain"),
    "WTI": ("FRED", "DCOILWTICO", "U.S. EIA via FRED: public domain"),
}
DAILY_FIRST_YEAR = 2008            # first year downloaded (Westmetall tables start in 2008)
MIN_DAYS_PER_MONTH = 10            # fewer daily prices in a month: no month-end ratio for it
# Month-end ratio columns built from daily prices: column -> (daily series, convert to EUR with daily EUR/USD?)
MONTH_END_FROM_DAILY = {
    "GAP_S01": ("LME_CU", False), "GAP_S02": ("LME_AL", False), "GAP_S03": ("LME_NI", False),
    "GAP_S05": ("LME_ZN", False), "GAP_D01": ("LME_CU", True), "GAP_D02": ("LME_AL", True),
    "GAP_ED01": ("BRENT", True), "GAP_E02": ("WTI", False),
}
# Series -> its month-end ratio column (targets of rw_month_end, drivers of pass_through_plus).
# CRU coil ratios come from the last weekly quote of the month in the CRU sheet we already load.
MONTH_END_GAPS = {
    "S01": "GAP_S01", "S02": "GAP_S02", "S03": "GAP_S03", "S05": "GAP_S05",
    "D01": "GAP_D01", "D02": "GAP_D02", "L01": "GAP_L01", "L03": "GAP_L03",
    "CRU_DE_HR": "GAP_CRU_DE_HR", "ED01": "GAP_ED01", "E02": "GAP_E02",
}
# Nowcast of a series published late from a driver that leads it (stainless_nowcast): the
# alloy surcharge of stainless follows nickel 1-2 months later, and CRU stainless is one month late.
NOWCAST_DRIVERS = {"L02": "S03_EUR"}
EXTRA_SERIES_INFO.update({
    "GAP_S01": ("Copper LME cash (USD): last daily price of the month / monthly mean", "ratio", "Westmetall daily (public)"),
    "GAP_S02": ("Aluminium LME cash (USD): last daily price / monthly mean", "ratio", "Westmetall daily (public)"),
    "GAP_S03": ("Nickel LME cash (USD): last daily price / monthly mean", "ratio", "Westmetall daily (public)"),
    "GAP_S05": ("Zinc LME cash (USD): last daily price / monthly mean", "ratio", "Westmetall daily (public)"),
    "GAP_D01": ("Copper LME cash in EUR (daily FX): last daily price / monthly mean", "ratio", "Westmetall + FRED DEXUSEU"),
    "GAP_D02": ("Aluminium LME cash in EUR (daily FX): last daily price / monthly mean", "ratio", "Westmetall + FRED DEXUSEU"),
    "GAP_ED01": ("Brent in EUR (daily FX): last daily price / monthly mean", "ratio", "FRED DCOILBRENTEU + DEXUSEU"),
    "GAP_E02": ("WTI (USD): last daily price / monthly mean", "ratio", "FRED DCOILWTICO"),
    "GAP_L01": ("CRU CR coil Germany: last weekly quote of the month / CRU monthly average", "ratio", "CRU (licensed)"),
    "GAP_L03": ("CRU HDG coil Germany: last weekly quote / CRU monthly average", "ratio", "CRU (licensed)"),
    "GAP_CRU_DE_HR": ("CRU HR coil Germany: last weekly quote / CRU monthly average", "ratio", "CRU (licensed)"),
})

# 17. What we ship ---------------------------------------------------------------
# The central forecast of each series follows from how its price is formed, not
# from picking the best backtest score: traded prices start from where the month
# ended; cost indices are baskets of those prices; price indices follow their
# market with a delay; stainless follows nickel, which is known before it.
# The chosen model's band is re-calibrated downstream (src/intervals.py).
FINAL_MODEL_DEFAULT = "random_walk"  # iron ore (no free daily price), epoxy; also the fallback if a model abstains
FINAL_MODELS = {
    "D01": "rw_month_end", "D02": "rw_month_end", "S01": "rw_month_end", "S02": "rw_month_end",
    "S03": "rw_month_end", "S05": "rw_month_end", "L01": "rw_month_end", "L03": "rw_month_end",
    "RM6_NE_IQI_433520": "rw_month_end", "RM_AIRSET_IIQ_24KV_IEC": "rw_month_end",
    # price indices: long public history (Eurostat 2000+, US 1990+), P50 flat after 3 months
    "S07": "pass_through_plus_long", "S08": "pass_through_plus_long", "S09": "pass_through_plus_long",
    "S10": "pass_through_plus_long", "S11": "pass_through_plus_long", "S12": "pass_through_plus_long",
    "S13": "pass_through_plus_long",
    "L02": {3: "stainless_nowcast"},  # the nickel edge lasts about 3 months; naive at 6 and 9
}
