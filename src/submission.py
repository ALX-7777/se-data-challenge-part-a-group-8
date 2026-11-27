"""Build and validate the forecast CSV for the organisers.

Validate a file:  python -m src.submission path/to/team_08_forecast_202609.csv
"""

import sys  # command-line argument

import pandas as pd  # tables and dates

import config  # team id, origin, horizons, units

COLUMNS = ["team_id", "target_type", "target_id", "region", "origin_month", "horizon_m", "target_month",
           "unit", "p10", "p50", "p90", "model_name", "ai_tools"]
INDEX_UNIT = "index (origin=100)"


def build_submission(forecasts):
    """Turn the official forecasts into the CSV layout required by the organisers.

    EUR/t series keep their level. Every other series (PPI indices, USD prices)
    and the BOM indices are rebased so the last observed month = 100.
    """
    rows = []
    for _, row in forecasts.iterrows():
        if row["target_id"] in config.EUR_TONNE_SERIES:
            unit = "EUR/t"
            scale = 1.0
        else:
            unit = INDEX_UNIT
            scale = 100.0 / row["last_value"]
        rows.append({
            "team_id": config.TEAM_ID,
            "target_type": row["target_type"],
            "target_id": row["target_id"],
            "region": row["region"],
            "origin_month": config.ORIGIN,
            "horizon_m": int(row["horizon_m"]),
            "target_month": f"{row['target_month']:%Y-%m}",
            "unit": unit,
            "p10": round(row["p10"] * scale, 4),
            "p50": round(row["p50"] * scale, 4),
            "p90": round(row["p90"] * scale, 4),
            "model_name": f"{row['model_name']}+{row['interval_method']}",
            "ai_tools": config.AI_TOOLS,
        })
    return pd.DataFrame(rows)[COLUMNS]


def validate_submission(table):
    """Return a list of problems (empty list = valid)."""
    problems = []

    # 1. Columns
    if list(table.columns) != COLUMNS:
        problems.append(f"columns must be exactly {COLUMNS}")
        return problems

    # 2. Expected rows
    expected = set()
    for series_id in config.SUBMISSION_SERIES:
        for h in config.HORIZONS:
            expected.add((series_id, h))
    for product_ref in config.PRODUCT_IDS:
        for h in config.HORIZONS:
            expected.add((config.PRODUCT_IDS[product_ref], h))
    found = set()
    for _, row in table.iterrows():
        found.add((row["target_id"], int(row["horizon_m"])))
    if found != expected:
        problems.append(f"missing rows {sorted(expected - found)}, unexpected rows {sorted(found - expected)}")
    if len(table) != len(found):
        problems.append("duplicate (target_id, horizon_m) rows")

    # 3. Row-level rules
    origin = pd.Timestamp(config.ORIGIN + "-01")
    for position, row in table.iterrows():
        label = f"row {position} ({row['target_id']}, h={row['horizon_m']})"
        if row["target_type"] not in ["material", "bom_index"]:
            problems.append(f"{label}: bad target_type")
        if row["region"] not in ["EU", "WW"]:
            problems.append(f"{label}: bad region")
        if str(row["origin_month"]) != config.ORIGIN:
            problems.append(f"{label}: origin_month must be {config.ORIGIN}")
        expected_target = f"{origin + pd.DateOffset(months=int(row['horizon_m'])):%Y-%m}"
        if str(row["target_month"]) != expected_target:
            problems.append(f"{label}: target_month should be {expected_target}")
        if row["unit"] not in ["EUR/t", INDEX_UNIT]:
            problems.append(f"{label}: bad unit")
        values = [row["p10"], row["p50"], row["p90"]]
        if pd.isna(values).any():
            problems.append(f"{label}: missing quantile")
        elif not (row["p10"] <= row["p50"] <= row["p90"]):
            problems.append(f"{label}: needs p10 <= p50 <= p90")
        elif row["p10"] <= 0:
            problems.append(f"{label}: prices must be positive")
    return problems


def write_submission(table):
    """Validate and write the CSV to config.SUBMISSION_FILE."""
    problems = validate_submission(table)
    if len(problems) > 0:
        raise ValueError("Invalid submission:\n" + "\n".join(problems))
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.SUBMISSION_FILE, index=False)
    return config.SUBMISSION_FILE


def main():
    """Validate the CSV given on the command line (or the default submission file)."""
    path = config.SUBMISSION_FILE
    if len(sys.argv) > 1:
        path = sys.argv[1]
    table = pd.read_csv(path, dtype={"origin_month": str, "target_month": str})
    problems = validate_submission(table)
    if len(problems) > 0:
        print("INVALID:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print(f"OK: {path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
