"""Download the public series that extend the challenge data backwards, and the macro model inputs.

Run with:  python -m src.data.fetch_external   (needs internet, once)
Writes data/raw/external/<source>_<code>.csv and data/raw/external/manifest.csv
(gitignored). The list of series and their licences is in config.EXTERNAL_SERIES
and config.EXTERNAL_FEATURES.

Everything after the origin is downloaded too (the sources publish it), but the
long panel is cut at the origin exactly like the main panel.
"""

import datetime  # download date for the manifest
import io  # read the downloaded text as a file
import json  # Eurostat answers in JSON-stat
import urllib.request  # plain HTTPS download, no extra dependency

import pandas as pd  # parse and save

import config  # series list and paths

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
# FRED's public CSV endpoint answers command-line clients and stalls on unknown
# ones; the alternative is the official API (api.stlouisfed.org), which needs a key.
USER_AGENT = "curl/8.9.1"
# Eurostat dissemination API (JSON-stat), no key. Code = "dataset/geo/nace", monthly, unadjusted, 2021 = 100.
EUROSTAT_URL = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}"
                "?format=JSON&lang=EN&geo={geo}&nace_r2={nace}&s_adj=NSA&unit=I21")


def external_path(source, code):
    """Local file of one external series."""
    return config.EXTERNAL_DIR / f"{source.lower()}_{code.replace('/', '_')}.csv"


def source_url(source, code):
    """Download address of one external series (for the manifest)."""
    if source == "Eurostat":
        dataset, geo, nace = code.split("/")
        return EUROSTAT_URL.format(dataset=dataset, geo=geo, nace=nace)
    return FRED_URL.format(code=code)


def download_eurostat(code):
    """Return a monthly Series (month start index) for one Eurostat series "dataset/geo/nace"."""
    request = urllib.request.Request(source_url("Eurostat", code), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.load(response)
    positions = data["dimension"]["time"]["category"]["index"]  # {"2000-01": 0, ...}
    month_of = {}
    for month in positions:
        month_of[positions[month]] = month
    values = {}
    for position in data.get("value", {}):
        values[pd.Timestamp(month_of[int(position)] + "-01")] = float(data["value"][position])
    series = pd.Series(values, dtype=float, name=code).sort_index()
    if len(series) == 0:
        raise ValueError(f"Eurostat {code}: no data")
    return series


def download_fred(code):
    """Return a monthly Series (month start index) for one FRED code."""
    request = urllib.request.Request(FRED_URL.format(code=code), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8")
    table = pd.read_csv(io.StringIO(text))
    dates = pd.to_datetime(table.iloc[:, 0])
    values = pd.to_numeric(table.iloc[:, 1], errors="coerce")  # FRED writes "." for missing
    series = pd.Series(values.to_numpy(), index=dates, name=code).dropna()
    if len(series) == 0:
        raise ValueError(f"FRED {code}: no data")
    if (series.index.day != 1).any():
        raise ValueError(f"FRED {code}: not a monthly series")
    return series


def main():
    """Download every series of config.EXTERNAL_SERIES and config.EXTERNAL_FEATURES once and write the manifest."""
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    rows = []
    done = {}
    wanted = dict(config.EXTERNAL_SERIES)
    wanted.update(config.EXTERNAL_FEATURES)
    for column in wanted:
        source, code, licence = wanted[column]
        if (source, code) not in done:
            if source == "FRED":
                series = download_fred(code)
            elif source == "Eurostat":
                series = download_eurostat(code)
            else:
                raise ValueError(f"Unknown source {source}")
            series.rename_axis("month").to_csv(external_path(source, code))
            done[(source, code)] = series
            print(f"{source} {code}: {series.index.min():%Y-%m} -> {series.index.max():%Y-%m} ({len(series)} months)")
        series = done[(source, code)]
        rows.append({
            "column": column, "source": source, "code": code, "licence": licence,
            "downloaded": today, "first": f"{series.index.min():%Y-%m}", "last": f"{series.index.max():%Y-%m}",
            "url": source_url(source, code),
        })
    pd.DataFrame(rows).to_csv(config.EXTERNAL_DIR / "manifest.csv", index=False)
    print(f"manifest -> {config.EXTERNAL_DIR / 'manifest.csv'}")


if __name__ == "__main__":
    main()
