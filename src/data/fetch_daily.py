"""Download the daily prices behind the month-end ratios.

Run with:  python -m src.data.fetch_daily   (needs internet, once; about 2 minutes)
Writes data/raw/external/daily_<name>.csv and data/raw/external/daily_manifest.csv (gitignored).

Sources (config.DAILY_SERIES):
- LME cash settlement prices of copper, aluminium, nickel and zinc: Westmetall's
  public tables, one page per metal and year;
- EUR/USD (Federal Reserve H.10), Brent and WTI (U.S. EIA): FRED, public domain.

The sources also publish the days after the origin (the 2026 Westmetall page runs
to November). Everything after the last day of the origin month is dropped HERE,
before saving, so later prices never reach the copy the pipeline reads. The
manifest records how many rows were dropped.
"""

import datetime  # download date for the manifest
import io  # read the downloaded CSV text
import re  # parse the Westmetall HTML tables
import time  # short pause between page requests
import urllib.request  # plain HTTPS download, no extra dependency

import pandas as pd  # parse and save

import config  # series list, paths, origin
from src.checks import to_month_start  # origin month
from src.data.fetch_external import FRED_URL, USER_AGENT  # same FRED endpoint and client name as the monthly downloads

WESTMETALL_URL = "https://www.westmetall.com/en/markdaten.php?action=table&field={code}&year={year}"
PAUSE_SECONDS = 0.5        # between Westmetall pages
MONTH_NAMES = {name: number for number, name in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


def daily_path(name):
    """Local file of one daily series."""
    return config.EXTERNAL_DIR / f"daily_{name.lower()}.csv"


def last_allowed_day():
    """Last day of the origin month: nothing later may be saved."""
    return to_month_start(config.ORIGIN) + pd.offsets.MonthEnd(0)


def cut_at_origin(series):
    """(series without the days after the origin month, number of days dropped)."""
    keep = series.index <= last_allowed_day()
    return series[keep], int((~keep).sum())


def download_text(url):
    """Text of one web page or CSV."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_westmetall(text):
    """Daily cash settlement prices (Series, date index) from one Westmetall yearly table.

    Each row reads: date ("20. November 2026"), cash settlement, 3-month, stock.
    """
    prices = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cells = []
        for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S):
            cells.append(re.sub(r"<[^>]+>", "", cell).strip())
        if len(cells) < 2:
            continue
        match = re.fullmatch(r"(\d{1,2})\. ([A-Za-z]+) (\d{4})", cells[0])
        if match is None or match.group(2) not in MONTH_NAMES:
            continue
        value = pd.to_numeric(cells[1].replace(",", ""), errors="coerce")
        if pd.isna(value):
            continue
        day = pd.Timestamp(int(match.group(3)), MONTH_NAMES[match.group(2)], int(match.group(1)))
        prices[day] = float(value)
    return pd.Series(prices, dtype=float).sort_index()


def download_westmetall(code):
    """Daily cash prices of one metal, every year from config.DAILY_FIRST_YEAR to the origin year."""
    parts = []
    for year in range(config.DAILY_FIRST_YEAR, to_month_start(config.ORIGIN).year + 1):
        parts.append(parse_westmetall(download_text(WESTMETALL_URL.format(code=code, year=year))))
        time.sleep(PAUSE_SECONDS)
    series = pd.concat(parts).sort_index()
    return series[~series.index.duplicated(keep="last")]


def download_fred_daily(code):
    """One daily FRED series (FRED writes "." for holidays: dropped)."""
    table = pd.read_csv(io.StringIO(download_text(FRED_URL.format(code=code))))
    dates = pd.to_datetime(table.iloc[:, 0])
    values = pd.to_numeric(table.iloc[:, 1], errors="coerce")
    series = pd.Series(values.to_numpy(), index=dates).dropna()
    return series[series.index >= pd.Timestamp(config.DAILY_FIRST_YEAR, 1, 1)]


def main():
    """Download every daily series, drop the days after the origin month, save, write the manifest."""
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    rows = []
    for name in config.DAILY_SERIES:
        source, code, licence = config.DAILY_SERIES[name]
        if source == "Westmetall":
            series = download_westmetall(code)
            url = WESTMETALL_URL.format(code=code, year="<year>")
        elif source == "FRED":
            series = download_fred_daily(code)
            url = FRED_URL.format(code=code)
        else:
            raise ValueError(f"Unknown source {source}")
        if len(series) == 0:
            raise ValueError(f"{source} {code}: no data")
        series, dropped = cut_at_origin(series)
        series.rename("price").rename_axis("date").to_csv(daily_path(name))
        rows.append({
            "name": name, "source": source, "code": code, "licence": licence, "downloaded": today,
            "first": f"{series.index.min():%Y-%m-%d}", "last": f"{series.index.max():%Y-%m-%d}",
            "days": len(series), "days_dropped_after_origin": dropped, "url": url,
        })
        print(f"{name} ({source} {code}): {series.index.min():%Y-%m-%d} -> {series.index.max():%Y-%m-%d}, "
              f"{len(series)} days, {dropped} later days dropped")
    pd.DataFrame(rows).to_csv(config.EXTERNAL_DIR / "daily_manifest.csv", index=False)
    print(f"manifest -> {config.EXTERNAL_DIR / 'daily_manifest.csv'}")


if __name__ == "__main__":
    main()
