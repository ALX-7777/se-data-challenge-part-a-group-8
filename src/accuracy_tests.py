"""How sure are we of the accuracy table? Error bars, Diebold-Mariano tests, and when the ranges miss.

The accuracy table (reports/backtest.md) gives, per group and horizon, the median ratio of mean absolute
error between the shipped model and the no-change forecast. Three checks of how solid it is:

1. Moving-block bootstrap over origins: origins are resampled in blocks of 12 consecutive months (longer
   than the 9-month overlap of the errors), the same blocks for every series so that series stay as
   correlated as they were, and the median ratio is recomputed. 90 % interval and share of resamples < 1.
2. Diebold-Mariano test per series and horizon on the absolute-error differential: Newey-West variance
   with h - 1 lags (overlapping h-month errors) and the Harvey-Leybourne-Newbold small-sample correction.
3. Conditional coverage of the model's band (Christoffersen 1998): on non-overlapping origins (every h-th
   month), is a miss more likely right after a miss? Clustered misses are why the stress setting exists.

Only backtest rows are used (data/processed/backtest_forecasts.parquet); nothing here changes a forecast.
"""

import numpy as np  # resampling
import pandas as pd  # tables
from scipy import stats  # t and chi-square distributions

import config  # horizons
from src.backtest.harness import series_group  # report groups

BLOCK_MONTHS = 12
RESAMPLES = 1000
SEED = 20261124  # fixed, so the report is reproducible


# 1. Paired errors ----------------------------------------------------------------------------
def paired_errors(backtest, model="final", benchmark="random_walk"):
    """One row per series x horizon x origin with the absolute error of the model and of the benchmark."""
    rows = backtest[backtest["horizon"].isin(config.HORIZONS) & backtest["model"].isin([model, benchmark])]
    p50 = rows.pivot_table(index=["series", "horizon", "origin"], columns="model", values="p50")
    actual = rows.groupby(["series", "horizon", "origin"])["actual"].first()
    table = p50.join(actual).dropna().reset_index()
    table["error_model"] = (table[model] - table["actual"]).abs()
    table["error_benchmark"] = (table[benchmark] - table["actual"]).abs()
    table["group"] = table["series"].map(series_group)
    return table


def median_ratio(table, weights=None):
    """Median across series (per group x horizon) of mean absolute error, model / benchmark."""
    if weights is None:
        weights = np.ones(len(table))
    weighted = pd.DataFrame({"group": table["group"], "horizon": table["horizon"], "series": table["series"],
                             "model": table["error_model"].to_numpy() * weights,
                             "benchmark": table["error_benchmark"].to_numpy() * weights})
    sums = weighted.groupby(["group", "horizon", "series"])[["model", "benchmark"]].sum()
    return (sums["model"] / sums["benchmark"]).groupby(level=["group", "horizon"]).median()


# 2. Block bootstrap --------------------------------------------------------------------------------
def block_weights(n_origins, block, rng):
    """How many times each origin is drawn in one moving-block resample of the same length."""
    n_blocks = int(np.ceil(n_origins / block))
    starts = rng.integers(0, n_origins - block + 1, size=n_blocks)
    picked = np.concatenate([np.arange(start, start + block) for start in starts])[:n_origins]
    return np.bincount(picked, minlength=n_origins)


def bootstrap_ratios(table, resamples=RESAMPLES, block=BLOCK_MONTHS, seed=SEED):
    """Point median ratio, 90 % interval and share of resamples below 1, per group x horizon."""
    origins = np.sort(table["origin"].unique())
    position = pd.Series(np.arange(len(origins)), index=origins)
    row_position = position.loc[table["origin"]].to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        counts = block_weights(len(origins), block, rng)
        draws.append(median_ratio(table, counts[row_position]))
    draws = pd.concat(draws, axis=1)
    point = median_ratio(table)
    summary = pd.DataFrame({
        "ratio": point,
        "low_5pct": draws.quantile(0.05, axis=1),
        "high_95pct": draws.quantile(0.95, axis=1),
        "share_below_1_pct": (draws < 1.0).mean(axis=1) * 100,
    })
    return summary.reset_index()


# 3. Diebold-Mariano --------------------------------------------------------------------------------
def diebold_mariano(differential, horizon):
    """(statistic, one-sided p-value that the model is better) for a loss differential (model - benchmark).

    Newey-West variance with horizon - 1 lags (Bartlett weights, always positive), Harvey-Leybourne-Newbold
    small-sample correction, Student t with T - 1 degrees of freedom.
    """
    values = np.asarray(differential, dtype=float)
    count = len(values)
    if count < 8:
        return np.nan, np.nan
    centred = values - values.mean()
    variance = float(np.mean(centred ** 2))
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        variance += 2.0 * weight * float(np.mean(centred[lag:] * centred[:-lag]))
    if variance <= 0:
        return np.nan, np.nan
    statistic = values.mean() / np.sqrt(variance / count)
    correction = np.sqrt((count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count)
    statistic = statistic * correction
    return float(statistic), float(stats.t.cdf(statistic, df=count - 1))


def diebold_mariano_table(table, level=0.05):
    """Per series x horizon: DM statistic and p-value; per group x horizon: series significantly better / worse."""
    rows = []
    for (series, horizon), group in table.groupby(["series", "horizon"], sort=False):
        ordered = group.sort_values("origin")
        differential = ordered["error_model"] - ordered["error_benchmark"]
        statistic, p_better = diebold_mariano(differential, int(horizon))
        rows.append({"series": series, "group": series_group(series), "horizon": int(horizon), "origins": len(ordered),
                     "dm_statistic": statistic, "p_better": p_better})
    per_series = pd.DataFrame(rows)
    summary = per_series.groupby(["group", "horizon"]).agg(
        series=("series", "size"),
        better=("p_better", lambda p: int((p < level).sum())),
        worse=("p_better", lambda p: int((p > 1 - level).sum())),
    ).reset_index()
    return per_series, summary


# 4. Conditional coverage (Christoffersen) ------------------------------------------------------------
def transition_counts(hits):
    """(n00, n01, n10, n11): transitions between consecutive observations of a 0/1 sequence."""
    hits = np.asarray(hits, dtype=int)
    previous, current = hits[:-1], hits[1:]
    return (int(((previous == 0) & (current == 0)).sum()), int(((previous == 0) & (current == 1)).sum()),
            int(((previous == 1) & (current == 0)).sum()), int(((previous == 1) & (current == 1)).sum()))


def independence_test(n00, n01, n10, n11):
    """Christoffersen likelihood-ratio test of independence: (P(miss | no miss before), P(miss | miss before), p)."""
    def log_likelihood(probability, misses, total):
        if total == 0:
            return 0.0
        probability = min(max(probability, 1e-12), 1 - 1e-12)
        return misses * np.log(probability) + (total - misses) * np.log(1 - probability)

    after_hit_free = n00 + n01
    after_hit = n10 + n11
    if after_hit_free == 0 or after_hit == 0:
        return np.nan, np.nan, np.nan
    pi01 = n01 / after_hit_free
    pi11 = n11 / after_hit
    pooled = (n01 + n11) / (after_hit_free + after_hit)
    restricted = log_likelihood(pooled, n01 + n11, after_hit_free + after_hit)
    unrestricted = log_likelihood(pi01, n01, after_hit_free) + log_likelihood(pi11, n11, after_hit)
    statistic = max(2.0 * (unrestricted - restricted), 0.0)
    return pi01, pi11, float(stats.chi2.sf(statistic, df=1))


def coverage_clustering(backtest, model="final"):
    """Per group x horizon: miss rate and whether misses follow misses, on non-overlapping origins.

    Two kinds of miss: above P90 (design 10 %) and outside [P10, P90] (design 20 %). For each series the
    origins are split into h sequences spaced h months apart (no overlap inside a sequence); transitions
    are pooled over sequences and series of a group.
    """
    rows = backtest[backtest["horizon"].isin(config.HORIZONS) & (backtest["model"] == model)].dropna(
        subset=["actual", "p10", "p90"])
    results = []
    for (group_name, horizon), group in rows.assign(group=rows["series"].map(series_group)).groupby(["group", "horizon"]):
        for kind in ["above_p90", "outside_band"]:
            counts = np.zeros(4, dtype=int)
            misses, total = 0, 0
            for _, series_rows in group.groupby("series"):
                ordered = series_rows.sort_values("origin").reset_index(drop=True)
                if kind == "above_p90":
                    hits = (ordered["actual"] > ordered["p90"]).astype(int).to_numpy()
                else:
                    hits = ((ordered["actual"] > ordered["p90"]) | (ordered["actual"] < ordered["p10"])).astype(int).to_numpy()
                misses += int(hits.sum())
                total += len(hits)
                for offset in range(int(horizon)):
                    sequence = hits[offset::int(horizon)]
                    if len(sequence) > 1:
                        counts += np.array(transition_counts(sequence))
            pi01, pi11, p_value = independence_test(*counts)
            results.append({"group": group_name, "horizon": int(horizon), "miss": kind,
                            "design_pct": 10.0 if kind == "above_p90" else 20.0,
                            "miss_rate_pct": misses / total * 100 if total else np.nan,
                            "after_no_miss_pct": pi01 * 100, "after_miss_pct": pi11 * 100,
                            "p_independent": p_value, "transitions": int(counts.sum())})
    return pd.DataFrame(results)


def run(backtest):
    """All three checks: bootstrap summary, Diebold-Mariano summary (and per series), clustering of misses."""
    table = paired_errors(backtest)
    per_series, dm_summary = diebold_mariano_table(table)
    return {"bootstrap": bootstrap_ratios(table), "dm": dm_summary, "dm_per_series": per_series,
            "clustering": coverage_clustering(backtest)}
