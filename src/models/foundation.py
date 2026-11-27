"""Chronos-Bolt (Amazon, Apache-2.0): a pretrained time-series model, used zero-shot.

The model learnt the typical shapes of time series from a large public corpus.
It forecasts a new series without any training on our data ("zero-shot") and
outputs quantiles directly. We give it the long history of the target as known
at the origin (src/models/context.py) and read the P10 / P50 / P90 at the
number of steps needed.

Contamination caveat: the model was released in Nov 2024 and trained on public
data. If some of our series were in its training set, origins before its
release may be flattered, so the backtest report also scores every model on
target months from 2025 only.

The model is deterministic: the same input gives the same output. Forecasts
are therefore cached on disk (data/processed/chronos_cache.parquet), keyed by
the model and the exact input values, so a rerun does not recompute them and
any change in the data forces a recomputation.
"""

import hashlib  # key of the cache = hash of the input values

import numpy as np  # arrays
import pandas as pd  # cache table

import config  # quantiles and paths

MODEL_ID = "amazon/chronos-bolt-base"
MAX_STEPS = 12              # forecast once per series and origin, read the step needed
CACHE_PATH = config.DATA_PROCESSED / "chronos_cache.parquet"

_state = {"pipeline": None, "cache": None, "new_entries": 0}


def load_pipeline():
    """Load the pretrained model once (downloaded from Hugging Face on first use)."""
    if _state["pipeline"] is None:
        import torch  # only needed for this model
        from chronos import BaseChronosPipeline  # Apache-2.0
        _state["pipeline"] = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu", torch_dtype=torch.float32)
    return _state["pipeline"]


def cache():
    """{key: MAX_STEPS x 3 array of quantile levels}, loaded from disk on first use."""
    if _state["cache"] is None:
        _state["cache"] = {}
        if CACHE_PATH.exists():
            table = pd.read_parquet(CACHE_PATH)
            for key, group in table.groupby("key", sort=False):
                _state["cache"][key] = group.sort_values("step")[["q10", "q50", "q90"]].to_numpy()
    return _state["cache"]


def save_cache():
    """Write the cache to disk if new forecasts were computed (called at the end of each run)."""
    if _state["cache"] is None or _state["new_entries"] == 0:
        return
    rows = []
    for key in _state["cache"]:
        values = _state["cache"][key]
        for step in range(len(values)):
            rows.append({"key": key, "step": step + 1, "q10": values[step, 0], "q50": values[step, 1], "q90": values[step, 2]})
    pd.DataFrame(rows).to_parquet(CACHE_PATH)
    _state["new_entries"] = 0


def monthly_levels(context):
    """Long history of the target in price levels, one value per month (inside gaps interpolated)."""
    history = context.long_history
    index = pd.date_range(history.index[0], history.index[-1], freq="MS")
    return np.exp(history.reindex(index).interpolate(limit_area="inside").to_numpy())


def chronos_bolt(context):
    """Chronos-Bolt foundation model (Amazon), zero-shot on the long history; quantiles at the needed step."""
    if context.steps > MAX_STEPS:
        return None
    levels = monthly_levels(context)
    key = MODEL_ID + ":" + hashlib.sha1(levels.astype(np.float64).tobytes()).hexdigest()
    store = cache()
    if key not in store:
        import torch  # only needed for this model
        quantiles, _ = load_pipeline().predict_quantiles(
            inputs=torch.tensor(levels, dtype=torch.float32), prediction_length=MAX_STEPS,
            quantile_levels=config.QUANTILES)
        store[key] = quantiles[0].numpy().astype(np.float64)
        _state["new_entries"] = _state["new_entries"] + 1
    row = store[key][context.steps - 1]
    forecast = {}
    for position, q in enumerate(config.QUANTILES):
        forecast[q] = float(np.log(row[position]))
    return forecast
