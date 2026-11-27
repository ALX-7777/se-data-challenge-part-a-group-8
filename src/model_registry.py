"""Point-forecast models of the naive pipeline (src/forecast.py), chosen per series in config.

CONTRACT for every model here (the naive baselines):

    def my_model(train_log, h, origin, context=None):
        '''
        train_log : pd.Series of log prices, month-start index, last date <= origin
        h         : int, months between the last observation and the target month
        origin    : pd.Timestamp, forecast origin (never use data after it)
        context   : pd.DataFrame or None, the whole panel cut at the origin
                    (energy etc.); a feature must use rows <= origin only
        returns   : {0.1: log P10, 0.5: log P50, 0.9: log P90}
        '''

Only the P50 is required to be good: the P10 / P90 are re-calibrated on the
model's own backtest errors in src/intervals.py. The model chosen here
(config.POINT_MODEL_DEFAULT unless config.POINT_MODEL_OVERRIDES says otherwise)
feeds the publication-lag checks and the data-assumption sensitivities, and the
official P50 only when config.USE_SHIPPED_FORECASTS is False.

New forecasting models go in src/models/registry.py (signature model(context),
src/models/context.py): python -m src.backtest.harness backtests them and
config.FINAL_MODELS picks the one we ship for each series.
"""

import config  # default model and per-series overrides
from src.backtest.baselines import BASELINES  # naive models

MODELS = {}
for name in BASELINES:
    MODELS[name] = BASELINES[name]


def model_for(series_id):
    """Return (model name, model function) chosen for one series."""
    name = config.POINT_MODEL_OVERRIDES.get(series_id, config.POINT_MODEL_DEFAULT)
    if name not in MODELS:
        raise KeyError(f"Model '{name}' for {series_id} is not in the registry")
    return name, MODELS[name]
