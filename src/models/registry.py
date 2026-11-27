"""Models run by the backtest and the forecast table, by name. Add new models here.

A model may return None when it does not apply (e.g. pass_through on a series
without a market driver): no forecast row is written for it.
"""

from src.backtest.baselines import BASELINES  # naive baselines
from src.models import foundation  # pretrained foundation model
from src.models import gradient_boosting  # LightGBM global quantile model
from src.models import market  # market-price models
from src.models import regimes  # volatility regimes and mean reversion
from src.models import regression  # momentum and pass-through regressions
from src.models.context import univariate  # adapter for own-history models

MODELS = {}
for name in BASELINES:
    MODELS[name] = univariate(BASELINES[name])
MODELS["momentum"] = regression.momentum
MODELS["pass_through"] = regression.pass_through
MODELS["random_walk_long"] = market.random_walk_long
MODELS["lme_forward"] = market.lme_forward
MODELS["chronos_bolt"] = foundation.chronos_bolt
MODELS["lightgbm"] = gradient_boosting.lightgbm_global
MODELS["lightgbm_macro"] = gradient_boosting.lightgbm_macro
MODELS["lightgbm_month_end"] = gradient_boosting.lightgbm_month_end  # ML on top of the month-end start
MODELS["rw_vol_regime"] = regimes.rw_vol_regime
MODELS["moving_mean"] = regimes.moving_mean
MODELS["pass_through_energy"] = regression.pass_through_energy
MODELS["rw_month_end"] = market.rw_month_end  # timing of information: start from where the month ended
MODELS["pass_through_plus"] = regression.pass_through_plus
MODELS["pass_through_plus_long"] = regression.pass_through_plus_long  # trained on the long public history
MODELS["stainless_nowcast"] = regression.stainless_nowcast


def save_caches():
    """Save what models cache on disk (Chronos forecasts). Call at the end of a run."""
    foundation.save_cache()
