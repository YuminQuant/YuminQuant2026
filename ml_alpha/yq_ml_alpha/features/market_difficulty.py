"""Point-in-time market-state selection for the Guangfa daily AGRU."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.features.rawbar import RawBarProvider
from yq_ml_alpha.features.regime_sampling import RegimeSplit, plan_regime_split
from yq_ml_alpha.output import artifact_io


STATES = ("easy", "difficult")


@dataclass(frozen=True)
class MarketDifficultyPlan:
    split: RegimeSplit
    threshold: float
    threshold_count: int


def market_regimes(data_root, train_dates, valid_dates, *, stride):
    calendar = np.asarray(TradingCalendar.load(data_root).dates)
    grid = train_dates[::stride]
    start, end = np.searchsorted(calendar, [grid[0], grid[-1]])
    if not start:
        raise ValueError("market difficulty requires a prior trading session")
    dates = np.asarray([*train_dates, *valid_dates], dtype=np.int64)
    positions = np.searchsorted(calendar, dates)
    if (positions >= len(calendar)).any() or not np.array_equal(calendar[positions], dates):
        raise ValueError("market difficulty needs trading calendar dates")
    threshold_dates = calendar[start - 1:end]
    previous = calendar[positions - 1]
    needed = np.union1d(threshold_dates, previous)
    root = data_root / "derived" / "stock" / "market_difficulty" / "v1"
    frames = [artifact_io.read_projected_frame(
        root / f"{year}.parquet", ["trade_date", "difficulty"], required=["trade_date", "difficulty"]
    ).set_index("trade_date", verify_integrity=True)["difficulty"] for year in np.unique(needed // 10000)]
    daily = pd.concat(frames, verify_integrity=True).reindex(needed)
    values = daily.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all():
        missing = needed[~np.isfinite(values)]
        raise ValueError(f"missing market difficulty on {len(missing)} required sessions: {missing[:8].tolist()}")
    threshold = float(daily.loc[threshold_dates].median())
    difficult = daily.loc[previous].to_numpy() > threshold
    return dict(zip(dates, difficult)), threshold, len(threshold_dates)


def market_difficulty_plan(data_root, train, valid, params):
    states, level, observations = market_regimes(data_root, train, valid, stride=params["sample_stride"])
    return MarketDifficultyPlan(plan_regime_split(train, valid, states, params, STATES), level, observations)


class MarketDifficultyProvider(RawBarProvider):
    def __init__(self, config):
        super().__init__(config.features.root, config.features.columns, config.features.params)
        self.data_root = config.data_root
        self.model_params = config.model.params
        self.training_plan = None

    def select_training_dates(self, window):
        self.training_plan = market_difficulty_plan(
            self.data_root, window.train_dates, window.valid_dates, self.model_params,
        )
        return self.training_plan.split.load_dates()
