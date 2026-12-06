"""Point-in-time daily and trailing-month inputs for the XNZQ GAN–GRU."""
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


COLUMNS = [
    "adjusted_pre_close", "adjusted_open", "adjusted_close", "adjusted_high", "adjusted_low",
    "volume", "amount", "return", "range", "turnover", "adjusted_vwap",
    "rolling_amount", "rolling_return", "rolling_range", "rolling_turnover",
    "rolling_max_close", "rolling_min_close", "rolling_mean_turnover",
]
_RAW = ["pre_close", "open", "close", "high", "low", "vol", "amount", "turnover", "adj_factor"]
PRICE_COLUMNS = [0, 1, 2, 3, 4, 10, 15, 16]
OTHER_COLUMNS = [index for index in range(len(COLUMNS)) if index not in PRICE_COLUMNS]
PATH_COLUMNS = [2, 5, 6]


class _DailyMarket(DailyTensorSequence):
    def __init__(self, root, turnover):
        super().__init__(root, _RAW, (len(_RAW),), length=1)
        self.turnover = turnover

    def _load_day(self, date):
        with transient_parquet_tables():
            market = read_keyed_daily(self.root, date, _RAW[:7]).set_index("ts_code")[_RAW[:7]]
            basic = read_keyed_daily(self.root.parent / "basic", date, [self.turnover]).set_index("ts_code")
            adj = read_keyed_daily(self.root.parent / "adj_factor", date, ["adj_factor"]).set_index("ts_code")
        values = market.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        factor = adj.adj_factor.reindex(market.index).to_numpy(dtype=np.float64, na_value=np.nan)
        values[:, :5] *= np.where(factor > 0, factor, np.nan)[:, None]
        values[:, :5] = np.where(values[:, :5] > 0, values[:, :5], np.nan)
        values[:, 5:] = np.where(values[:, 5:] >= 0, values[:, 5:], np.nan)
        turnover = basic[self.turnover].reindex(market.index).to_numpy(dtype=np.float64, na_value=np.nan)
        turnover = np.where(turnover >= 0, turnover, np.nan)
        return pd.DataFrame(np.column_stack((values, turnover, factor)).astype(np.float32),
                            index=market.index, columns=_RAW)


def _divide(value, denominator):
    return np.divide(value, denominator, where=denominator > 0, out=np.full_like(value, np.nan))


def _instruments(today, history):
    previous, opening, close, high, low, volume, amount, turnover = today.T
    first = history[:, 0, 0]
    vwap = _divide(amount * 10, volume) * history[:, -1, 8]
    rolling_amount = history[:, :, 6].sum(axis=1)
    rolling_turnover = history[:, :, 7].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack((
            np.log(previous), np.log(opening), np.log(close), np.log(high), np.log(low),
            np.log1p(volume), np.log1p(amount), _divide(close, previous) - 1,
            _divide(high - low, previous), turnover, np.log(vwap), np.log1p(rolling_amount),
            _divide(close, first) - 1,
            _divide(history[:, :, 3].max(axis=1) - history[:, :, 4].min(axis=1), first),
            rolling_turnover, np.log(history[:, :, 2].max(axis=1)), np.log(history[:, :, 2].min(axis=1)),
            rolling_turnover / history.shape[1],
        ))


class GanGruHistory(DailyTensorSequence):
    def __init__(self, config):
        params = config.features.params
        super().__init__(config.features.root, COLUMNS, (len(COLUMNS),),
                         length=config.model.params["sequence_length"])
        if config.features.columns != COLUMNS:
            raise ValueError("GAN–GRU requires the configured 18 instruments in order")
        self.month = int(params["month_sessions"])
        if self.month < 2:
            raise ValueError("GAN–GRU trailing-month statistics need at least two sessions")
        self.raw = _DailyMarket(self.root, params["turnover_column"])
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.eps = float(config.model.params["eps"])

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.raw.set_calendar_dates(dates)

    def _month_dates(self, date):
        position = self.positions[date]
        return self.dates[position + 1 - self.month:position + 1] if position + 1 >= self.month else []

    def window_dates(self, date):
        dates = super().window_dates(date)
        return dates if dates and self._month_dates(dates[0]) else []

    @contextmanager
    def prefetch_targets(self, dates):
        missing = sorted({day for date in dates for day in self.window_dates(date) if day not in self.cache})
        raw_dates = sorted({day for date in missing for day in self._month_dates(date)})
        for _ in self.raw._days(raw_dates):
            pass
        yield

    def _days(self, dates):
        # Rolling computations use the cached raw arrays; keep state updates on the caller.
        for date in dates:
            yield date, self.day(date)

    def _load_day(self, date):
        dates = self._month_dates(date)
        for _ in self.raw._days(dates):
            pass
        base = self.raw.cache[date][0]
        market = base.index[np.isfinite(self.raw.daily_values(date)[:, :5]).all(axis=1)]
        filters = self.early_filters if date < 20160101 else self.filters
        pool = self.universe.filter(pd.DataFrame({"ts_code": market}), date)
        symbols = pd.Index(filters.apply(pool, date).ts_code)
        history = self.raw.align_days(dates, symbols)
        values = _instruments(history[:, -1, :8], history)
        values[:, OTHER_COLUMNS] = zscore_observed(values[:, OTHER_COLUMNS], mad5=True, fill_value=np.nan)
        return pd.DataFrame(values.astype(np.float32, copy=False), index=symbols, columns=self.columns)

    def get_prepared(self, window, selection):
        values = super().get_prepared(window, selection)
        close = values[:, :, 2]
        center = close.mean(axis=1, keepdims=True)
        scale = close.std(axis=1, keepdims=True)
        scale = np.where(scale > self.eps, scale, 1.0)
        # Use one affine transform for all price levels so close differences retain the price path.
        values[:, :, PRICE_COLUMNS] = (values[:, :, PRICE_COLUMNS] - center[:, :, None]) / scale[:, :, None]
        return values

    def close(self):
        super().close()
        self.raw.close()


class GanGruDailyProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(GanGruHistory(config))

    def dataset_identity(self):
        return {"daily_columns": self.sequence.columns, "rolling_sessions": self.sequence.month,
                "turnover_column": self.sequence.raw.turnover,
                "price_normalization": "common_window_adjusted_log_close_zscore",
                "activity_normalization": "daily_cross_section_mad5_zscore",
                "missing_inputs": "observed_mask"}
