"""Shared daily OHLCV, activity, returns, range and liquidity histories."""
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.hist_concepts import HistConcepts
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


DAILY_COLUMNS = [
    "adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close", "adjusted_pre_close",
    "adjusted_vwap", "volume", "amount", "turnover_rate_f", "log_return", "log_open_return",
    "log_high_return", "log_low_return", "log_vwap_return", "log_open_to_close", "relative_range",
    "relative_true_range", "daily_amihud", "squared_return",
]
_PRICE_FIELDS = ["open", "high", "low", "close", "pre_close"]


def _daily_values(frame):
    values = frame[[*_PRICE_FIELDS, "vol", "amount", "adj_factor", "turnover_rate_f"]].to_numpy(
        dtype=np.float64, na_value=np.nan,
    )
    opening, high, low, close, previous, volume, amount, adjustment, turnover = values.T
    valid_price = np.isfinite(values[:, :5]).all(axis=1) & (values[:, :5] > 0).all(axis=1)
    valid_price &= np.isfinite(adjustment) & (adjustment > 0)
    valid_volume = np.isfinite(volume) & (volume >= 0)
    valid_amount = np.isfinite(amount) & (amount >= 0)
    valid_turnover = np.isfinite(turnover) & (turnover >= 0)
    vwap = np.divide(amount * 10, volume, out=np.full(len(frame), np.nan),
                     where=valid_volume & (volume > 0) & valid_amount)
    vwap[valid_volume & (volume == 0) & valid_amount] = 0
    output = np.full((len(frame), len(DAILY_COLUMNS)), np.nan, dtype=np.float64)
    output[valid_price, :5] = values[valid_price, :5] * adjustment[valid_price, None]
    output[valid_price, 5] = vwap[valid_price] * adjustment[valid_price]
    output[valid_volume, 6] = volume[valid_volume] * 100
    output[valid_amount, 7] = amount[valid_amount] * 1000
    output[valid_turnover, 8] = turnover[valid_turnover]
    v = valid_price
    output[v, 9:13] = np.log(values[v][:, [3, 0, 1, 2]] / previous[v, None])
    positive_vwap = v & (vwap > 0)
    output[positive_vwap, 13] = np.log(vwap[positive_vwap] / previous[positive_vwap])
    output[v, 14] = np.log(close[v] / opening[v])
    output[v, 15] = (high[v] - low[v]) / previous[v]
    output[v, 16] = (np.maximum(high[v], previous[v]) - np.minimum(low[v], previous[v])) / previous[v]
    simple_return = close[v] / previous[v] - 1
    output[v, 17] = np.divide(np.abs(simple_return), amount[v] * 1000, out=np.full(v.sum(), np.nan),
                              where=valid_amount[v] & (amount[v] > 0))
    output[v, 18] = np.square(simple_return)
    return output


class DiversifyHistory(DailyTensorSequence):
    def __init__(self, config):
        self.config = config
        params = config.features.params
        if config.features.columns != DAILY_COLUMNS:
            raise ValueError("Diversify requires the configured daily price and volume fields")
        super().__init__(config.features.root, DAILY_COLUMNS, (len(DAILY_COLUMNS),),
                         length=int(params["sequence_length"]))
        self.daily_root = self.root.parent
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.day_key = (self.root, config.data_root, config.universe.id, repr(config.filters))
        self.history_start = int(params["history_start_date"])
        self.fill_value = config.preprocess.feature_fill_value
        self.history_transform = params.get("history_transform", "mad5_zscore")
        if self.history_transform not in {"mad5_zscore", "zscore_clip3"}:
            raise ValueError(f"unknown daily input transform: {self.history_transform}")

    def window_dates(self, date):
        window = super().window_dates(date)
        return window if window and window[0] >= self.history_start else []

    def forward_view(self, length):
        """A training-only alignment ending at t+length, using the same normalized daily arrays."""
        view = DiversifyHistory(self.config)
        view.length = length
        view.set_calendar_dates(self.dates)
        view.share_days(self)
        return view

    def labeled_windows(self, sections):
        """Materialize the narrow 19-channel tensors once, excluding stocks without labels."""
        return {date: (self.get(date, rows.loc[keep, "ts_code"]), target)
                for date, (rows, keep, target) in sections.items()}

    def _load_day(self, date):
        key = ("daily_price_volume_normalized", self.day_key, date, self.history_transform, self.fill_value)
        return shared_prediction_day(key, lambda: self._normalize_day(date))

    def _normalize_day(self, date):
        key = ("daily_price_volume_raw", self.day_key, date)
        index, values = shared_prediction_day(key, lambda: self._read_day(date))
        normalized = zscore_observed(values, mad5=self.history_transform == "mad5_zscore", fill_value=self.fill_value)
        if self.history_transform == "zscore_clip3":
            np.clip(normalized, -3, 3, out=normalized)
        return pd.DataFrame(np.ascontiguousarray(normalized), columns=self.columns, index=index, copy=False)

    def _read_basic(self, date):
        return read_keyed_daily(self.daily_root / "basic", date, ["turnover_rate_f"]).set_index("ts_code")

    def _read_day(self, date):
        with transient_parquet_tables():
            market = read_keyed_daily(self.root, date, [*_PRICE_FIELDS, "vol", "amount"])
            basic = self._read_basic(date)
            adjusted = read_keyed_daily(self.daily_root / "adj_factor", date, ["adj_factor"])
            filters = self.early_filters if date < 20160101 else self.filters
            market = filters.apply(self.universe.filter(market, date), date).set_index("ts_code")
        market["turnover_rate_f"] = basic["turnover_rate_f"].reindex(market.index)
        market["adj_factor"] = adjusted.set_index("ts_code")["adj_factor"].reindex(market.index)
        return market.index, _daily_values(market)


class DiversifySequenceProvider(DailySequenceProvider):
    def __init__(self, config, *, history=None):
        super().__init__(history if history is not None else DiversifyHistory(config))
        self.binary_concepts = config.features.params.get("binary_concepts", False)
        if self.binary_concepts:
            self.sequence.concepts = HistConcepts(config.data_root / "derived" / "stock" / "hist_concepts")

    def dataset_identity(self):
        identity = {"diversify_inputs": "daily_adjusted_price_volume_v1", "daily_columns": DAILY_COLUMNS,
                    "normalization": f"date_{self.sequence.history_transform}_observed_then_fill"}
        if self.binary_concepts:
            identity.update(concepts=self.sequence.concepts.identity(), incidence="binary")
        return identity
