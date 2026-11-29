"""Daily price and volume features for DFQ-Diversify."""
from contextlib import nullcontext

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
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
        params = config.features.params
        if config.features.columns != DAILY_COLUMNS:
            raise ValueError("Diversify requires the configured daily price and volume fields")
        super().__init__(config.features.root, DAILY_COLUMNS, (len(DAILY_COLUMNS),),
                         length=int(params["sequence_length"]))
        self.daily_root = self.root.parent
        self.filters = TradeFilters(config.filters, config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.history_start = int(params["history_start_date"])
        self.fill_value = config.preprocess.feature_fill_value

    def window_dates(self, date):
        window = super().window_dates(date)
        return window if window and window[0] >= self.history_start else []

    def prefetch_targets(self, dates):
        if artifact_io.backend(self.root) is None or list(dates) != sorted(dates):
            return nullcontext()
        return self.prefetch_sources(sorted({day for date in dates for day in self.window_dates(date)}))

    def _load_day(self, date):
        with transient_parquet_tables():
            market = read_keyed_daily(self.root, date, [*_PRICE_FIELDS, "vol", "amount"])
            basic = read_keyed_daily(self.daily_root / "basic", date, ["turnover_rate_f"])
            adjusted = read_keyed_daily(self.daily_root / "adj_factor", date, ["adj_factor"])
            market = self.filters.apply(self.universe.filter(market, date), date).set_index("ts_code")
        market["turnover_rate_f"] = basic.set_index("ts_code")["turnover_rate_f"].reindex(market.index)
        market["adj_factor"] = adjusted.set_index("ts_code")["adj_factor"].reindex(market.index)
        values = _daily_values(market)
        normalized = zscore_observed(values, mad5=True, fill_value=self.fill_value)
        return pd.DataFrame(normalized, columns=self.columns, index=market.index, copy=False)


class DiversifySequenceProvider(DailySequenceProvider):
    def __init__(self, config, *, history=None):
        super().__init__(history if history is not None else DiversifyHistory(config))

    def dataset_identity(self):
        return {"diversify_inputs": "daily_adjusted_price_volume_v1", "daily_columns": DAILY_COLUMNS,
                "normalization": "date_mad5_zscore_observed_then_fill"}
