"""Daily adjusted OHLCVA with each stock's window ending at one."""
from __future__ import annotations

import numpy as np
import pandas as pd

from yq_ml_alpha.features.bar_panel import BarTensorWindow
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.rawbar_sequence import AdjustedRawBarHistory, RAWBAR_AMOUNT_COLUMNS


class LastValueDailyBarProvider(DailySequenceProvider):
    filter_history_st = False

    def __init__(self, config):
        super().__init__(AdjustedRawBarHistory(config, columns=RAWBAR_AMOUNT_COLUMNS, filter_history=False))
        self.lookback_sessions = self.sequence.length

    def required_history_dates(self, dates):
        return list(dates)[-self.lookback_sessions:]

    def prefetch_target_sessions(self, dates):
        return self.sequence.prefetch_targets(dates)

    def dataset_identity(self):
        return {"daily_bar_columns": self.feature_columns, "normalization": "each_channel_divided_by_last",
                "history_sessions": self.lookback_sessions}

    def empty_tensor_window(self):
        columns = {"bar": self.feature_columns}
        values = np.empty((0, self.lookback_sessions, len(self.feature_columns)), dtype=np.float32)
        return BarTensorWindow(pd.DataFrame(columns=["trade_date", "ts_code"]), {"bar": values}, columns)

    def load_window_tensor(self, trade_date, history_dates, *, exclude_bj=False,
                           st_symbols_by_date=None, progress=None):
        symbols = pd.Index(self.sequence.symbols(trade_date))
        if symbols.empty:
            return self.empty_tensor_window()
        if exclude_bj:
            symbols = symbols[~symbols.str.endswith(".BJ")]
        if symbols.empty:
            return self.empty_tensor_window()
        values = self.sequence.get(trade_date, symbols)
        denominator = values[:, -1].copy()
        keep = (denominator > 0).all(axis=1)
        if not keep.all():
            values, denominator, symbols = values[keep], denominator[keep], symbols[keep]
        values /= denominator[:, None]
        frame = pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})
        return BarTensorWindow(frame, {"bar": values}, {"bar": self.feature_columns})
