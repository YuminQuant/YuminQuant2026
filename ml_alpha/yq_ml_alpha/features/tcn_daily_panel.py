"""Unadjusted 63-session price and volume tensors for the Changjiang TCN."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import BarTensorWindow, _feature_columns
from yq_ml_alpha.features.base import FeatureProvider


TCN_COLUMNS = ["open", "high", "low", "close", "vwap", "volume", "amount"]


class _MarketHistory(DailyTensorSequence):
    time_major_batch = True
    # Expanded TCN tensors are materialized once by the shared panel loader.
    cache_window_alignment = False

    def _load_day(self, date):
        columns = ["open", "high", "low", "close", "vol", "amount"]
        frame = read_keyed_daily(self.root, date, columns)
        values = frame[columns].to_numpy(dtype=np.float32, na_value=np.nan)
        volume, amount = values[:, 4], values[:, 5]
        # Daily source units are thousand yuan / lots. An observed day with
        # no trades follows the project's zero-VWAP convention.
        vwap = np.divide(amount * 10, volume, out=np.zeros_like(volume), where=volume > 0)
        valid = (np.isfinite(values).all(axis=1) & (values[:, :4] > 0).all(axis=1)
                 & (volume >= 0) & (amount >= 0) & np.isfinite(vwap))
        # Retain the close even when other fields are invalid: the oldest
        # session contributes only the price anchor to the input window.
        output = np.column_stack((values[:, :4], vwap, volume, amount))
        output[~valid, :3] = np.nan
        close = output[:, 3]
        close[~np.isfinite(close) | (close <= 0)] = np.nan
        return pd.DataFrame(output, index=pd.Index(frame.ts_code, name="ts_code"), columns=self.columns)


class TCNDailyPanelProvider(FeatureProvider):
    def __init__(self, root, columns, params):
        if list(columns) != TCN_COLUMNS or int(params["lookback_sessions"]) != 63:
            raise ValueError("daily TCN requires 63 OHLCVWAP/volume/amount bars")
        self.root = Path(root)
        self.total_steps = int(params["lookback_sessions"])
        self.lookback_sessions = self.total_steps + 1
        self.output_features = list(columns)
        self.feature_columns = _feature_columns(columns, self.total_steps)
        self.sequence = _MarketHistory(self.root, columns, (len(columns),), length=self.lookback_sessions)

    def load(self, trade_date):
        raise NotImplementedError("daily TCN requires calendar-aware load_window_tensor")

    def set_calendar_dates(self, calendar_dates):
        self.sequence.set_calendar_dates(calendar_dates)

    def cache_policy_summary(self):
        return "mode=memory_only daily_tcn_sessions=64"

    def prefetch_sessions(self, dates):
        return self.sequence.prefetch_sources(dates)

    def required_history_dates(self, history_dates):
        return list(history_dates)[-self.lookback_sessions:]

    def empty_tensor_window(self, trade_date=None, *, tensor_key="bar"):
        return BarTensorWindow(
            pd.DataFrame(columns=["trade_date", "ts_code"]),
            {tensor_key: np.empty((0, self.total_steps, len(self.output_features)), dtype=np.float32)},
            {tensor_key: self.feature_columns},
        )

    def load_window_tensor(self, trade_date, history_dates, *, tensor_key="bar",
                           exclude_bj=False, st_symbols_by_date=None, progress=None):
        dates = self.required_history_dates(history_dates)
        if len(dates) != self.lookback_sessions or dates[-1] != trade_date:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        symbols = pd.Index(self.sequence.symbols(trade_date))
        if symbols.empty:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        if exclude_bj:
            symbols = symbols[~symbols.str.endswith(".BJ")]
        if st_symbols_by_date:
            banned = set().union(*(st_symbols_by_date.get(date, ()) for date in dates[1:]))
            symbols = symbols[~symbols.isin(banned)]

        history = self.sequence.get(trade_date, symbols)
        anchor = history[:, 0, 3]
        bars = history[:, 1:]
        keep = np.isfinite(anchor) & np.isfinite(bars).all(axis=(1, 2))
        values = bars[keep]
        values[:, :, :5] /= anchor[keep, None, None]
        activity = values[:, :, 5:]
        minimum = activity.min(axis=1, keepdims=True)
        spread = activity.max(axis=1, keepdims=True) - minimum
        activity -= minimum
        np.divide(activity, spread, out=activity, where=spread > 0)
        frame = pd.DataFrame({"trade_date": trade_date, "ts_code": symbols[keep]})
        return BarTensorWindow(frame, {tensor_key: values}, {tensor_key: self.feature_columns},
                               skipped_nonfinite=int((~keep).sum()))
