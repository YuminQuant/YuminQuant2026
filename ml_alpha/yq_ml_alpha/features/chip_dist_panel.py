"""Versioned daily chip statistics, aligned once into 20-session tensors."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import BarTensorWindow, _feature_columns
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


CHIP_DIST_COLUMNS = [
    f"{measure}_{domain}_{stat}"
    for measure in ("volume", "volume_per_active_minute")
    for domain in ("all", "profit", "loss")
    for stat in ("mean", "std", "skew", "kurt", "entropy")
]
VERSION = 1


class _ChipDistHistory(DailyTensorSequence):
    time_major_batch = True
    cache_window_alignment = False

    def _load_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, ["definition_version", *self.columns])
        if not frame.definition_version.eq(VERSION).fillna(False).all():
            raise ValueError(f"invalid chip distribution definition on {date}: {self.root}")
        values = frame[self.columns].to_numpy(dtype=np.float32, na_value=np.nan)
        return pd.DataFrame(zscore_observed(values), index=pd.Index(frame.ts_code, name="ts_code"),
                            columns=self.columns, copy=False)


class ChipDistPanelProvider(FeatureProvider):
    def __init__(self, config):
        features = config.features
        self.root = Path(features.root)
        self.lookback_sessions = int(features.params["lookback_sessions"])
        if features.columns != CHIP_DIST_COLUMNS or self.lookback_sessions != 20:
            raise ValueError("chip distribution TCN requires 20 sessions of 30 chip statistics")
        self.output_features = CHIP_DIST_COLUMNS
        self.total_steps = self.lookback_sessions
        self.feature_columns = _feature_columns(self.output_features, self.total_steps)
        self.sequence = _ChipDistHistory(self.root, self.output_features, (len(self.output_features),),
                                         length=self.lookback_sessions)

    def load(self, trade_date):
        raise NotImplementedError("chip distribution TCN requires calendar-aware tensors")

    def set_calendar_dates(self, dates):
        self.sequence.set_calendar_dates(dates)

    def prefetch_sessions(self, dates):
        return self.sequence.prefetch_sources(dates)

    def cache_policy_summary(self):
        return "mode=memory_only chip_dist_window=20"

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
            excluded = set().union(*(st_symbols_by_date.get(day, ()) for day in dates))
            symbols = symbols[~symbols.isin(excluded)]
        values = self.sequence.get(trade_date, symbols)
        frame = pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})
        return BarTensorWindow(frame, {tensor_key: values}, {tensor_key: self.feature_columns})
