"""Read and align complete one-minute sessions for the five-branch TCN."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.bar_panel import _canonical_minute_bar_labels, _feature_columns
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


MINUTE_COLUMNS = ["open", "high", "low", "close", "vol", "amount"]


class TCNMinuteHistory(DailyTensorSequence):
    prediction_day_only = True

    def __init__(self, root, sessions):
        self.minute_labels = pd.Index(_canonical_minute_bar_labels(1))
        self.bars_per_session = len(self.minute_labels)
        super().__init__(root, _feature_columns(MINUTE_COLUMNS, self.bars_per_session),
                         (self.bars_per_session, len(MINUTE_COLUMNS)), length=sessions)
        self._activity_bounds = {}

    def _load_day(self, date):
        path = daily_path(self.root, date)
        columns = ["ts_code", "trade_time", *MINUTE_COLUMNS]
        # The packed session stays in RAM, so release the source Arrow table.
        with transient_parquet_tables():
            frame = artifact_io.read_projected_frame(path, columns, required=columns)
        if frame[["ts_code", "trade_time"]].isna().any().any():
            raise ValueError(f"missing minute stock or time keys: {path}")

        time_ids, raw_times = pd.factorize(frame.trade_time, sort=False)
        minute_slots = self.minute_labels.get_indexer(pd.Index(raw_times.astype(str)).str[-8:])[time_ids]
        active = minute_slots >= 0  # excludes auction rows outside the canonical 240 bars
        symbol_ids, symbols = pd.factorize(frame.ts_code[active], sort=False)
        width = self.bars_per_session
        slots = symbol_ids * width + minute_slots[active]
        slots_per_stock = np.bincount(slots, minlength=len(symbols) * width).reshape(-1, width)
        complete = (slots_per_stock == 1).all(axis=1)

        raw = frame[MINUTE_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)[active]
        valid_rows = np.isfinite(raw).all(axis=1) & (raw[:, :4] > 0).all(axis=1) & (raw[:, 4:] >= 0).all(axis=1)
        complete[np.unique(symbol_ids[~valid_rows])] = False
        chosen = complete[symbol_ids]
        compact_ids = np.cumsum(complete, dtype=np.intp) - 1
        aligned = np.empty((int(complete.sum()), width, len(MINUTE_COLUMNS)), dtype=np.float32)
        aligned[compact_ids[symbol_ids[chosen]], minute_slots[active][chosen]] = raw[chosen]
        return pd.DataFrame(aligned.reshape(len(aligned), len(self.columns)),
                            index=pd.Index(symbols[complete], name="ts_code"), columns=self.columns, copy=False)

    def _prepare_window(self, date, symbols):
        rows = super()._prepare_window(date, symbols)
        first_day, first_rows = rows[0]
        opening_price = self.daily_values(first_day)[first_rows, 0]
        lows = []
        highs = []
        for day, positions in rows:
            if day not in self._activity_bounds:
                daily = self.daily_values(day).reshape(-1, *self.shape)
                activity = daily[..., 4:]
                self._activity_bounds[day] = activity.min(axis=1), activity.max(axis=1)
            daily_low, daily_high = self._activity_bounds[day]
            lows.append(daily_low[positions])
            highs.append(daily_high[positions])
        low = np.minimum.reduce(lows)
        spread = np.maximum.reduce(highs) - low
        return rows, opening_price, low, spread

    def get_prepared(self, window, selection):
        rows, opening_price, low, spread = window
        values = super().get_prepared(rows, selection)
        prices = values[..., :4]
        prices /= opening_price[selection, None, None, None]
        activity = values[..., 4:]
        activity -= low[selection, None, None, :]
        spread = spread[selection, None, None, :]
        np.divide(activity, spread, out=activity, where=spread > 0)
        return values

    def close(self):
        super().close()
        self._activity_bounds.clear()


class TCNMinuteSequenceProvider(DailySequenceProvider):
    def __init__(self, config):
        params = config.features.params
        if config.features.columns != MINUTE_COLUMNS or int(params["lookback_sessions"]) != 5:
            raise ValueError("minute TCN requires five sessions of open, high, low, close, vol and amount")
        super().__init__(TCNMinuteHistory(config.features.root, int(params["lookback_sessions"])))
        self.feature_columns = list(MINUTE_COLUMNS)
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)

    def load(self, trade_date):
        frame = super().load(trade_date)
        if frame.empty:
            return frame
        filters = self.filters if trade_date >= 20160101 else self.early_filters
        return filters.apply(self.universe.filter(frame, trade_date), trade_date)

    def dataset_identity(self):
        return {"kind": "tcn_minute_five_sessions", "bars": "240_regular_minutes_per_session",
                "normalization": "first_open_and_five_session_minmax", "market_price": "unadjusted"}
