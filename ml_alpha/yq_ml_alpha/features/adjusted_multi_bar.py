"""Shared daily and intraday bar windows with a common adjusted price anchor."""
from __future__ import annotations

from contextlib import closing, contextmanager

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import (
    BAR_FEATURES,
    DAILY_REQUIRED_COLUMNS,
    MultiBarPanelProvider,
    _derived_minute_session_to_wide,
    _prefix_columns,
    _session_column,
)
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


PRICE_COLUMNS = ["open", "high", "low", "close", "vwap"]
ADJUSTED_BAR_COLUMNS = [*BAR_FEATURES, "amount"]


class AdjustedMultiBarProvider(MultiBarPanelProvider):
    """Read each source session once and prepare aligned float32 tensors before training."""

    def __init__(self, params):
        super().__init__(params)
        panels = dict(self.panels)
        if set(panels) != {"daily", "minute"}:
            raise ValueError("adjusted multi-bar features require daily and minute panels")
        self.daily, self.minute = panels["daily"], panels["minute"]
        if (not self.strict or not self.daily._single_daily_bar or not self.minute._prepared_minute
                or self.daily.lookback_sessions != self.minute.lookback_sessions
                or any(not panel.strict or panel.time_series_scale != "none"
                       or panel.output_features != ADJUSTED_BAR_COLUMNS for panel in panels.values())):
            raise ValueError("adjusted panels require matching full windows of daily and derived intraday OHLCVA")
        self.adj_root = self.daily.root.parent / "adj_factor"

    def _read_session_pair(self, date):
        with transient_parquet_tables():
            adjustment = read_keyed_daily(self.adj_root, date, ["adj_factor"])
            factor = adjustment.set_index("ts_code")["adj_factor"].astype("float64")
            factor = factor.where(np.isfinite(factor) & (factor > 0))
            daily = read_keyed_daily(self.daily.root, date, DAILY_REQUIRED_COLUMNS)
            minute = self.minute._read_prepared_minute_bars(date)

        # Daily source volume is in lots and amount in thousands of yuan.
        daily = daily.rename(columns={"vol": "volume"})
        daily["vwap"] = daily["amount"] * 10.0 / daily["volume"].where(daily["volume"] > 0)
        for frame in (daily, minute):
            empty_trade = frame["volume"].eq(0) & frame["amount"].eq(0)
            frame.loc[empty_trade & frame["vwap"].isna(), "vwap"] = 0.0
            scales = frame["ts_code"].map(factor)
            frame[PRICE_COLUMNS] = frame[PRICE_COLUMNS].mul(scales, axis=0)
            activity = frame[["volume", "amount"]]
            frame[["volume", "amount"]] = activity.where(activity >= 0)

        daily = daily[["ts_code", *ADJUSTED_BAR_COLUMNS]].rename(
            columns={column: _session_column(column, 0) for column in ADJUSTED_BAR_COLUMNS},
        )
        minute = _derived_minute_session_to_wide(
            minute, self.minute.steps_per_session, strict=True, features=ADJUSTED_BAR_COLUMNS,
        )
        return daily, minute

    @contextmanager
    def prefetch_sessions(self, dates):
        missing = [date for date in dates if date not in self.daily._session_cache]
        with closing(artifact_io.ordered_io_map(self._read_session_pair, missing, root=self.daily.root)) as reads:
            for date, (daily, minute) in zip(missing, reads):
                self.daily._cache_put(date, daily)
                self.minute._cache_put(date, minute)
        yield

    def load_window_tensor(self, trade_date, history_dates, **kwargs):
        history = history_dates[-self.lookback_sessions:]
        if len(history) != self.lookback_sessions:
            return self.empty_tensor_window(trade_date)
        with self.prefetch_sessions(history):
            window = super().load_window_tensor(trade_date, history, **kwargs)
        # The arrays returned by the two panels are private to this target date.
        anchor = window.tensors["daily"][:, -1, PRICE_COLUMNS.index("close")].copy()
        valid = np.isfinite(anchor) & (anchor > 0)
        if not valid.all():
            window.frame = window.frame.loc[valid].reset_index(drop=True)
            window.tensors = {name: values[valid] for name, values in window.tensors.items()}
            window.skipped_nonfinite += int((~valid).sum())
            anchor = anchor[valid]
        for values in window.tensors.values():
            values[:, :, :len(PRICE_COLUMNS)] /= anchor[:, None, None]
            activity = values[:, :, len(PRICE_COLUMNS):]
            mean = activity.mean(axis=1, keepdims=True, dtype="float64")
            # Nonnegative activity with a zero mean is already zero throughout.
            np.divide(activity, mean, out=activity, where=mean > 0)
            np.log1p(activity, out=activity)
        return window

    def load_window(self, trade_date, history_dates, **kwargs):
        window = self.load_window_tensor(trade_date, history_dates, **kwargs)
        if window.frame.empty:
            return self.empty_frame(trade_date)
        panels = [pd.DataFrame(window.tensors[name].reshape(len(window.frame), -1),
                               columns=_prefix_columns(name, panel.feature_columns))
                  for name, panel in self.panels]
        return pd.concat([window.frame, *panels], axis=1)
