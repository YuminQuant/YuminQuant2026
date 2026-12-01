"""Market windows and point-in-time SIZE groups for full-date sequence models."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_daily, read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.ai_hi_style import BarraStyleSource
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.market_bars import derived_minute_free_float_turnover
from yq_ml_alpha.features.neutralization import industry_size_residual
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


PRICE_COLUMNS = ["open", "high", "low", "close"]
DAILY_COLUMNS = [*PRICE_COLUMNS, "vwap", "volume"]
HALF_HOUR_COLUMNS = [*PRICE_COLUMNS, "turnover_rate_f"]
HALF_HOUR_BARS = 8


class SizeGroupedMarketHistory(DailyTensorSequence):
    def __init__(self, config):
        features = config.features
        self.frequency = features.params["frequency"]
        if self.frequency == "daily":
            names, steps = DAILY_COLUMNS, 1
        elif self.frequency == "30m":
            names, steps = HALF_HOUR_COLUMNS, HALF_HOUR_BARS
        else:
            raise ValueError("size-grouped sequences require daily or 30m bars")
        if features.columns != names:
            raise ValueError(f"size-grouped {self.frequency} inputs require the columns {names}")
        self.mad_scale = float(features.params["mad_scale"])
        self.history_start = int(features.params.get("history_start_date", 0))
        if not np.isfinite(self.mad_scale) or self.mad_scale <= 0:
            raise ValueError("size-grouped input mad_scale must be positive and finite")
        self.names = list(names)
        self.steps = steps
        self.sequence_length = config.model.params["sequence_length"]
        if self.sequence_length % steps:
            raise ValueError("sequence length must be a whole number of market sessions")
        storage_names = names if steps == 1 else [f"{name}_{bar}" for bar in range(steps) for name in names]
        super().__init__(features.root, storage_names, (steps, len(names)),
                         length=self.sequence_length // steps)
        self.daily_root = config.data_root / "chn_stock_data" / "daily"
        self.style = BarraStyleSource(config.data_root / "barra" / "stock" / "daily" / "CNE6", ["SIZE"])
        self.membership_path = config.data_root / "index_data" / "member_sw" / "sw_members.parquet"
        self.membership = None
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.groups = config.model.params["size_groups"]

    def set_calendar_dates(self, dates):
        super().set_calendar_dates([date for date in dates if date >= self.history_start])

    def window_dates(self, date):
        return super().window_dates(date) if date in self.positions else []

    @contextmanager
    def prefetch_targets(self, dates):
        targets = [date for date in dates if self.window_dates(date)]
        with super().prefetch_targets(targets), self.style.prefetch(targets):
            yield

    def _load_day(self, date):
        key = "size_grouped_market", self.root, self.daily_root, self.frequency, self.mad_scale, date

        def load():
            with transient_parquet_tables():
                return self._read_day(date)

        return shared_prediction_day(key, load)

    def _read_day(self, date):
        if self.frequency == "daily":
            frame = read_keyed_daily(self.root, date, [*PRICE_COLUMNS, "vol", "amount"]).set_index("ts_code")
            volume = frame.vol.to_numpy(dtype=np.float64)
            amount = frame.amount.to_numpy(dtype=np.float64)
            average = np.divide(amount * 10, volume, where=(volume > 0) & (amount > 0),
                                out=np.full(len(frame), np.nan))
            prices = frame[PRICE_COLUMNS].to_numpy(dtype=np.float64)
            values = np.column_stack((prices, average, volume))[:, None, :]
            stocks = frame.index
        else:
            columns = ["bar_index", "minute_count", *PRICE_COLUMNS, "volume"]
            frame = read_daily(self.root, date, columns, required=["trade_date", "ts_code", *columns])
            if not frame.trade_date.eq(date).all() or frame[["ts_code", "bar_index"]].isna().any().any():
                raise ValueError(f"invalid half-hour bar keys for {date}")
            if frame.duplicated(["ts_code", "bar_index"]).any():
                raise ValueError(f"duplicate half-hour bar keys for {date}")
            frame = frame.loc[frame.minute_count.eq(30) & frame.bar_index.isin(range(self.steps))]
            counts = frame.groupby("ts_code", sort=False).size()
            frame = frame.loc[frame.ts_code.isin(counts.index[counts.eq(self.steps)])]
            frame = frame.sort_values(["ts_code", "bar_index"])
            stocks = pd.Index(frame.ts_code.drop_duplicates(), name="ts_code")
            basic = read_keyed_daily(self.daily_root / "basic", date, ["free_share"])
            turnover = derived_minute_free_float_turnover(frame, basic).to_numpy(dtype=np.float64)
            values = np.column_stack((frame[PRICE_COLUMNS].to_numpy(dtype=np.float64), turnover))
            values = values.reshape(len(stocks), self.steps, len(self.names))
        adjustment = read_keyed_daily(self.daily_root / "adj_factor", date, ["adj_factor"]).set_index("ts_code")
        factor = adjustment.adj_factor.reindex(stocks).to_numpy(dtype=np.float64)
        prices = 5 if self.frequency == "daily" else 4
        values[:, :, :prices] = np.where((values[:, :, :prices] > 0) & (factor[:, None, None] > 0),
                                        values[:, :, :prices] * factor[:, None, None], np.nan)
        values[:, :, prices:] = np.where(values[:, :, prices:] >= 0, values[:, :, prices:], np.nan)
        keep = np.isfinite(values[:, -1, 3])
        if self.frequency == "daily":
            keep &= np.isfinite(values[:, -1, 5]) & (values[:, -1, 5] > 0)
        output = values[keep].reshape(-1, len(self.columns))
        finite = np.isfinite(output)
        present = finite.any(axis=0)
        if present.any():
            observed = np.where(finite[:, present], output[:, present], np.nan)
            median = np.nanmedian(observed, axis=0)
            mad = np.nanmedian(np.abs(observed - median), axis=0)
            spread = self.mad_scale * mad
            output[:, present] = np.clip(observed, median - spread, median + spread)
        return pd.DataFrame(output.astype(np.float32), index=stocks[keep],
                            columns=self.columns, copy=False)

    def eligible(self, date):
        if not self.window_dates(date):
            return []
        size = self.style.day(date).SIZE
        symbols = self.symbols(date)
        if not symbols:
            return []
        frame = pd.DataFrame({"ts_code": symbols})
        filters = self.filters if date >= 20160101 else self.early_filters
        frame = filters.apply(self.universe.filter(frame, date), date)
        keep = np.isfinite(size.reindex(frame.ts_code).to_numpy(dtype=np.float64))
        return frame.ts_code[keep].tolist()

    def inputs(self, date, symbols):
        values = self.get(date, symbols).reshape(len(symbols), self.sequence_length, len(self.names))
        prices = 5 if self.frequency == "daily" else 4
        close = values[:, -1:, 3:4].copy()
        values[:, :, :prices] /= np.where(close > 0, close, np.nan)
        if self.frequency == "daily":
            volume = values[:, -1:, 5].copy()
            values[:, :, 5] /= np.where(volume > 0, volume, np.nan)
        size = self.style.day(date).SIZE.reindex(symbols).to_numpy(dtype=np.float64)
        order = np.argsort(size, kind="stable")
        group_ids = np.empty(len(symbols), dtype=np.int64)
        # Same-sized adjacent groups, with earlier groups receiving one extra stock.
        active_groups = min(self.groups, len(symbols))
        group_sizes = np.full(active_groups, len(symbols) // active_groups, dtype=np.int64)
        group_sizes[:len(symbols) % active_groups] += 1
        group_ids[order] = np.repeat(np.arange(active_groups), group_sizes)
        counts = np.ones(self.groups, dtype=np.float32)
        counts[:active_groups] = group_sizes
        return values, size, group_ids, counts

    def neutralized_target(self, labels, size, symbols, date):
        if self.membership is None:
            columns = ["ts_code", "l1_code", "in_date", "out_date"]
            members = artifact_io.read_projected_frame(self.membership_path, columns, required=columns)
            codes = sorted(members.l1_code.dropna().astype(str).unique())
            label_columns = members.assign(l1_code=members.l1_code.astype("string"))
            self.membership = IndustryMembership(label_columns, codes)
        industries = self.membership.indices(symbols, date)
        return industry_size_residual(labels, size, industries)

    def close(self):
        super().close()
        self.style.close()
        self.membership = None


class SizeGroupedSequenceProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(SizeGroupedMarketHistory(config))
        self.feature_columns = self.sequence.names

    def load(self, trade_date):
        symbols = self.sequence.eligible(trade_date)
        return pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})

    def dataset_identity(self):
        return {
            "kind": "adjusted_size_grouped_market_v1",
            "frequency": self.sequence.frequency,
            "sessions": self.sequence.length,
            "size_groups": self.sequence.groups,
            "history_start_date": self.sequence.history_start,
            "market_preprocess": "same_session_mad_then_window_anchor_and_train_only_zscore",
            "mad_scale": self.sequence.mad_scale,
            "market_missing": "zero_after_zscore",
            "labels": "sw_level_one_and_cne6_size_residual",
        }
