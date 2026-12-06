"""Shared as-of minute sessions for the two GSZQ fingerprint models."""
from __future__ import annotations

from collections import deque
from contextlib import closing
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa

from yq_ml_alpha.data.daily_tensor_sequence import (
    DailyTensorSequence, shared_prediction_day,
)
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path, read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


MINUTES = 237
DAILY_COLUMNS = ("open", "high", "low", "close", "vol", "amount")
PRICE_INPUTS = (1, 2, 3)
BEHAVIOR_INPUTS = (0, 1, 2, 3)
DAILY_WINDOW = 20
BASELINE = 20
PUREALPHA_MINUTE_CHANNELS = 9
DEFAULT_MIN_TRADED_SESSIONS = 5


def _minute_slot(timestamp):
    value = str(timestamp).rsplit(" ", 1)[-1]
    clock = int(value[:2]) * 60 + int(value[3:5])
    if 571 <= clock <= 690:
        return clock - 571
    if 781 <= clock <= 897:
        return 120 + clock - 781
    return -1


def _read_minutes(root, date):
    columns = ["ts_code", "trade_time", *DAILY_COLUMNS]
    path = daily_path(root, date)
    with transient_parquet_tables():
        frame = artifact_io.read_projected_frame(path, columns, required=columns)
    timestamps, unique_times = pd.factorize(frame.trade_time)
    if (timestamps < 0).any() or frame.ts_code.isna().any():
        raise ValueError(f"invalid GSZQ minute keys: {path}")
    slots = np.asarray([_minute_slot(value) for value in unique_times], dtype=np.intp)[timestamps]
    mask = slots >= 0
    ids, symbols = pd.factorize(frame.ts_code[mask], sort=True)
    slots = slots[mask]
    if (np.bincount(ids * MINUTES + slots) > 1).any():
        raise ValueError(f"duplicate GSZQ minute keys: {path}")
    bars = np.full((len(symbols), MINUTES, len(DAILY_COLUMNS)), np.nan, dtype=np.float32)
    bars[ids, slots] = frame.loc[mask, list(DAILY_COLUMNS)].to_numpy(dtype=np.float32)
    return pd.Index(symbols), bars


def _safe_ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=np.isfinite(y) & (y > 0))


def _future_sum(values, length):
    """Future observed bars within the same trading session."""
    result = np.full_like(values, np.nan)
    for begin, end in ((0, 120), (120, MINUTES)):
        segment = values[:, begin:end]
        finite = np.isfinite(segment)
        sums = np.pad(np.cumsum(np.where(finite, segment, 0), axis=1, dtype=np.float64), ((0, 0), (1, 0)))
        counts = np.pad(np.cumsum(finite, axis=1), ((0, 0), (1, 0)))
        total = sums[:, length + 1:] - sums[:, 1:-length]
        valid = counts[:, length + 1:] - counts[:, 1:-length] == length
        result[:, begin:end - length] = np.where(valid, total, np.nan)
    return result


def _volatility(close):
    returns = np.full_like(close, np.nan)
    for start, end in ((0, 120), (120, MINUTES)):
        returns[:, start + 1:end] = np.log(close[:, start + 1:end] / close[:, start:end - 1])
    return _future_sum(returns ** 2, 30)


@dataclass
class MinuteBlock:
    symbols: pd.Index
    shape: tuple
    values: object
    observed: np.ndarray
    targets: tuple = ()

    def array(self):
        if isinstance(self.values, np.ndarray):
            return self.values
        data = pa.decompress(self.values, decompressed_size=int(np.prod(self.shape)) * 4, codec="lz4")
        return np.frombuffer(data, dtype=np.float32).reshape(self.shape)


class _ActivityHistory:
    """Update per-stock baselines once per session, in chronological order."""
    def __init__(self, min_traded_sessions=None):
        self.min_traded_sessions = min_traded_sessions
        slots = MINUTES if min_traded_sessions is not None else 1
        self.ids = {}
        self.total = np.zeros((0, slots, 2), dtype=np.float64)
        self.count = np.zeros((0, slots, 2), dtype=np.int16)
        self.traded = np.zeros((0, slots), dtype=np.uint8) if min_traded_sessions is not None else None
        self.recent = deque()
        self.through = None

    def reset(self):
        self.total.fill(0)
        self.count.fill(0)
        if self.traded is not None:
            self.traded.fill(0)
        self.recent.clear()

    def assign(self, symbols):
        indices = np.fromiter(
            (self.ids.setdefault(code, len(self.ids)) for code in symbols),
            dtype=np.intp, count=len(symbols),
        )
        if len(self.ids) > len(self.total):
            padding = max(len(self.ids) - len(self.total), len(self.total))
            pad = ((0, padding), (0, 0), (0, 0))
            self.total = np.pad(self.total, pad)
            self.count = np.pad(self.count, pad)
            if self.traded is not None:
                self.traded = np.pad(self.traded, pad[:2])
        return indices

    def means(self, indices):
        means = _safe_ratio(self.total[indices], self.count[indices])
        if self.traded is not None:
            means[self.traded[indices] < self.min_traded_sessions] = np.nan
        return means

    def volatility_classes(self, symbols, current):
        below = np.zeros(current.shape, dtype=np.float32)
        count = np.zeros(current.shape, dtype=np.uint8)
        for old_symbols, _, _, history in self.recent:
            pos = old_symbols.get_indexer(symbols)
            matched = pos >= 0
            values = history[pos[matched]]
            valid = np.isfinite(values)
            below[matched] += (valid & (values < current[matched])) + 0.5 * (valid & (values == current[matched]))
            count[matched] += valid
        percentile = _safe_ratio(below, count)
        classes = (percentile >= 1 / 3).astype(np.int8) + (percentile >= 2 / 3)
        return np.where(np.isfinite(current) & (count > 0), classes, -1).astype(np.int8)

    def append(self, symbols, indices, activity, volatility):
        if self.traded is None:
            observed = np.isfinite(activity)
            activity = np.where(observed.any(axis=1, keepdims=True),
                                np.nansum(activity, axis=1, keepdims=True), np.nan)
        else:
            self.traded[indices] += (activity[..., 0] > 0) & (activity[..., 1] > 0)
        valid = np.isfinite(activity)
        self.total[indices] += np.where(valid, activity, 0)
        self.count[indices] += valid
        self.recent.append((symbols, indices, activity, volatility))
        if len(self.recent) > BASELINE:
            _, old_indices, old_activity, _ = self.recent.popleft()
            valid = np.isfinite(old_activity)
            self.total[old_indices] -= np.where(valid, old_activity, 0)
            self.count[old_indices] -= valid
            if self.traded is not None:
                self.traded[old_indices] -= (old_activity[..., 0] > 0) & (old_activity[..., 1] > 0)


class FingerprintHistory(DailyTensorSequence):
    prewarm_bundle_rows = False

    def __init__(self, config, behavior):
        super().__init__(config.features.root, DAILY_COLUMNS, (len(DAILY_COLUMNS),), DAILY_WINDOW)
        self.config = config
        self.behavior = behavior
        self.min_traded_sessions = None
        if behavior:
            minimum = config.model.params.get("activity_baseline_min_traded_sessions", DEFAULT_MIN_TRADED_SESSIONS)
            if type(minimum) is not int or not 1 <= minimum <= BASELINE:
                raise ValueError(f"activity_baseline_min_traded_sessions must be an integer from 1 to {BASELINE}")
            self.min_traded_sessions = minimum
        self.minute_root = config.data_root / "chn_stock_data/minute"
        self.limit_root = self.root.parent / "limit"
        self.adj_root = self.root.parent / "adj_factor"
        self.adjustments = {}
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)

    def _load_day(self, date):
        def read():
            with transient_parquet_tables():
                frame = read_keyed_daily(self.root, date, DAILY_COLUMNS)
                adj = read_keyed_daily(self.adj_root, date, ["adj_factor"]).set_index("ts_code").adj_factor
            return frame, adj

        frame, adj = shared_prediction_day(("gszq-daily", self.root, date), read)
        filters = self.filters if date >= 20160101 else self.early_filters
        frame = filters.apply(self.universe.filter(frame, date), date).set_index("ts_code")
        values = frame[list(DAILY_COLUMNS)].to_numpy(dtype=np.float64, copy=True)
        adjustments = adj.reindex(frame.index).to_numpy(dtype=np.float64)
        values[:, :4] *= adjustments[:, None]
        keep = (np.isfinite(values).all(axis=1) & (adjustments > 0)
                & (values[:, :4] > 0).all(axis=1) & (values[:, 4:] >= 0).all(axis=1))
        self.adjustments[date] = adj
        return pd.DataFrame(values[keep].astype(np.float32), index=frame.index[keep], columns=DAILY_COLUMNS)

    def minute_sources(self, dates):
        needed = set(dates)
        starts = {self.positions[date] for date in needed}
        positions = {pos for end in starts for pos in range(max(0, end - BASELINE), end + 1)}
        return [self.dates[pos] for pos in sorted(positions)]

    def activity_history(self):
        return _ActivityHistory(self.min_traded_sessions)

    def minute_blocks(self, dates, pretrain_dates=(), *, pack=False, history=None):
        wanted, supervised = set(dates), set(pretrain_dates)
        if not wanted:
            return
        if history is None:
            history = self.activity_history()
        if history.through is not None and min(wanted) <= history.through:
            raise ValueError("GSZQ minute requests must advance chronologically within a window")
        days = [date for date in self.minute_sources(wanted)
                if history.through is None or date > history.through]
        elapsed = perf_counter()

        def load(date):
            def read():
                symbols, bars = _read_minutes(self.minute_root, date)
                limits = None
                if date in wanted:
                    with transient_parquet_tables():
                        limits = read_keyed_daily(self.limit_root, date, ["up_limit", "down_limit"]).set_index("ts_code")
                return symbols, bars, limits
            # The two branches have the same raw minute keys. Load limit data only
            # for sessions delivered to the encoder.
            return shared_prediction_day(("gszq-minute", self.minute_root, date, date in wanted), read)

        with closing(artifact_io.ordered_io_map(load, days, root=self.minute_root)) as reads:
            for i, (date, (symbols, bars, limits)) in enumerate(zip(days, reads), 1):
                if history.through is not None and self.positions[date] != self.positions[history.through] + 1:
                    history.reset()
                indices = history.assign(symbols)
                clean = (np.isfinite(bars).all(axis=2) & (bars[:, :, :4] > 0).all(axis=2)
                         & (bars[:, :, 4:] >= 0).all(axis=2))
                raw_activity = bars[:, :, 4:]
                activity_ok = clean
                if self.behavior:
                    activity_ok = clean & ~((raw_activity[..., 0] == 0) & (raw_activity[..., 1] > 0))
                activity = np.where(activity_ok[:, :, None], raw_activity, np.nan)
                volatility = _volatility(np.where(clean, bars[:, :, 3], np.nan)) if supervised and self.behavior else None
                block = None
                if date in wanted:
                    market = self.day(date)
                    pos = symbols.get_indexer(market.index)
                    pos = pos[pos >= 0]
                    observed = clean[pos]
                    adj = self.adjustments[date].reindex(symbols[pos]).to_numpy(dtype=np.float32)
                    if self.behavior:
                        prior = self.dates[self.positions[date] - 1]
                        previous = self.day(prior).close.reindex(symbols[pos]).to_numpy()
                        anchor = _safe_ratio(previous, adj)
                    else:
                        anchor = _safe_ratio(market.open.reindex(symbols[pos]).to_numpy(), adj)
                    keep = np.isfinite(anchor) & (anchor > 0) & observed.any(axis=1)
                    pos, anchor, observed = pos[keep], anchor[keep], observed[keep]
                    names = symbols[pos]
                    previous_means = history.means(indices[pos])
                    selected_bars = bars[pos]
                    selected_activity = activity[pos] if self.behavior else selected_bars[:, :, 4:]
                    values, normalized = self._features(
                        selected_bars, selected_activity, observed, anchor, previous_means, limits.reindex(names),
                    )
                    targets = ()
                    if date in supervised and self.behavior:
                        amount = normalized[:, :, 1]
                        normalized_activity = normalized.mean(axis=-1)
                        classes = history.volatility_classes(names, volatility[pos])
                        targets = (np.log1p(_future_sum(amount, 1)),
                                   np.log1p(_future_sum(normalized_activity, 10) / 10), classes)
                    storage = pa.compress(values, codec="lz4") if pack and date not in supervised and values.size else values
                    block = MinuteBlock(names, values.shape, storage, observed, targets)
                history.append(symbols, indices, activity, volatility)
                history.through = date
                if i == 1 or i % 100 == 0 or i == len(days):
                    print(f"gszq minute [{i}/{len(days)}] date={date} elapsed_s={perf_counter()-elapsed:.1f}", flush=True)
                if block is not None:
                    yield date, block

    def _features(self, bars, activity, observed, anchor, baseline, limits):
        prices = bars[:, :, list(BEHAVIOR_INPUTS if self.behavior else PRICE_INPUTS)]
        prices = prices / anchor[:, None, None] - (0 if self.behavior else 1)
        close = bars[:, :, 3]
        lo = limits.down_limit.to_numpy(dtype=np.float32)[:, None]
        hi = limits.up_limit.to_numpy(dtype=np.float32)[:, None]
        location = np.clip(_safe_ratio(close - lo, hi - lo), 0, 1)
        channels = [prices]
        if self.behavior:
            # One-minute volume is in shares, and amount is in CNY.
            vwap = _safe_ratio(bars[:, :, 5], bars[:, :, 4])
            vwap = _safe_ratio(vwap, anchor[:, None])
            channels.append(vwap[:, :, None])
            valid = (np.isfinite(baseline) & (baseline > 0)).all(axis=-1) & np.isfinite(activity).all(axis=-1)
            normalized = np.full_like(activity, np.nan)
            np.divide(activity, baseline, out=normalized, where=valid[:, :, None])
            channels.extend((location[:, :, None], np.where(valid[:, :, None], normalized, 0), (~valid)[:, :, None]))
        else:
            normalized = _safe_ratio(activity, baseline).astype(np.float32)
            channels.extend((location[:, :, None], normalized))
        values = np.concatenate(channels, axis=2, dtype=np.float32)
        values = np.where(observed[:, :, None], values, 0)
        return np.ascontiguousarray(values), normalized

    def close(self):
        self.adjustments.clear()
        super().close()


class FingerprintProvider(DailySequenceProvider):
    def __init__(self, config, behavior):
        super().__init__(FingerprintHistory(config, behavior))

    def dataset_identity(self):
        identity = {"gszq_price_fingerprint": 1, "behavior_pretraining": self.sequence.behavior,
                    "minute_slots": MINUTES, "baseline_sessions": BASELINE, "daily_window": DAILY_WINDOW}
        if self.sequence.behavior:
            identity.update(gszq_price_fingerprint=2,
                            activity_baseline_min_traded_sessions=self.sequence.min_traded_sessions)
        return identity
