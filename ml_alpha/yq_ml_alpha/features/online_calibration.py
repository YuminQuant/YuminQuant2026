"""Causal daily stock paths, market state and settled VWAP feedback."""
from __future__ import annotations

from collections import deque
from contextlib import closing
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.online_windows import SettledOnlineCalendar
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


def _basis(styles, industry):
    """Thin orthogonal basis for residualizing many channels with autograd."""
    from scipy.linalg import qr
    _, codes = np.unique(industry, return_inverse=True)
    x = np.column_stack((np.eye(codes.max() + 1)[codes], np.nan_to_num(styles)))
    q, r, _ = qr(x, mode="economic", pivoting=True)
    return np.ascontiguousarray(q[:, np.abs(r.diagonal()) > 1e-7], dtype=np.float32)


def _spread(signal, returns):
    aligned = signal.reindex(returns.index)
    q = aligned.rank(pct=True)
    return returns[q > .7].mean() - returns[q <= .3].mean()


class MarketState:
    """Consume one close at a time. Never use the pending return to form a portfolio."""

    def __init__(self, minimum, lag):
        self.minimum = minimum
        self.closes = deque(maxlen=6)
        self.reversals = deque(maxlen=lag)
        self.daily = deque(maxlen=20)
        self.industry = deque(maxlen=60)
        self.activity = deque(maxlen=250)
        self.feedback = deque(maxlen=60)
        self.count = np.zeros(8)
        self.mean = np.zeros(8)
        self.m2 = np.zeros(8)

    def update(self, day, settled):
        close = day.close
        self.activity.append(day.amount.sum())
        if self.closes:
            prev, cap, momentum, reversal, groups = self.previous
            ret = (close / prev - 1).dropna()
            weights = cap.reindex(ret.index)
            market = (ret * weights).sum() / weights.sum() if weights.sum() > 0 else np.nan
            self.daily.append([_spread(momentum, ret), _spread(reversal, ret),
                               _spread(-cap, ret), market, ret.std()])
            self.industry.append(ret.groupby(groups[groups >= 0]).mean())
        self.closes.append(close)
        rev = (1 - close / self.closes[0]).dropna() if len(self.closes) == 6 else close * np.nan
        if settled is not None and len(self.reversals) == self.reversals.maxlen:
            self.feedback.append(self.reversals[0].corr(settled, method="spearman"))
        self.reversals.append(rev)
        self.previous = close, day.total_mv, day.Momentum, rev, day.industry
        z = np.full(8, np.nan)
        if len(self.daily) == 20:
            rows = np.asarray(self.daily)
            z[:3] = (1 + rows[:, :3]).prod(axis=0) - 1
            z[3] = rows[:, 3].std() * np.sqrt(252)
            z[4] = rows[:, 4].mean()
        if len(self.activity) == 250 and self.activity[-1] > 0:
            z[5] = np.log(self.activity[-1] / np.mean(self.activity))
        if len(self.industry) == 60:
            panel = pd.DataFrame(list(self.industry)).dropna(axis=1)
            panel = panel.loc[:, panel.std() > 0]
            if panel.shape[1] >= 3:
                z[6] = np.linalg.eigvalsh(panel.corr().values)[-3:].sum() / panel.shape[1]
        if len(self.feedback) == 60:
            z[7] = np.mean(self.feedback)
        # Expanding statistics include today's observation and no future rows.
        ok = np.isfinite(z)
        self.count[ok] += 1
        diff = z[ok] - self.mean[ok]
        self.mean[ok] += diff / self.count[ok]
        self.m2[ok] += diff * (z[ok] - self.mean[ok])
        std = np.sqrt(np.maximum(0, self.m2) / np.maximum(self.count, 1))
        return np.clip(np.divide(z - self.mean, std, out=np.zeros(8),
                                 where=ok & (self.count >= self.minimum) & (std > 0)), -5, 5).astype('f')


@dataclass
class Section:
    date: int
    stocks: pd.Index
    x: np.ndarray
    controls: np.ndarray
    state: np.ndarray
    target: np.ndarray | None
    feedback: np.ndarray | None
    rows: np.ndarray
    support_controls: np.ndarray | None


def _normalize(values):
    price = values[:, -1:, 3:4].copy()
    values[:, :, :8] /= price
    values[:, :, :8] -= 1
    values[:, :, 10:13] /= price
    volume = values[:, :, 8:10]
    with np.errstate(divide="ignore", invalid="ignore"):
        volume[:] = np.log(volume / volume.mean(axis=1, keepdims=True))
    return zscore_observed(values.reshape(len(values), -1), mad5=True).reshape(values.shape)


class CalibrationInputs:
    """One ordered read per source day, one normalized sample per stock and target."""

    def __init__(self, config):
        self.config = config
        self.root = config.features.root
        self.params = config.features.params
        self.model = config.model.params
        self.feature_columns = list(config.features.columns)
        self.styles = self.feature_columns[13:]
        self.lag = self.params["feedback_lag"]
        if (config.label.id, config.label.lookahead_days, self.params["feedback_label"], self.lag) != (
                "future_vwap_return_10d", 11, "future_vwap_return_5d", 6):
            raise ValueError("online calibration requires VWAP 10d / 5d with T+11 / T+6 settlement")
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)

    def _read(self, date, membership, queries, last_support):
        with transient_parquet_tables():
            cols = ["open", "high", "low", "close", "vol", "amount"]
            frame = read_keyed_daily(self.root, date, cols)
            filters = self.filters if date >= 20160101 else self.early
            frame = filters.apply(frame, date).set_index("ts_code").sort_index()
            for name, keys in [("basic", ["turnover_rate_f", "total_mv"]), ("adj_factor", ["adj_factor"])]:
                frame = frame.join(read_keyed_daily(self.root.parent / name, date, keys).set_index("ts_code")[keys])
            if date >= self.params["barra_start"]:
                root = self.config.data_root / "barra/stock/daily/CNE6"
                frame = frame.join(read_keyed_daily(root, date, self.styles).set_index("ts_code")[self.styles])
            else:
                frame[self.styles] = np.nan
            frame = frame.drop(columns="trade_date").astype(float).replace([np.inf, -np.inf], np.nan)
            frame = frame.loc[(frame.close > 0) & (frame.adj_factor > 0)].copy()
            frame["industry"] = membership.indices(frame.index, date)
            frame["vwap"] = np.divide(frame.amount.values * 10, frame.vol.values,
                                      out=np.zeros(len(frame)), where=frame.vol.values > 0)
            frame["volume"] = frame.vol * 100
            frame[cols[:4] + ["vwap"]] = frame[cols[:4] + ["vwap"]].mul(frame.adj_factor, axis=0)
            labels = []
            if self.params["barra_start"] <= date <= last_support:
                labels.append(self.params["feedback_label"])
            if date in queries:
                labels.append(self.config.label.id)
            y = read_keyed_daily(self.config.label.root, date, labels).set_index("ts_code") if labels else {}
            return frame, y

    def sections(self, calendar, first, end, full, queries, cutoff):
        """Indices are trading-session positions. Only query dates can read 10d labels."""
        dates = calendar.dates
        schedule = SettledOnlineCalendar(calendar, self.lag)
        if queries:
            SettledOnlineCalendar(calendar, 11).require_settled(queries, cutoff)
        last_support = dates[schedule.positions[cutoff] - self.lag]
        cols = ["ts_code", "l1_code", "in_date", "out_date"]
        path = self.config.data_root / "index_data/member_sw/sw_members.parquet"
        table = artifact_io.read_projected_frame(path, cols, required=cols)
        membership = IndustryMembership(table, sorted(table.l1_code.dropna().unique()))
        market = MarketState(self.params["state_min_sessions"], self.lag)
        pending = deque(maxlen=self.lag)
        history = deque(maxlen=self.model["sequence_length"])
        ema = None
        start = np.searchsorted(dates, self.params["history_start"])

        def load(i):
            return self._read(dates[i], membership, queries, last_support)

        with closing(artifact_io.ordered_io_map(load, range(start, end + 1), root=self.root)) as records:
            for i, (day, labels) in enumerate(records, start):
                date = dates[i]
                settled = pending[0] if len(pending) == self.lag else None
                feedback = labels.get(self.params["feedback_label"])
                pending.append(feedback)
                state = market.update(day, settled)
                close = day.close.values[:, None]
                if ema is None:
                    ema = pd.DataFrame(index=day.index, columns=range(4), dtype=float)
                prev = ema.reindex(day.index).values
                avg = close + (np.where(np.isfinite(prev[:, :3]), prev[:, :3], close) - close) * (
                    1 - 2 / np.array([6, 11, 21]))
                dif = avg[:, 1] - avg[:, 2]
                dea = dif + (np.where(np.isfinite(prev[:, 3]), prev[:, 3], dif) - dif) * .75
                ema = pd.DataFrame(np.column_stack((avg, dea)), index=day.index)
                if i <= first - history.maxlen:
                    continue
                day[["ema5", "ema10", "ema20"]] = avg
                day["dif"], day["dea"], day["macd"] = dif, dea, 2 * (dif - dea)
                valid = (day[["open", "high", "low"]] > 0).all(axis=1)
                valid &= (day[["vol", "amount", "turnover_rate_f"]] >= 0).all(axis=1)
                raw = day.loc[valid, self.feature_columns].astype("float32")
                history.append((raw.index, raw.values))
                if i < first:
                    continue
                if len(history) != history.maxlen:
                    raise ValueError(f"insufficient daily history at {date}")
                index = raw.index
                positions = np.stack([idx.get_indexer(index) for idx, _ in history])
                keep = (positions >= 0).all(axis=0)
                stocks = index[keep]
                if len(stocks) < 2:
                    raise ValueError(f"insufficient complete stock paths at {date}")
                x = _normalize(np.stack([arr[pos[keep]] for (_, arr), pos in zip(history, positions)], axis=1))
                groups = day.industry.reindex(stocks).values
                styles = x[:, -1, 13:]

                def target(series):
                    if series is None:
                        return None
                    values = series.reindex(stocks).to_numpy(dtype=float, na_value=np.nan)
                    return zscore_observed(values[:, None], fill_value=np.nan).ravel()

                y5 = target(feedback)
                y10 = target(labels.get(self.config.label.id))
                rows = np.empty(0, dtype=np.int64) if y5 is None else np.flatnonzero(np.isfinite(y5))
                rng = np.random.default_rng([self.model["seed"], date])
                if len(rows) > self.model["support_stocks"]:
                    rows = np.sort(rng.choice(rows, self.model["support_stocks"], replace=False))
                support = _basis(styles[rows], groups[rows]) if len(rows) else None
                if i not in full:
                    x, stocks = x[rows], stocks[rows]
                    y5 = None if y5 is None else y5[rows]
                    rows = np.arange(len(rows))
                    controls = support
                else:
                    controls = _basis(styles, groups)
                yield i, Section(date, stocks, x, controls, state, y10, y5, rows, support)

    def _indices(self, positions, window):
        train = [positions[d] for d in window.train_dates]
        valid = [positions[d] for d in window.valid_dates]
        # Additional supervised days are earlier than their settled anchors.
        extra = self.model.get("query_days", 2) - 1
        full = set(valid) | {j for i in train for j in range(max(train[0], i - extra), i + 1)}
        return train, valid, full

    def plan_training_windows(self, calendar, windows):
        """Share overlapping windows within one process, preserving annual cutoffs."""
        if len(windows) <= 1:
            return
        schedule = SettledOnlineCalendar(calendar, 11)
        full = set()
        for window in windows:
            _, _, required = self._indices(schedule.positions, window)
            schedule.require_settled([calendar.dates[i] for i in required], window.training_cutoff_date)
            full.update(required)
        self._stream = self.sections(calendar, min(full), max(full), full,
                                     {calendar.dates[i] for i in full}, windows[-1].training_cutoff_date)
        self._overlap = {}

    def close(self):
        if hasattr(self, "_stream"):
            self._stream.close()
            self._overlap.clear()

    def load_online_splits(self, calendar, window):
        from yq_ml_alpha.data.dataset import DatasetBundle

        positions = {d: i for i, d in enumerate(calendar.dates)}
        train, valid, full = self._indices(positions, window)
        first, last = train[0], valid[-1]
        if hasattr(self, "_stream"):
            for i in list(self._overlap):
                if i < first:
                    del self._overlap[i]
            for i, section in self._stream:
                if i >= first:
                    self._overlap[i] = section
                if i == last:
                    break
            # Restrict both splits to this window. Later targets cannot enter the fit.
            sections = {i: self._overlap[i] for i in range(first, last + 1)}
        else:
            targets = {calendar.dates[i] for i in full}
            sections = dict(self.sections(calendar, first, last, full, targets, window.training_cutoff_date))

        def bundle(indices):
            frame = pd.DataFrame({"trade_date": [calendar.dates[i] for i in indices]})
            return DatasetBundle(frame, self.feature_columns, self.config.label.id, tensor_source=sections)
        return bundle(train), bundle(valid)
