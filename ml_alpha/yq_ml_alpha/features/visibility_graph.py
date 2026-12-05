"""Packed natural visibility graphs from point-in-time stock bars."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import BarTensorWindow
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.output import artifact_io


COLUMNS = ("open", "high", "low", "close", "vol", "amount")
GRAPH_KEY = "visibility_graph"


def packed_width(length):
    return (length * (length - 1) // 2 + 7) // 8


class _AdjustedDailyHistory(DailyTensorSequence):
    daily_array_dtype = np.dtype("float64")
    cache_window_alignment = False

    def _load_day(self, date):
        bars = read_keyed_daily(self.root, date, COLUMNS).set_index("ts_code")
        adj = read_keyed_daily(self.root.parent / "adj_factor", date, ["adj_factor"])
        factor = adj.set_index("ts_code")["adj_factor"].reindex(bars.index).to_numpy(dtype=np.float64, na_value=np.nan)
        values = bars[list(COLUMNS)].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        values[:, :4] *= factor[:, None]
        keep = (np.isfinite(values).all(axis=1) & (values[:, :4] > 0).all(axis=1)
                & (values[:, 4:] >= 0).all(axis=1) & (factor > 0))
        return pd.DataFrame(values[keep], index=bars.index[keep], columns=list(COLUMNS))


class RollingVisibility:
    """Append only new edges for stocks common to overlapping windows."""

    def __init__(self, length):
        self.length = length
        counts = np.arange(length - 1, 0, -1)
        self.offsets = np.r_[0, np.cumsum(counts)]
        self.lags = np.arange(1, length, dtype=np.float64)
        self.clear()

    def clear(self):
        self.previous = None

    def pack(self, position, symbols, bars):
        length = self.length
        graph = np.empty((len(symbols), self.offsets[-1], len(COLUMNS)), dtype=bool)
        peaks = np.empty((len(symbols), length - 1, len(COLUMNS)), dtype=np.float64)
        shared_rows = np.empty(0, dtype=np.intp)
        previous_rows = shared_rows
        fresh_rows = np.arange(len(symbols))
        overlap = 0
        shift = 0
        if self.previous is not None:
            previous_position, previous_symbols, previous_graph, previous_peaks = self.previous
            shift = position - previous_position
            if 0 < shift < length - 1:
                older = previous_symbols.get_indexer(symbols)
                shared_rows = np.flatnonzero(older >= 0)
                previous_rows = older[shared_rows]
                fresh_rows = np.flatnonzero(older < 0)
                overlap = length - shift
        for left, offset in enumerate(self.offsets[:-1]):
            end = self.offsets[left + 1]
            copied = max(0, overlap - left - 1)
            if copied and len(shared_rows):
                prior_start = self.offsets[left + shift]
                graph[shared_rows, offset:offset + copied] = previous_graph[
                    previous_rows, prior_start:prior_start + copied
                ]
                self._append(graph, peaks, bars, left, shared_rows, offset, end, copied,
                             previous_peaks[previous_rows, left + shift])
                rows = fresh_rows
            else:
                rows = slice(None)
            self._append(graph, peaks, bars, left, rows, offset, end, 0, None)
        self.previous = (position, symbols, graph, peaks)
        return np.packbits(graph.swapaxes(1, 2), axis=2, bitorder="little")

    def _append(self, graph, peaks, bars, left, rows, offset, end, copied, seed):
        if isinstance(rows, np.ndarray) and not len(rows):
            return
        slopes = bars[rows, left + 1 + copied:] - bars[rows, left:left + 1]
        slopes /= self.lags[copied:end - offset][None, :, None]
        prior = np.maximum.accumulate(slopes, axis=1)
        if seed is not None:
            np.maximum(prior, seed[:, None], out=prior)
        out = graph[rows, offset + copied:end]
        out[:, 0] = True if seed is None else slopes[:, 0] > seed
        out[:, 1:] = slopes[:, 1:] > prior[:, :-1]
        if isinstance(rows, np.ndarray):
            graph[rows, offset + copied:end] = out
        peaks[rows, left] = prior[:, -1]


class VisibilityGraphProvider(FeatureProvider):
    packed_tensor_keys = frozenset({GRAPH_KEY})
    # Stock eligibility is decided at the signal date by the common trade filter.
    filter_history_st = False

    def __init__(self, config):
        self.root = Path(config.features.root)
        self.lookback_sessions = int(config.features.params["lookback_sessions"])
        self.min_listed_sessions = int(config.features.params["min_listed_sessions"])
        if (list(config.features.columns) != list(COLUMNS) or self.lookback_sessions < 16
                or self.min_listed_sessions < 1):
            raise ValueError("visibility graphs require daily OHLC, volume and amount, with valid session counts")
        self.sequence = _AdjustedDailyHistory(self.root, COLUMNS, (len(COLUMNS),), self.lookback_sessions)
        self.visibility = RollingVisibility(self.lookback_sessions)
        self.stock_path = config.data_root / "chn_stock_data/info/stock_basic.parquet"
        self.listings = None
        width = packed_width(self.lookback_sessions)
        self.feature_columns = [f"{column}__edge_byte_{i}" for column in COLUMNS for i in range(width)]

    def set_calendar_dates(self, dates):
        self.sequence.set_calendar_dates(dates)

    def prefetch_sessions(self, dates):
        return self.sequence.prefetch_sources(dates)

    def required_history_dates(self, dates):
        return list(dates)[-self.lookback_sessions:]

    def dataset_identity(self):
        return {"visibility_graph_version": 1, "graph_encoding": "upper_row_major_lsb", "bars": list(COLUMNS)}

    def load(self, trade_date):
        raise NotImplementedError("visibility graph requires calendar-aware load_window_tensor")

    def empty_tensor_window(self, trade_date=None):
        data = np.empty((0, len(COLUMNS), packed_width(self.lookback_sessions)), dtype=np.uint8)
        return BarTensorWindow(pd.DataFrame(columns=["trade_date", "ts_code"]),
                               {GRAPH_KEY: data}, {GRAPH_KEY: self.feature_columns})

    def _window_inputs(self, graphs, bars):
        return {GRAPH_KEY: graphs}, {GRAPH_KEY: self.feature_columns}

    def load_window_tensor(self, trade_date, history_dates, *, exclude_bj=False,
                           st_symbols_by_date=None, progress=None):
        history = self.required_history_dates(history_dates)
        if len(history) != self.lookback_sessions or history[-1] != trade_date:
            return self.empty_tensor_window(trade_date)
        position = self.sequence.positions[trade_date]
        if position + 1 < self.min_listed_sessions:
            return self.empty_tensor_window(trade_date)
        symbols = pd.Index(self.sequence.symbols(trade_date))
        if symbols.empty:
            return self.empty_tensor_window(trade_date)
        if self.listings is None:
            fields = ["ts_code", "list_date", "delist_date"]
            data = artifact_io.read_projected_frame(self.stock_path, fields, required=fields).set_index("ts_code")
            self.listings = data[["list_date", "delist_date"]].apply(pd.to_numeric, errors="coerce")
        dates = self.listings.reindex(symbols)
        cutoff = self.sequence.dates[position + 1 - self.min_listed_sessions]
        keep = dates.list_date.le(cutoff) & (dates.delist_date.isna() | dates.delist_date.gt(trade_date))
        if exclude_bj:
            keep &= ~symbols.str.endswith(".BJ")
        symbols = symbols[keep.to_numpy(dtype=bool, na_value=False)]
        if symbols.empty:
            return self.empty_tensor_window(trade_date)
        window = self.sequence.prepare_window(trade_date, symbols)
        bars = np.stack([self.sequence.daily_values(day)[rows] for day, rows in window], axis=1)
        graphs = self.visibility.pack(position, symbols, bars)
        frame = pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})
        tensors, columns = self._window_inputs(graphs, bars)
        return BarTensorWindow(frame, tensors, columns)

    def close(self):
        self.visibility.clear()


NODE_FEATURES = ("degree_fraction", "two_hop_fraction", "clustering", "bar_zscore", "ci_zscore")


def _time_zscore(values):
    mean = values.mean(axis=-1, keepdims=True)
    scale = values.std(axis=-1, keepdims=True)
    return (values - mean) / np.where(scale > 0, scale, 1)


class VisibilityNodeProvider(VisibilityGraphProvider):
    """Prepare graph roles and two-hop collective influence once per window."""

    packed_tensor_keys = frozenset()
    requires_full_cross_section = True

    def __init__(self, config):
        super().__init__(config)
        length = self.lookback_sessions
        self.left, self.right = np.triu_indices(length, k=1)
        self.diagonal = np.eye(length, dtype=bool)
        self.feature_columns = [
            f"{column}__{feature}__{step}"
            for column in COLUMNS for step in range(length) for feature in NODE_FEATURES
        ]

    def dataset_identity(self):
        return {**super().dataset_identity(), "node_features": list(NODE_FEATURES),
                "collective_influence_distance": 2, "node_normalization": "per_window"}

    def empty_tensor_window(self, trade_date=None):
        shape = (0, len(COLUMNS), self.lookback_sessions, len(NODE_FEATURES))
        return BarTensorWindow(pd.DataFrame(columns=["trade_date", "ts_code"]),
                               {"bar": np.empty(shape, dtype=np.float32)}, {"bar": self.feature_columns})

    def _window_inputs(self, graphs, bars):
        length = self.lookback_sessions
        edges = np.unpackbits(graphs, axis=-1, count=len(self.left), bitorder="little")
        adjacency = np.zeros((*graphs.shape[:2], length, length), dtype=np.uint8)
        adjacency[..., self.left, self.right] = edges
        adjacency[..., self.right, self.left] = edges
        degree = adjacency.sum(axis=-1, dtype=np.int32)
        two_step = adjacency @ adjacency
        shell = (two_step > 0) & (adjacency == 0) & ~self.diagonal
        excess = np.maximum(degree - 1, 0)
        ci = excess * (shell @ excess[..., None]).squeeze(-1)
        closed_paths = (two_step * adjacency).sum(axis=-1, dtype=np.int32)
        degree_pairs = degree * (degree - 1)
        clustering = closed_paths / np.maximum(degree_pairs, 1)
        values = np.stack((degree / (length - 1), shell.sum(axis=-1) / (length - 1),
                           clustering, _time_zscore(bars.swapaxes(1, 2)), _time_zscore(ci)), axis=-1)
        return {"bar": values.astype(np.float32)}, {"bar": self.feature_columns}
