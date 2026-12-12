from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io

import inspect
import warnings
import weakref
from contextlib import closing, contextmanager
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from yq_ml_alpha.config import _project_path
from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.stores import is_all_column_request, read_daily, read_keyed_daily
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.market_bars import derived_minute_free_float_turnover


BAR_FEATURES = ["open", "high", "low", "close", "vwap", "volume"]
MINUTE_REQUIRED_COLUMNS = ["ts_code", "trade_time", "open", "high", "low", "close", "vol", "amount"]
DERIVED_MINUTE_REQUIRED_COLUMNS = [
    "trade_date",
    "trade_time",
    "bar_index",
    "ts_code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "vwap",
    "minute_count",
]
DAILY_REQUIRED_COLUMNS = ["open", "high", "low", "close", "vol", "amount"]
ProgressCallback = Callable[[str], None]


@dataclass
class BarTensorWindow:
    frame: pd.DataFrame
    tensors: dict[str, np.ndarray]
    tensor_columns: dict[str, list[str]]
    skipped_incomplete: int = 0
    skipped_nonfinite: int = 0


class BarPanelProvider(FeatureProvider):
    """Build fixed-width end-to-end bar tensors from minute or daily OHLCV data."""

    def __init__(self, root: str | Path, columns: list[str] | str, params: dict[str, Any] | None = None) -> None:
        params = params or {}
        self.root = Path(root)
        self.source_frequency = str(params.get("source_frequency", "minute")).strip().lower()
        self.bar_size = int(params.get("bar_size", 1))
        self.lookback_sessions = int(params.get("lookback_sessions", 1))
        self.time_series_scale = str(params.get("time_series_scale", "none")).strip().lower()
        self.strict = bool(params.get("strict", True))
        self.requires_full_cross_section = bool(params.get("full_cross_section", False))
        self.output_features = BAR_FEATURES if is_all_column_request(columns) else list(columns)
        self._daily = self.source_frequency in {"daily", "day", "1d"}
        self._single_daily_bar = self._daily and self.bar_size == 1
        derived_minute = self.source_frequency in {"minute_bar", "derived_minute"}
        self.uses_turnover = "turnover" in self.output_features
        if self.uses_turnover:
            if not derived_minute:
                raise ValueError("interval turnover requires derived minute bars")
            self.daily_basic_root = _project_path(params["daily_basic_root"])
        extra = ["turnover"] if self.uses_turnover else []
        if self._single_daily_bar or derived_minute:
            extra.append("amount")
        _validate_features(self.output_features, extra=extra)
        self._prepared_minute = derived_minute and (self.uses_turnover or "amount" in self.output_features)
        self.steps_per_session = _steps_per_session(
            self.source_frequency,
            self.bar_size,
            self.lookback_sessions,
        )
        self.total_steps = self.lookback_sessions * self.steps_per_session
        if self._daily:
            self.total_steps = self.steps_per_session
        self.feature_columns = _feature_columns(self.output_features, self.total_steps)
        self._session_cache: OrderedDict[Any, pd.DataFrame] = OrderedDict()
        self._tensor_blocks = OrderedDict()
        self._tensor_symbols = {}
        if self._single_daily_bar or self._prepared_minute:
            self.prefetch_sessions = self._prefetch_prepared_sessions

    def load(self, trade_date: int) -> pd.DataFrame:
        raise NotImplementedError("BarPanelProvider requires load_window(..., history_dates=...)")

    def required_history_dates(self, history_dates: list[int]) -> list[int]:
        return list(history_dates)[-self.lookback_sessions :]

    def set_cache_sessions_for_target_dates(self, dates: list[int], calendar_dates: list[int]) -> None:
        pass

    def cache_policy_summary(self) -> str:
        return f"cache=unlimited lookback={self.lookback_sessions} source_frequency={self.source_frequency} bar_size={self.bar_size}"

    @contextmanager
    def _prefetch_prepared_sessions(self, dates):
        missing = [date for date in dates if date not in self._session_cache]
        # Filtering and per-window scaling happen later. Only the prepared
        # session is immutable across factors and different lookbacks.
        key = (type(self)._read_prepared_session, self.root, self.source_frequency, self.bar_size,
               tuple(self.output_features), self.strict, getattr(self, "adj_root", None),
               getattr(self, "daily_basic_root", None))

        def read(date):
            return shared_prediction_day((key, date), lambda: self._read_prepared_session(date))

        with closing(data_io.ordered_io_map(read, missing, root=self.root)) as reads:
            for date, session in zip(missing, reads):
                self._cache_put(date, session)
        yield

    def _read_prepared_session(self, date):
        if self._prepared_minute:
            frame = self._read_prepared_minute_bars(date)
            return _derived_minute_session_to_wide(
                frame, self.steps_per_session, self.strict, features=self.output_features,
            )
        return self._prepare_daily_bar_columns(read_daily(self.root, date, DAILY_REQUIRED_COLUMNS))

    def _read_prepared_minute_bars(self, date):
        bar_values = [name for name in self.output_features if name not in {"turnover", "volume"}]
        frame = _read_derived_minute_session(
            self.root, date, self.bar_size, columns=["ts_code", "bar_index", "volume", *bar_values],
        )
        if self.uses_turnover:
            basic = read_keyed_daily(self.daily_basic_root, date, ["free_share"])
            frame["turnover"] = derived_minute_free_float_turnover(frame, basic)
        return frame

    def _prepare_daily_bar_columns(self, source):
        frame = source.rename(columns={"vol": "volume"})
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        frame["vwap"] = pd.to_numeric(frame["amount"], errors="coerce") * 10.0 / volume.where(volume > 0)
        present = ["ts_code", *self.output_features]
        return frame[present].rename(columns={name: _session_column(name, 0) for name in self.output_features})

    def _prepared_sessions(self, history):
        with self._prefetch_prepared_sessions(history):
            return [self._session_cache[date] for date in history]

    def load_window(
        self,
        trade_date: int,
        history_dates: list[int],
        *,
        exclude_bj: bool = False,
        st_symbols_by_date: dict[int, set[str]] | None = None,
        progress: ProgressCallback | None = None,
    ) -> pd.DataFrame:
        history = list(history_dates)[-self.lookback_sessions :]
        if len(history) < self.lookback_sessions:
            return self.empty_frame(trade_date)
        if self.source_frequency in {"minute", "1m", "minute_bar", "derived_minute"}:
            return self._load_minute_window(trade_date, history, exclude_bj, st_symbols_by_date or {}, progress)
        if self._daily:
            if self._single_daily_bar:
                return self._tensor_window_to_frame(self._load_daily_tensor_window(trade_date, history, "bar", progress))
            return self._load_aggregated_daily_window(trade_date, history, progress)
        raise ValueError(f"unsupported bar_panel source_frequency: {self.source_frequency}")

    def empty_frame(self, trade_date: int | None = None) -> pd.DataFrame:
        return pd.DataFrame(columns=["trade_date", "ts_code", *self.feature_columns])

    def empty_tensor_window(self, trade_date: int | None = None, *, tensor_key: str = "bar") -> BarTensorWindow:
        frame = pd.DataFrame(columns=["trade_date", "ts_code"])
        tensor = np.empty((0, self.total_steps, len(self.output_features)), dtype="float32")
        return BarTensorWindow(
            frame=frame,
            tensors={tensor_key: tensor},
            tensor_columns={tensor_key: list(self.feature_columns)},
        )

    def load_window_tensor(
        self,
        trade_date: int,
        history_dates: list[int],
        *,
        tensor_key: str = "bar",
        exclude_bj: bool = False,
        st_symbols_by_date: dict[int, set[str]] | None = None,
        progress: ProgressCallback | None = None,
    ) -> BarTensorWindow:
        history = list(history_dates)[-self.lookback_sessions :]
        if len(history) < self.lookback_sessions:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        if self.source_frequency in {"minute", "1m", "minute_bar", "derived_minute"}:
            output = self._load_minute_tensor_window(
                trade_date,
                history,
                tensor_key,
                exclude_bj,
                st_symbols_by_date or {},
                progress,
            )
        elif self._daily:
            output = self._load_daily_tensor_window(trade_date, history, tensor_key, progress)
        else:
            raise ValueError(f"unsupported bar_panel source_frequency: {self.source_frequency}")
        if progress is not None:
            tensor = output.tensors[tensor_key]
            progress(
                f"tensor_done key={tensor_key} shape={tensor.shape[0]}x{tensor.shape[1]}x{tensor.shape[2]} "
                f"skipped_incomplete={output.skipped_incomplete} skipped_nonfinite={output.skipped_nonfinite}"
            )
        return output

    def _load_minute_window(
        self,
        trade_date: int,
        history: list[int],
        exclude_bj: bool,
        st_symbols_by_date: dict[int, set[str]],
        progress: ProgressCallback | None,
    ) -> pd.DataFrame:
        if self._prepared_minute:
            window = self._load_minute_tensor_window(trade_date, history, "bar", exclude_bj, st_symbols_by_date, progress)
            return self._tensor_window_to_frame(window)
        frames = []
        with closing(self._minute_sessions(history, exclude_bj, st_symbols_by_date, progress)) as sessions:
            for day_idx, daily in enumerate(sessions):
                if daily.empty and self.strict:
                    return self.empty_frame(trade_date)
                renamed = daily.rename(
                    columns={_session_column(feature, bar_idx): _feature_column(
                        feature, day_idx * self.steps_per_session + bar_idx)
                        for bar_idx in range(self.steps_per_session) for feature in self.output_features})
                frames.append(renamed[["ts_code", *[_feature_column(feature, day_idx * self.steps_per_session + bar_idx) for bar_idx in range(self.steps_per_session) for feature in self.output_features]]])
        return self._merge_window_frames(trade_date, frames)

    def _load_minute_tensor_window(
        self,
        trade_date: int,
        history: list[int],
        tensor_key: str,
        exclude_bj: bool,
        st_symbols_by_date: dict[int, set[str]],
        progress: ProgressCallback | None,
    ) -> BarTensorWindow:
        if self._prepared_minute:
            sessions = self._prepared_sessions(history)
            return self._prepared_tensor_window(trade_date, sessions, tensor_key, exclude_bj, st_symbols_by_date, history)
        sessions: list[pd.DataFrame] = []
        with closing(self._minute_sessions(history, exclude_bj, st_symbols_by_date, progress)) as source:
            for session in source:
                if session.empty and self.strict:
                    return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
                sessions.append(session)
        return self._sessions_to_tensor_window(trade_date, sessions, tensor_key)

    def _load_aggregated_daily_window(
        self,
        trade_date: int,
        history: list[int],
        progress: ProgressCallback | None = None,
    ) -> pd.DataFrame:
        frames = []
        if progress is not None:
            progress(f"daily source_days={len(history)} step=read")
        with closing(self._daily_sessions(history)) as source:
            for day_idx, daily in enumerate(source):
                if daily.empty and self.strict:
                    if progress is not None:
                        progress(f"daily date={history[day_idx]} step=empty")
                    return self.empty_frame(trade_date)
                daily = daily.copy()
                daily["__day_idx"] = day_idx
                daily["__bar_idx"] = day_idx // self.bar_size
                frames.append(daily)
        if not frames:
            if progress is not None:
                progress("daily step=empty")
            return self.empty_frame(trade_date)
        bars = _aggregate_daily_bars(pd.concat(frames, ignore_index=True), self.bar_size, self.steps_per_session)
        if bars.empty:
            if progress is not None:
                progress("daily step=empty")
            return self.empty_frame(trade_date)
        pieces = []
        for feature in self.output_features:
            pivot = bars.pivot(index="ts_code", columns="__bar_idx", values=feature)
            pivot = pivot.reindex(columns=list(range(self.steps_per_session)))
            pivot.columns = [_feature_column(feature, int(idx)) for idx in pivot.columns]
            pieces.append(pivot)
        wide = pd.concat(pieces, axis=1).reset_index()
        output = self._finalize_window(trade_date, wide)
        if progress is not None:
            progress(f"daily step=done stocks={len(output)}")
        return output

    def _load_daily_tensor_window(
        self,
        trade_date: int,
        history: list[int],
        tensor_key: str,
        progress: ProgressCallback | None = None,
    ) -> BarTensorWindow:
        if self._single_daily_bar:
            return self._prepared_tensor_window(trade_date, self._prepared_sessions(history), tensor_key)
        wide = self._load_aggregated_daily_window(trade_date, history, progress)
        if wide.empty:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        return self._wide_to_tensor_window(trade_date, wide, tensor_key)

    def _prepared_tensor_window(self, date, sessions, tensor_key, exclude_bj=False, st_by_date=None, history=None):
        if self.strict and any(session.empty for session in sessions):
            return self.empty_tensor_window(date, tensor_key=tensor_key)
        steps = 1 if self._single_daily_bar else self.steps_per_session
        output = self._sessions_to_tensor_window(date, sessions, tensor_key, steps=steps)
        if exclude_bj or st_by_date:
            symbols = output.frame["ts_code"]
            keep = (np.ones(len(symbols), dtype=bool) if not exclude_bj
                    else ~symbols.str.upper().str.endswith(".BJ").to_numpy(dtype=bool))
            if st_by_date:
                excluded = set().union(*(st_by_date.get(day, ()) for day in history))
                keep &= ~symbols.isin(excluded).to_numpy()
            if not keep.all():
                output.frame = output.frame.loc[keep].reset_index(drop=True)
                output.tensors[tensor_key] = output.tensors[tensor_key][keep]
        return output

    def _tensor_window_to_frame(self, window):
        columns = window.tensor_columns["bar"]
        values = window.tensors["bar"].reshape(len(window.frame), len(columns))
        return pd.concat([window.frame, pd.DataFrame(values, columns=columns)], axis=1)

    def _merge_window_frames(self, trade_date: int, frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not frames:
            return self.empty_frame(trade_date)
        merged = frames[0]
        for frame in frames[1:]:
            how = "inner" if self.strict else "outer"
            merged = merged.merge(frame, on="ts_code", how=how)
            if merged.empty and self.strict:
                return self.empty_frame(trade_date)
        return self._finalize_window(trade_date, merged)

    def _finalize_window(self, trade_date: int, wide: pd.DataFrame) -> pd.DataFrame:
        if wide.empty:
            return self.empty_frame(trade_date)
        wide = wide.copy()
        if self.strict:
            wide = wide.dropna(subset=self.feature_columns)
            if wide.empty:
                return self.empty_frame(trade_date)
        wide.insert(0, "trade_date", int(trade_date))
        wide = wide[["trade_date", "ts_code", *self.feature_columns]]
        if self.time_series_scale == "mean":
            wide = _time_series_mean_scale(wide, self.output_features, self.total_steps)
        elif self.time_series_scale == "last":
            wide = _time_series_last_scale(wide, self.output_features, self.total_steps)
        elif self.time_series_scale in {"", "none"}:
            pass
        else:
            raise ValueError(f"unsupported bar_panel time_series_scale: {self.time_series_scale}")
        return wide

    def _sessions_to_tensor_window(
        self,
        trade_date: int,
        sessions: list[pd.DataFrame],
        tensor_key: str,
        *,
        steps: int | None = None,
    ) -> BarTensorWindow:
        if not sessions:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        steps = self.steps_per_session if steps is None else steps
        blocks = [(step, self._tensor_block(session, steps))
                  for step, session in enumerate(sessions) if not session.empty]
        if not blocks:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        width = max(len(rows) for _, (rows, _) in blocks)
        present = np.zeros(width, dtype=bool)
        common = np.ones(width, dtype=bool)
        for _, (rows, _) in blocks:
            available = rows >= 0
            present[:len(rows)] |= available
            common[:len(rows)] &= available
            common[len(rows):] = False
        ids = np.flatnonzero(common if self.strict else present)
        if not len(ids):
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        symbols = np.asarray(tuple(self._tensor_symbols), dtype=object)[ids]
        order = symbols.argsort()
        symbols, ids = symbols[order].tolist(), ids[order]
        tensor = np.full((len(symbols), self.total_steps, len(self.output_features)), np.nan, dtype="float64")
        for day_idx, (rows, values) in blocks:
            start = day_idx * steps
            target = tensor[:, start : start + steps]
            if self.strict:
                target[:] = values[rows[ids]]
            else:
                selected = np.flatnonzero(ids < len(rows))
                positions = rows[ids[selected]]
                found = positions >= 0
                target[selected[found]] = values[positions[found]]
        output = self._finalize_tensor_window(trade_date, symbols, tensor, tensor_key)
        if self.strict:
            output.skipped_incomplete += int(present.sum()) - len(symbols)
        return output

    def _tensor_block(self, session, steps):
        key = id(session)
        entry = self._tensor_blocks.get(key)
        if entry is not None and entry[0]() is session:
            return entry[1]
        symbols = pd.Index(session.ts_code.astype(str))
        if symbols.has_duplicates:
            raise ValueError("daily bar session contains duplicate stocks")
        ids = np.fromiter((self._tensor_symbols.setdefault(symbol, len(self._tensor_symbols))
                           for symbol in symbols), count=len(symbols), dtype=np.intp)
        rows = np.full(len(self._tensor_symbols), -1, dtype=np.int32)
        rows[ids] = np.arange(len(symbols), dtype=np.int32)
        columns = [_session_column(feature, step) for step in range(steps)
                   for feature in self.output_features]
        values = np.ascontiguousarray(session[columns].to_numpy(dtype="float64", copy=False))
        prepared = rows, values.reshape(len(symbols), steps, len(self.output_features))
        self._tensor_blocks[key] = weakref.ref(session), prepared
        return prepared

    def _wide_to_tensor_window(
        self,
        trade_date: int,
        wide: pd.DataFrame,
        tensor_key: str,
    ) -> BarTensorWindow:
        symbols = wide["ts_code"].astype(str).tolist()
        if not symbols:
            return self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        values = wide[self.feature_columns].to_numpy(dtype="float64", copy=False).reshape(
            len(symbols),
            self.total_steps,
            len(self.output_features),
        )
        return self._finalize_tensor_window(
            trade_date,
            symbols,
            values,
            tensor_key,
            raw_already_strict=True,
            already_scaled=True,
        )

    def _finalize_tensor_window(
        self,
        trade_date: int,
        symbols: list[str],
        tensor: np.ndarray,
        tensor_key: str,
        *,
        raw_already_strict: bool = False,
        already_scaled: bool = False,
    ) -> BarTensorWindow:
        skipped_incomplete = 0
        if self.strict and not raw_already_strict:
            valid = np.isfinite(tensor).all(axis=(1, 2))
            skipped_incomplete = int((~valid).sum())
            if skipped_incomplete:
                tensor = tensor[valid]
                symbols = [symbol for symbol, keep in zip(symbols, valid) if bool(keep)]
        if tensor.size == 0:
            return BarTensorWindow(
                frame=pd.DataFrame(columns=["trade_date", "ts_code"]),
                tensors={tensor_key: np.empty((0, self.total_steps, len(self.output_features)), dtype="float32")},
                tensor_columns={tensor_key: list(self.feature_columns)},
                skipped_incomplete=skipped_incomplete,
            )
        if not already_scaled:
            tensor = _scale_tensor(tensor, self.time_series_scale)
        skipped_nonfinite = 0
        frame = pd.DataFrame({"trade_date": int(trade_date), "ts_code": symbols})
        return BarTensorWindow(
            frame=frame,
            tensors={tensor_key: tensor.astype("float32", copy=False)},
            tensor_columns={tensor_key: list(self.feature_columns)},
            skipped_incomplete=skipped_incomplete,
            skipped_nonfinite=skipped_nonfinite,
        )

    def _minute_sessions(self, history, exclude_bj, st_symbols_by_date, progress):
        def read(date):
            if self.source_frequency in {"minute_bar", "derived_minute"}:
                return _read_derived_minute_session(self.root, date, self.bar_size)
            return _read_minute_session(self.root, date)
        keys = {d: (d, bool(exclude_bj), frozenset(st_symbols_by_date.get(d, set()))) for d in history}
        resident = {d: self._session_cache.get(keys[d]) for d in history}
        def fetch(date):
            return None if resident[date] is not None else read(date)
        with closing(data_io.ordered_io_map(fetch, history, root=self.root)) as frames:
            for index, (date, frame) in enumerate(zip(history, frames)):
                if resident[date] is not None:
                    self._cache_get(keys[date])
                    yield resident[date]
                else:
                    callback = ((lambda msg, i=index: progress(f"source {i + 1}/{len(history)} {msg}"))
                                if progress is not None else None)
                    yield self._load_minute_session(date, exclude_bj, st_symbols_by_date.get(date, set()),
                                                    progress=callback, source_frame=frame)

    def _daily_sessions(self, history):
        resident = {d: self._session_cache.get(d) for d in history}
        def read(date):
            return None if resident[date] is not None else read_daily(self.root, date, DAILY_REQUIRED_COLUMNS)
        with closing(data_io.ordered_io_map(read, history, root=self.root)) as frames:
            for date, frame in zip(history, frames):
                if resident[date] is not None:
                    self._cache_get(date)
                    yield resident[date]
                else:
                    yield self._read_daily_session(date, source_frame=frame)

    def _load_minute_session(
        self,
        trade_date: int,
        exclude_bj: bool = False,
        st_symbols: set[str] | None = None,
        progress: ProgressCallback | None = None,
        source_frame: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        cache_key = (trade_date, bool(exclude_bj), frozenset(st_symbols or set()))
        cached = self._cache_get(cache_key)
        if cached is not None:
            if progress is not None:
                progress(f"date={trade_date} cache=hit rows={len(cached)}")
            return cached
        if progress is not None:
            progress(f"date={trade_date} cache=miss step=read")
        if self.source_frequency in {"minute_bar", "derived_minute"}:
            frame = source_frame if source_frame is not None else _read_derived_minute_session(self.root, trade_date, self.bar_size)
            if progress is not None:
                progress(f"date={trade_date} step=pivot derived_rows={len(frame)}")
            session = _derived_minute_session_to_wide(
                frame,
                self.steps_per_session,
                self.strict,
                exclude_bj=exclude_bj,
                st_symbols=st_symbols or set(),
            )
        else:
            frame = source_frame if source_frame is not None else _read_minute_session(self.root, trade_date)
            if progress is not None:
                progress(f"date={trade_date} step=resample raw_rows={len(frame)}")
            session = _aggregate_minute_session(
                frame,
                trade_date,
                self.bar_size,
                self.steps_per_session,
                self.strict,
                exclude_bj=exclude_bj,
                st_symbols=st_symbols or set(),
            )
        self._cache_put(cache_key, session)
        if progress is not None:
            progress(f"date={trade_date} step=done stocks={len(session)}")
        return session

    def _read_daily_session(self, trade_date: int, source_frame: pd.DataFrame | None = None) -> pd.DataFrame:
        cached = self._cache_get(trade_date)
        if cached is not None:
            return cached
        frame = source_frame if source_frame is not None else read_daily(self.root, trade_date, DAILY_REQUIRED_COLUMNS)
        if frame.empty:
            session = pd.DataFrame(columns=["trade_date", "ts_code", *DAILY_REQUIRED_COLUMNS])
        else:
            session = frame.rename(columns={"vol": "volume"}).copy()
        self._cache_put(trade_date, session)
        return session

    def _cache_get(self, key: Any) -> pd.DataFrame | None:
        if key not in self._session_cache:
            return None
        frame = self._session_cache.pop(key)
        self._session_cache[key] = frame
        return frame

    def _cache_put(self, key: Any, frame: pd.DataFrame) -> None:
        self._session_cache[key] = frame


class MultiBarPanelProvider(FeatureProvider):
    """Compose multiple bar panels into one feature frame with stable prefixes."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        params = params or {}
        panels = params.get("panels")
        if not isinstance(panels, dict) or not panels:
            raise ValueError("multi_bar_panel requires [features.panels.<name>] sections")
        self.strict = bool(params.get("strict", True))
        self.panels: list[tuple[str, BarPanelProvider]] = []
        self.feature_columns: list[str] = []
        for name, raw_panel in panels.items():
            if not isinstance(raw_panel, dict):
                raise ValueError(f"multi_bar_panel panel {name!r} must be a table")
            prefix = str(raw_panel.get("prefix", name)).strip()
            if not prefix:
                raise ValueError(f"multi_bar_panel panel {name!r} has empty prefix")
            if "__" in prefix:
                raise ValueError(f"multi_bar_panel prefix {prefix!r} cannot contain '__'")
            if "root" not in raw_panel:
                raise ValueError(f"multi_bar_panel panel {name!r} requires root")
            columns = raw_panel.get("columns", BAR_FEATURES)
            provider_params = {key: value for key, value in raw_panel.items() if key not in {"root", "columns", "prefix"}}
            provider = BarPanelProvider(raw_panel["root"], columns, provider_params)
            self.panels.append((prefix, provider))
            self.feature_columns.extend(_prefix_columns(prefix, provider.feature_columns))

    def load(self, trade_date: int) -> pd.DataFrame:
        raise NotImplementedError("MultiBarPanelProvider requires load_window(..., history_dates=...)")

    @property
    def lookback_sessions(self) -> int:
        return max(panel.lookback_sessions for _, panel in self.panels)

    def required_history_dates(self, history_dates: list[int]) -> list[int]:
        required: list[int] = []
        seen: set[int] = set()
        for _, provider in self.panels:
            for date in provider.required_history_dates(history_dates):
                if date not in seen:
                    required.append(date)
                    seen.add(date)
        return required

    def set_cache_sessions_for_target_dates(self, dates: list[int], calendar_dates: list[int]) -> None:
        for _, provider in self.panels:
            provider.set_cache_sessions_for_target_dates(dates, calendar_dates)

    def cache_policy_summary(self) -> str:
        return " ".join(
            f"panel={prefix}({provider.cache_policy_summary()})" for prefix, provider in self.panels
        )

    def load_window(
        self,
        trade_date: int,
        history_dates: list[int],
        *,
        exclude_bj: bool = False,
        st_symbols_by_date: dict[int, set[str]] | None = None,
        progress: ProgressCallback | None = None,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for prefix, provider in self.panels:
            frame = provider.load_window(
                trade_date,
                history_dates,
                exclude_bj=exclude_bj,
                st_symbols_by_date=st_symbols_by_date,
                progress=(
                    (lambda message, panel=prefix: progress(f"panel={panel} {message}"))
                    if progress is not None
                    else None
                ),
            )
            if frame.empty and self.strict:
                return self.empty_frame(trade_date)
            renamed = frame.rename(columns={column: _prefix_column(prefix, column) for column in provider.feature_columns})
            frames.append(renamed[["trade_date", "ts_code", *_prefix_columns(prefix, provider.feature_columns)]])
        if not frames:
            return self.empty_frame(trade_date)
        merged = frames[0]
        for frame in frames[1:]:
            how = "inner" if self.strict else "outer"
            merged = merged.merge(frame, on=["trade_date", "ts_code"], how=how)
            if merged.empty and self.strict:
                return self.empty_frame(trade_date)
        if self.strict:
            merged = merged.dropna(subset=self.feature_columns)
        if merged.empty:
            return self.empty_frame(trade_date)
        return merged[["trade_date", "ts_code", *self.feature_columns]].reset_index(drop=True)

    def empty_frame(self, trade_date: int | None = None) -> pd.DataFrame:
        return pd.DataFrame(columns=["trade_date", "ts_code", *self.feature_columns])

    def empty_tensor_window(self, trade_date: int | None = None) -> BarTensorWindow:
        tensors = {
            prefix: np.empty((0, provider.total_steps, len(provider.output_features)), dtype="float32")
            for prefix, provider in self.panels
        }
        tensor_columns = {
            prefix: _prefix_columns(prefix, provider.feature_columns) for prefix, provider in self.panels
        }
        return BarTensorWindow(
            frame=pd.DataFrame(columns=["trade_date", "ts_code"]),
            tensors=tensors,
            tensor_columns=tensor_columns,
        )

    def load_window_tensor(
        self,
        trade_date: int,
        history_dates: list[int],
        *,
        exclude_bj: bool = False,
        st_symbols_by_date: dict[int, set[str]] | None = None,
        progress: ProgressCallback | None = None,
    ) -> BarTensorWindow:
        windows: list[tuple[str, BarTensorWindow]] = []
        for prefix, provider in self.panels:
            window = provider.load_window_tensor(
                trade_date,
                history_dates,
                tensor_key=prefix,
                exclude_bj=exclude_bj,
                st_symbols_by_date=st_symbols_by_date,
                progress=(
                    (lambda message, panel=prefix: progress(f"panel={panel} {message}"))
                    if progress is not None
                    else None
                ),
            )
            if window.frame.empty and self.strict:
                return self.empty_tensor_window(trade_date)
            windows.append((prefix, window))
        if not windows:
            return self.empty_tensor_window(trade_date)

        symbol_sets = [set(window.frame["ts_code"].astype(str)) for _, window in windows if not window.frame.empty]
        if not symbol_sets:
            return self.empty_tensor_window(trade_date)
        if self.strict:
            symbols = sorted(set.intersection(*symbol_sets))
        else:
            symbols = sorted(set.union(*symbol_sets))
        if not symbols:
            return self.empty_tensor_window(trade_date)

        tensors: dict[str, np.ndarray] = {}
        tensor_columns: dict[str, list[str]] = {}
        skipped_incomplete = 0
        skipped_nonfinite = 0
        for prefix, window in windows:
            tensor = window.tensors[prefix]
            source_symbols = window.frame["ts_code"].astype(str).tolist()
            tensors[prefix] = _align_tensor_rows(tensor, source_symbols, symbols)
            tensor_columns[prefix] = list(window.tensor_columns[prefix])
            skipped_incomplete += window.skipped_incomplete
            skipped_nonfinite += window.skipped_nonfinite
        frame = pd.DataFrame({"trade_date": int(trade_date), "ts_code": symbols})
        if progress is not None:
            shapes = ",".join(f"{key}={value.shape[0]}x{value.shape[1]}x{value.shape[2]}" for key, value in tensors.items())
            progress(
                f"tensor_done panels={len(tensors)} shapes={shapes} "
                f"skipped_incomplete={skipped_incomplete} skipped_nonfinite={skipped_nonfinite}"
            )
        return BarTensorWindow(
            frame=frame,
            tensors=tensors,
            tensor_columns=tensor_columns,
            skipped_incomplete=skipped_incomplete,
            skipped_nonfinite=skipped_nonfinite,
        )


def _validate_features(features: list[str], extra=()) -> None:
    supported = [*BAR_FEATURES, *extra]
    unsupported = [feature for feature in features if feature not in supported]
    if unsupported:
        raise ValueError(f"unsupported bar_panel columns: {unsupported}; supported: {supported}")


def _steps_per_session(source_frequency: str, bar_size: int, lookback_sessions: int) -> int:
    if source_frequency in {"minute", "1m", "minute_bar", "derived_minute"}:
        if bar_size < 1 or bar_size > 120:
            raise ValueError("minute bar_panel requires 1 <= bar_size <= 120")
        if source_frequency in {"minute_bar", "derived_minute"}:
            if 240 % bar_size != 0 or bar_size <= 1 or bar_size > 120:
                raise ValueError("derived minute bar_panel requires bar_size to divide 240 and satisfy 1 < bar_size <= 120")
            return 240 // bar_size
        return len(_canonical_minute_bar_labels(bar_size))
    if source_frequency in {"daily", "day", "1d"}:
        if bar_size <= 0:
            raise ValueError("daily bar_panel requires bar_size > 0")
        if lookback_sessions <= 0:
            raise ValueError("daily bar_panel requires lookback_sessions > 0")
        if lookback_sessions % bar_size != 0:
            raise ValueError("daily bar_panel requires lookback_sessions to be divisible by bar_size")
        return lookback_sessions // bar_size
    raise ValueError(f"unsupported bar_panel source_frequency: {source_frequency}")


def _read_minute_session(root: Path, trade_date: int) -> pd.DataFrame:
    path = root / str(trade_date // 10000) / f"{trade_date}.parquet"
    if not data_io.exists(path):
        return pd.DataFrame(columns=MINUTE_REQUIRED_COLUMNS)
    return data_io.read_parquet(path, columns=MINUTE_REQUIRED_COLUMNS)


def _read_derived_minute_session(root: Path, trade_date: int, bar_size: int, *, columns=None) -> pd.DataFrame:
    path = root / str(trade_date // 10000) / f"{trade_date}.parquet"
    if not data_io.exists(path):
        raise FileNotFoundError(
            f"missing derived minute bar file for {trade_date}: {path}. "
            "Run: cargo run --release --manifest-path factor_engine\\Cargo.toml -- "
            f"derive-bar --asset stock --source minute --bar-size {bar_size} --start-date {trade_date} --end-date {trade_date}"
        )
    return data_io.read_parquet(path, columns=DERIVED_MINUTE_REQUIRED_COLUMNS if columns is None else columns)


def _derived_minute_session_to_wide(
    frame: pd.DataFrame,
    steps_per_session: int,
    strict: bool,
    *,
    exclude_bj: bool = False,
    st_symbols: set[str] | None = None,
    features=BAR_FEATURES,
) -> pd.DataFrame:
    columns = ["ts_code", *[_session_column(feature, idx) for idx in range(steps_per_session) for feature in features]]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    data = frame.copy()
    if exclude_bj:
        data = data.loc[~data["ts_code"].astype("string").str.upper().str.endswith(".BJ", na=False)].copy()
    if st_symbols:
        data = data.loc[~data["ts_code"].isin(st_symbols)].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)
    # A zero-turnover minute bar contributes a zero VWAP input, including older
    # derived files that stored the undefined ratio as null.
    if "vwap" in features:
        data.loc[data["volume"].eq(0) & data["vwap"].isna(), "vwap"] = 0.0
    data["__bar_idx"] = pd.to_numeric(data["bar_index"], errors="coerce")
    data = data.loc[data["__bar_idx"].notna()].copy()
    data["__bar_idx"] = data["__bar_idx"].astype("int16")
    data = data.loc[(data["__bar_idx"] >= 0) & (data["__bar_idx"] < steps_per_session)].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)
    return _bars_to_wide(data, steps_per_session, strict, features=features)


def _aggregate_minute_session(
    frame: pd.DataFrame,
    trade_date: int,
    bar_size: int,
    steps_per_session: int,
    strict: bool,
    *,
    exclude_bj: bool = False,
    st_symbols: set[str] | None = None,
) -> pd.DataFrame:
    columns = ["ts_code", *[_session_column(feature, idx) for idx in range(steps_per_session) for feature in BAR_FEATURES]]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    data = frame.copy()
    if exclude_bj:
        data = data.loc[~data["ts_code"].astype("string").str.upper().str.endswith(".BJ", na=False)].copy()
    if st_symbols:
        data = data.loc[~data["ts_code"].isin(st_symbols)].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)
    data["trade_time"] = _normalize_trade_time(data["trade_time"], trade_date)
    data = data.loc[data["trade_time"].notna()].copy()
    minute = _minute_of_day(data["trade_time"])
    data = data.loc[minute != 9 * 60 + 30].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)
    data = data.sort_values(["ts_code", "trade_time"])
    indexed = data.set_index("trade_time")
    agg = (
        indexed.drop(columns=["ts_code"])
        .groupby(indexed["ts_code"])
        .resample(
            f"{bar_size}min",
            **_minute_resample_kwargs(),
        )
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "vol": "sum",
                "amount": "sum",
            }
        )
        .dropna(subset=["open"])
        .reset_index()
    )
    if agg.empty:
        return pd.DataFrame(columns=columns)
    label_to_idx = {label: idx for idx, label in enumerate(_canonical_minute_bar_labels(bar_size))}
    labels = agg["trade_time"].dt.strftime("%H:%M:%S")
    agg["__bar_idx"] = labels.map(label_to_idx)
    agg = agg.loc[agg["__bar_idx"].notna()].copy()
    if agg.empty:
        return pd.DataFrame(columns=columns)
    agg["__bar_idx"] = agg["__bar_idx"].astype("int16")
    agg = agg.loc[(agg["__bar_idx"] >= 0) & (agg["__bar_idx"] < steps_per_session)].copy()
    agg = agg.rename(columns={"vol": "volume"})
    agg["vwap"] = np.where(
        agg["volume"].astype("float64").abs() > 1e-12,
        agg["amount"] / agg["volume"],
        np.where(agg["volume"].eq(0), 0.0, np.nan),
    )
    return _bars_to_wide(agg, steps_per_session, strict)


@lru_cache(maxsize=1)
def _resample_supports_origin() -> bool:
    return "origin" in inspect.signature(pd.DataFrame.resample).parameters


def _minute_resample_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "label": "right",
        "closed": "right",
    }
    if _resample_supports_origin():
        kwargs.update(
            {
                "origin": "start_day",
                "offset": "9h30min",
            }
        )
    else:
        kwargs["base"] = 30
    return kwargs


def _aggregate_daily_bars(frame: pd.DataFrame, bar_size: int, steps_per_session: int) -> pd.DataFrame:
    data = frame.copy()
    data = data.loc[(data["__bar_idx"] >= 0) & (data["__bar_idx"] < steps_per_session)].copy()
    if data.empty:
        return pd.DataFrame()
    data = data.sort_values(["ts_code", "__day_idx"])
    grouped = data.groupby(["ts_code", "__bar_idx"], sort=True)
    agg = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        amount=("amount", "sum"),
        day_count=("close", "count"),
    ).reset_index()
    agg = agg.loc[agg["day_count"] == bar_size].copy()
    agg["vwap"] = np.where(agg["volume"].astype("float64").abs() > 1e-12, agg["amount"] * 10.0 / agg["volume"], np.nan)
    return agg


def _bars_to_wide(agg: pd.DataFrame, steps_per_session: int, strict: bool, *, features=BAR_FEATURES) -> pd.DataFrame:
    bars = range(steps_per_session)
    columns = pd.MultiIndex.from_product([features, bars])
    wide = agg.pivot(index="ts_code", columns="__bar_idx", values=list(features)).reindex(columns=columns)
    wide.columns = pd.Index([_session_column(feature, idx) for feature, idx in columns], name="__bar_idx")
    if strict:
        wide = wide.dropna()
    return wide.reset_index()


def _minute_of_day(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    return parsed.dt.hour * 60 + parsed.dt.minute


def _normalize_trade_time(values: pd.Series, trade_date: int) -> pd.Series:
    text = values.astype("string")
    date_text = f"{trade_date // 10000:04d}-{(trade_date // 100) % 100:02d}-{trade_date % 100:02d}"
    time_only = text.str.match(r"^\d{2}:\d{2}(?::\d{2})?$", na=False)
    normalized = text.where(~time_only, date_text + " " + text)
    return pd.to_datetime(normalized, errors="coerce")


@lru_cache(maxsize=None)
def _canonical_minute_bar_labels(bar_size: int) -> list[str]:
    date = pd.Timestamp("2000-01-03")
    morning = pd.date_range(date + pd.Timedelta(hours=9, minutes=31), periods=120, freq="min")
    afternoon = pd.date_range(date + pd.Timedelta(hours=13, minutes=1), periods=120, freq="min")
    frame = pd.DataFrame({"value": 1.0}, index=morning.append(afternoon))
    labels = (
        frame.resample(
            f"{bar_size}min",
            **_minute_resample_kwargs(),
        )
        .agg({"value": "first"})
        .dropna()
        .index
    )
    return [label.strftime("%H:%M:%S") for label in labels]


def _time_series_mean_scale(frame: pd.DataFrame, features: list[str], total_steps: int) -> pd.DataFrame:
    output = frame.copy()
    for feature in features:
        columns = [_feature_column(feature, step) for step in range(total_steps)]
        values = output[columns].replace([np.inf, -np.inf], np.nan).astype("float32")
        means = values.mean(axis=1, skipna=True)
        valid = np.isfinite(means.to_numpy(dtype="float64")) & (np.abs(means.to_numpy(dtype="float64")) > 1e-12)
        scaled = values.div(means, axis=0)
        scaled.loc[~valid, :] = np.nan
        output[columns] = scaled.astype("float32")
    return output


def _time_series_last_scale(frame: pd.DataFrame, features: list[str], total_steps: int) -> pd.DataFrame:
    output = frame.copy()
    for feature in features:
        columns = [_feature_column(feature, step) for step in range(total_steps)]
        values = output[columns].replace([np.inf, -np.inf], np.nan).astype("float32")
        last = values.iloc[:, -1]
        valid = np.isfinite(last.to_numpy(dtype="float64")) & (np.abs(last.to_numpy(dtype="float64")) > 1e-12)
        scaled = values.div(last, axis=0)
        scaled.loc[~valid, :] = np.nan
        output[columns] = scaled.astype("float32")
    return output


def _scale_tensor(values: np.ndarray, scale: str) -> np.ndarray:
    mode = scale.strip().lower()
    if mode in {"", "none"}:
        return values
    output = values.astype("float64", copy=True)
    if mode == "mean":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            means = np.nanmean(np.where(np.isfinite(output), output, np.nan), axis=1)
        valid = np.isfinite(means) & (np.abs(means) > 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            output = output / means[:, None, :]
        output[~valid[:, None, :].repeat(output.shape[1], axis=1)] = np.nan
        return output
    if mode == "last":
        last = output[:, -1, :]
        valid = np.isfinite(last) & (np.abs(last) > 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            output = output / last[:, None, :]
        output[~valid[:, None, :].repeat(output.shape[1], axis=1)] = np.nan
        return output
    raise ValueError(f"unsupported bar_panel time_series_scale: {scale}")


def _align_tensor_rows(tensor: np.ndarray, source_symbols: list[str], target_symbols: list[str]) -> np.ndarray:
    if source_symbols == target_symbols:
        return tensor
    source_positions = pd.Index(source_symbols).get_indexer(target_symbols)
    present = source_positions >= 0
    if present.all():
        return tensor[source_positions]
    output = np.full((len(target_symbols), tensor.shape[1], tensor.shape[2]), np.nan, dtype="float32")
    output[present] = tensor[source_positions[present]]
    return output


def _feature_columns(features: list[str], total_steps: int) -> list[str]:
    return [_feature_column(feature, step) for step in range(total_steps) for feature in features]


def _feature_column(feature: str, step: int) -> str:
    return f"{feature}__t{step:03d}"


def _session_column(feature: str, bar_idx: int) -> str:
    return f"{feature}__b{bar_idx:03d}"


def _prefix_columns(prefix: str, columns: list[str]) -> list[str]:
    return [_prefix_column(prefix, column) for column in columns]


def _prefix_column(prefix: str, column: str) -> str:
    return f"{prefix}__{column}"
