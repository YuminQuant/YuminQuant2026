"""Read-only daily tensor sequences; no temporary files or disk cache."""
from yq_ml_alpha.output import artifact_io as data_io
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


_prediction_days = ContextVar('shared_prediction_days', default=None)
_training_rows = ContextVar("training_sequence_rows", default=None)


@contextmanager
def training_sequence_rows(*bundles):
    """Reuse immutable stock row plans for the lifetime of a single fit."""
    token = _training_rows.set({})
    try:
        for bundle in bundles:
            source = bundle.tensor_source
            if (isinstance(source, DailyTensorSequence) and source.prewarm_bundle_rows
                    and type(source).get is DailyTensorSequence.get):
                for date, stocks in bundle.frame.groupby("trade_date", sort=False).ts_code:
                    source.prepare_window(int(date), stocks)
        yield
    finally:
        _training_rows.reset(token)


def training_row_plan(source, date, symbols, prepare):
    plans = _training_rows.get()
    if plans is None:
        return prepare(date, symbols)
    key = source, date, tuple(symbols)
    if key not in plans:
        plans[key] = prepare(date, symbols)
    return plans[key]


@contextmanager
def prediction_day_scope():
    """Share immutable daily inputs until the current joint prediction batch ends."""
    token = _prediction_days.set((Lock(), {}))
    try:
        yield
    finally:
        _prediction_days.reset(token)


def shared_prediction_day(key, load):
    scope = _prediction_days.get()
    if scope is None:
        return load()
    lock, values = scope
    with lock:
        cached = values.get(key)
        owner = cached is None
        if owner:
            cached = values[key] = Future()
    if not owner:
        return cached.result()
    try:
        value = load()
    except BaseException as error:
        cached.set_exception(error)
        raise
    cached.set_result(value)
    return value


class DailyWindowTensor:
    """Gather batches from cached daily data using one prepared index per target date."""

    ndim = 3

    def __init__(self, source, frame):
        steps, channels = source.shape
        self.source = source
        self.dates = frame.trade_date.to_numpy()
        self.symbols = frame.ts_code.to_numpy()
        self.shape = (len(frame), source.length * steps, channels)
        self._date_rows = frame.groupby("trade_date", sort=False).indices
        self._rows_within_date = np.empty(len(frame), dtype=np.intp)
        for rows in self._date_rows.values():
            self._rows_within_date[rows] = np.arange(len(rows))
        self._windows = {}

    def _gather(self, date, rows):
        date_rows = self._date_rows[date]
        if date not in self._windows:
            self._windows[date] = self.source.prepare_window(date, self.symbols[date_rows])
        window = self._windows[date]
        selection = slice(None) if np.array_equal(rows, date_rows) else self._rows_within_date[rows]
        values = self.source.get_prepared(window, selection)
        return values.reshape(len(rows), *self.shape[1:])

    def __getitem__(self, rows):
        dates = self.dates[rows]
        if len(dates) and np.all(dates == dates[0]):
            return self._gather(int(dates[0]), rows)
        result = np.empty((len(rows), *self.shape[1:]), dtype=np.float32)
        for date in np.unique(dates):
            selected = dates == date
            result[selected] = self._gather(int(date), rows[selected])
        return result


class DailyTensorSequence:
    time_major_batch = False
    cache_window_alignment = True
    prewarm_bundle_rows = True
    daily_array_dtype = np.dtype("float32")

    def __init__(self, root, columns, shape, length=30):
        self.root = Path(root)
        self.columns = list(columns)
        self.shape = tuple(shape)
        self.length = int(length)
        if self.length < 1 or np.prod(self.shape) != len(self.columns):
            raise ValueError("invalid daily tensor sequence dimensions")
        self.dates = []
        self.positions = {}
        self.cache = OrderedDict()
        self._owns_days = True
        self._active_date = None
        self._symbols = None
        self._positions_by_day = {}
        self._symbol_ids = {}
        self._daily_rows = {}
        self._arrays = {}
        self._window_symbols = {}
        self._prefetched = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.uncached_reads = 0
        self.loaded_days = 0
        self.cache_evictions = 0

    @property
    def cache_bytes(self):
        return sum(size for _, size in self.cache.values())

    def share_days(self, source):
        """Share normalized sessions, with independent sequence alignment."""
        if self.columns != source.columns or self.shape != source.shape:
            raise ValueError("incompatible daily sequence views")
        self._owns_days = False
        self.cache = source.cache
        self._symbol_ids = source._symbol_ids
        self._daily_rows = source._daily_rows
        self._arrays = source._arrays

    def _activate(self, date):
        if self._active_date == date:
            return
        self._active_date = date
        self._symbols = None
        self._positions_by_day = {}

    def _cached(self, date):
        if date in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(date)
            return self.cache[date][0]
        self.cache_misses += 1
        return None

    def _remember(self, date, frame):
        positions = self._positions_by_day.get(date)
        if positions is not None and len(positions):
            if positions.max() >= len(frame) or not frame.index.take(positions).equals(self._symbols):
                raise ValueError(f"source stock order changed while reading sequence date {date}")
        if list(frame.columns) == self.columns and frame.dtypes.eq(self.daily_array_dtype).all():
            values = np.ascontiguousarray(frame.to_numpy(copy=False))
            frame = pd.DataFrame(values, index=frame.index, columns=frame.columns, copy=False)
            self._arrays[date] = values
        else:
            self._arrays.pop(date, None)
        ids = np.fromiter((self._symbol_ids.setdefault(code, len(self._symbol_ids)) for code in frame.index),
                          dtype=np.intp, count=len(frame))
        rows = np.full(len(self._symbol_ids), -1, dtype=np.int32)
        rows[ids] = np.arange(len(frame), dtype=np.int32)
        self._daily_rows[date] = rows
        size = int(frame.memory_usage(index=True, deep=True).sum()) + rows.nbytes
        if date in self.cache:
            self._window_symbols.clear()
        self.loaded_days += 1
        self.cache[date] = (frame, size)
        return frame

    def set_calendar_dates(self, dates):
        self.dates = list(dates)
        self.positions = {date: i for i, date in enumerate(dates)}

    def window_dates(self, date):
        position = self.positions[date]
        if position + 1 < self.length:
            return []
        return self.dates[position + 1 - self.length:position + 1]

    def day(self, date):
        cached = self._cached(date)
        if cached is not None:
            return cached
        return self._remember(date, self._load_day(date))

    @contextmanager
    def prefetch_sources(self, dates):
        """Read ahead across target windows on the shared HDFS read pool."""
        missing = (date for date in dates if date not in self.cache)
        reads = data_io.ordered_io_map(lambda date: (date, self._load_day(date)), missing, root=self.root)
        self._prefetched = reads
        try:
            yield
        finally:
            self._prefetched = None
            reads.close()

    def prefetch_targets(self, dates):
        if data_io.backend(self.root) is None or list(dates) != sorted(dates):
            return nullcontext()
        source_dates = {day for date in dates for day in self.window_dates(date)}
        return self.prefetch_sources(sorted(source_dates))

    def _load_day(self, date):
        path = daily_path(self.root, date)
        try:
            with transient_parquet_tables():
                frame = data_io.read_parquet(path, columns=["trade_date", "ts_code", *self.columns])
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing derived daily tensor: {path}; materialize derived data first") from error
        if frame.ts_code.isna().any() or frame.ts_code.duplicated().any() or not frame.trade_date.eq(date).all():
            raise ValueError(f"invalid/duplicate daily tensor keys: {path}")
        frame = frame.set_index("ts_code")[self.columns].astype("float32")
        frame = frame.loc[np.isfinite(frame.to_numpy()).all(axis=1)]
        return frame

    def _days(self, dates):
        resident = {date: self._cached(date) for date in dates}
        missing = [date for date in dates if resident[date] is None]
        if not missing:
            for date in dates:
                yield date, resident[date]
            return
        if self._prefetched is not None:
            for date in dates:
                frame = resident[date]
                if frame is None:
                    loaded_date, frame = next(self._prefetched)
                    if loaded_date != date:
                        raise RuntimeError(f"out-of-order sequence prefetch: expected {date}, got {loaded_date}")
                    frame = self._remember(date, frame)
                yield date, frame
            return
        # Resident days never enter the IO queue or trigger remote stat calls.
        frames = data_io.ordered_io_map(
            self._load_day, missing, root=self.root,
            workers=getattr(self, "read_workers", None),
        )
        try:
            for date in dates:
                frame = resident[date]
                yield date, frame if frame is not None else self._remember(date, next(frames))
        finally:
            frames.close()

    def cache_info(self):
        return dict(hits=self.cache_hits, misses=self.cache_misses,
                    loaded_days=self.loaded_days, evictions=self.cache_evictions,
                    uncached_reads=self.uncached_reads, resident_days=len(self.cache),
                    resident_bytes=self.cache_bytes, budget_bytes=None,
                    parquet_opens=data_io.parquet_cache_info()["opens"])

    def log_cache(self, stage, *, before=None):
        info = self.cache_info()
        delta = "" if before is None else " ".join(
            f"{key}_delta={info[key] - before[key]}"
            for key in ("hits", "misses", "loaded_days", "evictions", "parquet_opens")
        )
        print(f"sequence-cache stage={stage} resident_days={info['resident_days']} "
              f"resident_mib={self.cache_bytes / 2**20:.1f} "
              f"cache=unlimited "
              f"loaded_days={info['loaded_days']} evictions={info['evictions']} "
              f"parquet_opens={info['parquet_opens']} {delta}", flush=True)
        return info

    def symbols(self, date):
        self._activate(date)
        if self._symbols is not None:
            return self._symbols.tolist()
        dates = self.window_dates(date)
        if not dates:
            return []
        alignment = self._window_symbols.get(date)
        if alignment is None:
            for _ in self._days(dates):
                pass
            rows = [self._daily_rows[day] for day in dates]
            limit = min(map(len, rows))
            common = np.ones(limit, dtype=bool)
            for positions in rows:
                common &= positions[:limit] >= 0
            ids = np.flatnonzero(common)
            first = self.cache[dates[0]][0].index
            symbols = first.take(rows[0][ids])
            order = symbols.argsort()
            ordered_ids = ids[order]
            positions = {day: self._daily_rows[day][ordered_ids] for day in dates}
            alignment = symbols.take(order), positions
            if self.cache_window_alignment:
                self._window_symbols[date] = alignment
        self._symbols, self._positions_by_day = alignment
        return self._symbols.tolist()

    def get(self, date, symbols):
        return self.get_prepared(self.prepare_window(date, symbols), slice(None))

    def window_batches(self, window, count, batch_size):
        for start in range(0, count, batch_size):
            yield self.get_prepared(window, slice(start, start + batch_size))

    def prepare_window(self, date, symbols):
        return training_row_plan(self, date, symbols, self._prepare_window)

    def _prepare_window(self, date, symbols):
        if date != self._active_date or self._symbols is None:
            self.symbols(date)
        dates = self.window_dates(date)
        if len(dates) != self.length or self._active_date != date or self._symbols is None:
            raise ValueError(f"insufficient daily tensor history: {date}")
        requested = pd.Index(symbols)
        selected = None if requested.equals(self._symbols) else self._symbols.get_indexer(requested)
        if selected is not None and (selected < 0).any():
            raise ValueError(f"requested stocks lack complete sequence history: {date}")
        return tuple(
            (day, self._positions_by_day[day] if selected is None else self._positions_by_day[day][selected])
            for day in dates
        )

    def align_days(self, dates, symbols, columns=None):
        """Gather cached arrays by stable stock IDs, retaining missing rows as NaN."""
        ids = np.fromiter((self._symbol_ids.get(stock, -1) for stock in symbols),
                          count=len(symbols), dtype=np.intp)
        width = len(self.columns) if columns is None else len(columns)
        values = np.full((len(ids), len(dates), width), np.nan, dtype=self.daily_array_dtype)
        for i, day in enumerate(dates):
            rows = self._daily_rows[day]
            eligible = np.flatnonzero((ids >= 0) & (ids < len(rows)))
            selected = rows[ids[eligible]]
            valid = selected >= 0
            day_values = self.daily_values(day)
            indices = selected[valid]
            values[eligible[valid], i] = (day_values[indices] if columns is None
                                          else day_values[indices[:, None], columns])
        return values

    def daily_values(self, date):
        values = self._arrays.get(date)
        return self.cache[date][0].to_numpy(copy=False) if values is None else values

    def get_prepared(self, window, selection):
        first_rows = window[0][1][selection]
        count = len(first_rows)
        if self.time_major_batch:
            # RNN encoders accept the resulting strided stock-major view.
            result = np.empty((self.length, count, len(self.columns)), dtype="float32")
        else:
            result = np.empty((count, self.length, len(self.columns)), dtype="float32")
        for i, (day, rows) in enumerate(window):
            positions = first_rows if i == 0 else rows[selection]
            values = self.daily_values(day)
            destination = result[i] if self.time_major_batch else result[:, i]
            if destination.flags.c_contiguous and values.flags.c_contiguous and values.dtype == result.dtype:
                np.take(values, positions, axis=0, out=destination, mode="clip")
            else:
                destination[...] = values[positions]
        if self.time_major_batch:
            return result.reshape(self.length, count, *self.shape).swapaxes(0, 1)
        return result.reshape(count, self.length, *self.shape)

    def close(self):
        self._active_date = None
        self._symbols = None
        self._positions_by_day = {}
        self._window_symbols.clear()
        if self._owns_days:
            self.cache.clear()
            self._symbol_ids.clear()
            self._daily_rows.clear()
            self._arrays.clear()
