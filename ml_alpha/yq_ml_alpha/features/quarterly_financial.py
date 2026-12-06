"""Shared report-period snapshots and the seven DWZQ input transforms."""
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.data.column_catalog import discovery_resource
from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.quarterly_financial import (
    BALANCE, CASHFLOW, DEBT_FIELDS, FIELDS, FLOW_STOCKS, KEYS, METRICS, NATIVE_QUARTER_TYPES, VERSION,
)
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.transforms import normalize_observed
from yq_ml_alpha.output import artifact_io as io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


VARIANTS = {
    "ratio_snapshot": 1, "ratio_sequence": 12, "market_cap_sequence": 12,
    "latest_value_sequence": 12, "time_zscore_sequence": 12, "qoq_sequence": 8, "yoy_sequence": 8,
}
DENOMINATORS = (
    "total_assets", "total_hldr_eqy_exc_min_int", "total_hldr_eqy_inc_min_int",
    "revenue", "total_share", "total_cur_liab", "market_cap", "enterprise_value",
)
_METRIC_COUNT = len(METRICS)
_POS = {field: i for i, field in enumerate(FIELDS)}
_PERIOD_WIDTH = 100_000
_DATE_WIDTH = 100_000_000
_QUARTERS = {331: 0, 630: 1, 930: 2, 1231: 3}


def _quarter(dates):
    return dates // 10000 * 4 + pd.Series(dates % 10000).map(_QUARTERS).to_numpy(dtype=np.int64)


def _due_quarter(date):
    year, month_day = divmod(date, 10000)
    if month_day < 430:
        return year * 4 - 2
    if month_day < 831:
        return year * 4
    if month_day < 1031:
        return year * 4 + 1
    return year * 4 + 2


def _lookup(keys, query, width):
    position = np.searchsorted(keys, query, side="right") - 1
    index = np.maximum(position, 0)
    return index, (position >= 0) & (keys[index] // width == query // width)


class _VersionIndex:
    def __init__(self, frame, priority, fields):
        frame = frame.sort_values(["stock", "quarter", "available"], kind="stable")
        identity = frame.stock.to_numpy(dtype=np.int64) * _PERIOD_WIDTH + frame.quarter.to_numpy(dtype=np.int64)
        self.keys = identity * _DATE_WIDTH + frame.available.to_numpy(dtype=np.int64)
        # Each row is a patch. Carry forward only within the same source priority,
        # accounting basis, stock and fiscal quarter.
        self.columns = [i for i, field in enumerate(fields) if frame[field].notna().any()]
        columns = [fields[i] for i in self.columns]
        self.values = frame[columns].groupby(identity, sort=False).ffill().to_numpy(dtype=np.float32)
        self.priority = priority

    def fill(self, lookup, values, priorities, disclosed):
        index, valid = _lookup(self.keys, lookup, _DATE_WIDTH)
        selected = values[..., self.columns]
        available = self.values[index]
        take = valid[..., None] & np.isnan(selected) & np.isfinite(available)
        selected[take] = available[take]
        values[..., self.columns] = selected
        priorities[..., self.columns] = np.where(take, self.priority, priorities[..., self.columns])
        first = np.searchsorted(self.keys, lookup // _DATE_WIDTH * _DATE_WIDTH)
        event = self.keys[np.minimum(first, len(self.keys) - 1)] % _DATE_WIDTH
        slot = int(self.priority < 3)
        disclosed[..., slot] = np.minimum(disclosed[..., slot], np.where(valid, event, _DATE_WIDTH))


class FinancialQuarterlyIndex:
    def __init__(self, frame, fields=FIELDS):
        self.fields = fields
        self.codes = pd.Index(sorted(frame.ts_code.unique()))
        frame["stock"] = self.codes.get_indexer(frame.ts_code)
        frame["quarter"] = _quarter(frame.end_date.to_numpy(dtype=np.int64))
        self.versions = {"direct": [], "cumulative": []}
        for (basis, priority), subset in frame.groupby(["basis", "priority"], sort=True, observed=True):
            self.versions[basis].insert(0, _VersionIndex(subset, priority, fields))
        latest = frame.sort_values(["stock", "available", "quarter"], kind="stable")
        self.anchor_keys = latest.stock.to_numpy(dtype=np.int64) * _DATE_WIDTH + latest.available.to_numpy(dtype=np.int64)
        self.anchor_quarters = latest.groupby("stock", sort=False).quarter.cummax().to_numpy(dtype=np.int64)

    @classmethod
    def load(cls, root, first_year, last_year):
        paths = [root / f"{year}.parquet" for year in range(first_year, last_year + 1)]
        def read(path):
            with transient_parquet_tables():
                return io.read_projected_frame(path, [*KEYS, *FIELDS], required=[*KEYS, *FIELDS], pre_buffer=True)
        frames = list(io.ordered_io_map(read, paths, root=root))
        if not any(len(frame) for frame in frames):
            raise ValueError(f"no PIT financial events under {root}")
        return cls(pd.concat(frames, ignore_index=True))

    def _raw(self, code_ids, quarters, date, basis):
        lookup = (code_ids[:, None] * _PERIOD_WIDTH + quarters) * _DATE_WIDTH + date
        values = np.full((*lookup.shape, len(self.fields)), np.nan, dtype=np.float32)
        priorities = np.zeros(values.shape, dtype=np.int8)
        disclosed = np.full((*lookup.shape, 2), _DATE_WIDTH, dtype=np.int32)
        for index in self.versions[basis]:
            index.fill(lookup, values, priorities, disclosed)
        return values, priorities, disclosed

    def snapshot(self, date, symbols, *, anchor_at_due=True):
        codes = self.codes.get_indexer(symbols)
        index, valid = _lookup(self.anchor_keys, codes * _DATE_WIDTH + date, _DATE_WIDTH)
        symbols, codes = symbols[valid], codes[valid]
        anchors = self.anchor_quarters[index[valid]]
        if anchor_at_due:
            anchors = np.maximum(anchors, _due_quarter(date))
        quarters = anchors[:, None] - np.arange(12, -1, -1)
        direct, direct_priority, direct_dates = self._raw(codes, quarters, date, "direct")
        accumulated, acc_priority, acc_dates = self._raw(codes, quarters, date, "cumulative")
        single = accumulated[:, 1:].copy()
        continues = quarters[:, 1:] % 4 != 0
        flows = [i for i, name in enumerate(self.fields) if name not in (*BALANCE, *DEBT_FIELDS, *FLOW_STOCKS)]
        single[..., flows] -= np.where(continues[..., None], accumulated[:, :-1, flows], 0)
        if FLOW_STOCKS[0] in self.fields:
            opening = self.fields.index(FLOW_STOCKS[0])
            closing = self.fields.index(FLOW_STOCKS[1])
            single[..., opening] = np.where(continues, accumulated[:, :-1, closing], single[..., opening])
        prefer_direct = np.isfinite(direct[:, 1:]) & (
            (direct_priority[:, 1:] >= acc_priority[:, 1:]) | ~np.isfinite(single)
        )
        values = np.where(prefer_direct, direct[:, 1:], single)
        dates = np.minimum(direct_dates[:, 1:], acc_dates[:, 1:])
        disclosed = np.where(dates[..., 0] < _DATE_WIDTH, dates[..., 0], dates[..., 1])
        disclosed[disclosed == _DATE_WIDTH] = 0
        return symbols, quarters[:, 1:], values, disclosed


class _NativeStatementVersions:
    def __init__(self, frame, fields, order):
        self.columns = np.flatnonzero(frame[list(fields)].notna().any(axis=0).to_numpy())
        fields = [fields[i] for i in self.columns]
        self.versions = []
        for report_type in order:
            rows = frame.loc[frame.report_type.eq(report_type)]
            if rows.empty:
                continue
            rows = rows.sort_values(["stock", "quarter", "available", "update"],
                                    ascending=[True, True, True, False], kind="stable")
            rows = rows.drop_duplicates(["stock", "quarter", "available"], keep="first")
            group = rows.stock.to_numpy(dtype=np.int64) * _PERIOD_WIDTH + rows.quarter.to_numpy(dtype=np.int64)
            keys = group * _DATE_WIDTH + rows.available.to_numpy(dtype=np.int64)
            self.versions.append((keys, rows[fields].to_numpy(dtype=np.float32, na_value=np.nan)))

    def fill(self, query, values, first_disclosed):
        found = np.zeros(query.shape, dtype=bool)
        first_query = query // _DATE_WIDTH * _DATE_WIDTH
        for keys, rows in self.versions:
            index, visible = _lookup(keys, query, _DATE_WIDTH)
            take = visible & ~found
            stocks, periods = np.nonzero(take)
            values[stocks[:, None], periods[:, None], self.columns] = rows[index[take]]
            found |= visible
            first = keys[np.minimum(keys.searchsorted(first_query), len(keys) - 1)] % _DATE_WIDTH
            np.minimum(first_disclosed, np.where(visible, first, _DATE_WIDTH), out=first_disclosed)


class NativeFinancialQuarterlyIndex:
    """Select whole PIT statement rows with the Rust report-type precedence."""

    def __init__(self, frame, fields):
        self.fields = tuple(fields)
        self.codes = pd.Index(sorted(frame.ts_code.unique()))
        frame["stock"] = self.codes.get_indexer(frame.ts_code)
        frame["quarter"] = _quarter(frame.end_date.to_numpy(dtype=np.int64))
        # Unavailable columns stay in the configured schema even when no annual file has them populated.
        frame = frame.reindex(columns=list(dict.fromkeys([*frame.columns, *self.fields])))
        self.statements = [
            _NativeStatementVersions(rows, self.fields, NATIVE_QUARTER_TYPES[statement])
            for statement, rows in frame.groupby("statement", sort=False, observed=True)
        ]
        anchors = frame.sort_values(["stock", "available", "quarter"], kind="stable")
        self.anchor_keys = (
            anchors.stock.to_numpy(dtype=np.int64) * _DATE_WIDTH + anchors.available.to_numpy(dtype=np.int64)
        )
        self.anchor_quarters = anchors.groupby("stock", sort=False).quarter.cummax().to_numpy(dtype=np.int64)

    def snapshot(self, date, symbols, *, anchor_at_due=True):
        codes = self.codes.get_indexer(symbols)
        index, visible = _lookup(self.anchor_keys, codes * _DATE_WIDTH + date, _DATE_WIDTH)
        symbols, codes = symbols[visible], codes[visible]
        anchors = self.anchor_quarters[index[visible]]
        if anchor_at_due:
            anchors = np.maximum(anchors, _due_quarter(date))
        quarters = anchors[:, None] - np.arange(11, -1, -1)
        query = (codes[:, None] * _PERIOD_WIDTH + quarters) * _DATE_WIDTH + date
        values = np.full((*query.shape, len(self.fields)), np.nan, dtype=np.float32)
        disclosed = np.full(query.shape, _DATE_WIDTH, dtype=np.int32)
        for statement in self.statements:
            statement.fill(query, values, disclosed)
        disclosed[disclosed == _DATE_WIDTH] = 0
        return symbols, quarters, values, disclosed


def _latest(values, allowed):
    mask = np.isfinite(values) & allowed[..., None]
    index = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    selected = np.take_along_axis(values, index[:, None], axis=1).squeeze(1)
    return np.where(mask.any(axis=1), selected, np.nan)


def _ratio(values, base, *, positive=True):
    valid = np.isfinite(base) & ((base > 0) if positive else (base != 0))
    shape = np.broadcast_shapes(values.shape, base.shape)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.divide(values, base, where=valid, out=np.full(shape, np.nan, dtype=np.float32))


def _enterprise(market, values):
    cash = values[..., _POS["money_cap"]]
    debt = values[..., [_POS[c] for c in DEBT_FIELDS]]
    debt_total = np.where(np.isfinite(debt).any(-1), np.nansum(debt, axis=-1), np.nan)
    return market + debt_total - cash


@dataclass
class _Snapshot:
    symbols: pd.Index
    quarters: np.ndarray
    values: np.ndarray
    disclosed: np.ndarray
    market: np.ndarray


def _normalized_ratios(metrics, denominators):
    """Fill the final tensor a denominator at a time, before entering the epoch loop."""
    shape = metrics.shape
    result = np.empty((*shape, denominators.shape[-1]), dtype=np.float32)
    for i, denominator in enumerate(np.moveaxis(denominators, -1, 0)):
        ratios = _ratio(metrics, denominator[..., None])
        scaled = normalize_observed(ratios.reshape(len(metrics), -1), mad5=True, fill_value=0)
        result[..., i] = scaled.reshape(shape)
    return result.reshape(*shape[:-1], -1)


class QuarterlyMarket:
    def __init__(self, root):
        self.root = root
        self.frames = {}

    def _load(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, ["total_mv"]).set_index("ts_code")
        return frame.total_mv.astype("float32") * 10_000

    def warm(self, dates):
        missing = [int(date) for date in dates if date not in self.frames]
        self.frames.update(zip(missing, io.ordered_io_map(self._load, missing, root=self.root)))

    def day(self, date):
        if date not in self.frames:
            self.frames[date] = self._load(date)
        return self.frames[date]


class QuarterlyFinancialHistory:
    history_version = VERSION
    prediction_day_only = False

    def __init__(self, config):
        self.variant = config.features.params["variant"]
        self.length = VARIANTS[self.variant]
        self.columns = ([f"{field}_over_{base}" for field in METRICS for base in DENOMINATORS]
                        if self.variant.startswith("ratio_") else list(METRICS))
        self.shape = (len(self.columns),)
        self.root = config.features.root
        self.data_root = config.data_root
        self.config = config
        self.market_root = config.data_root / "chn_stock_data" / "daily" / "basic"
        self.first_year = int(config.features.params["first_event_year"])
        self.index_end_year = None
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.index = None
        self.market = None
        self.snapshots = {}
        self.raw_inputs = {}
        self.training = {}
        self.cache_hits = self.cache_misses = self.uncached_reads = 0

    @property
    def cache_bytes(self):
        return sum(values.nbytes for values in self.training.values())

    def cache_info(self):
        return dict(hits=self.cache_hits, misses=self.cache_misses, resident_bytes=self.cache_bytes)

    def log_cache(self, stage, *, before=None):
        print(f"quarterly-financial-cache stage={stage} hits={self.cache_hits} misses={self.cache_misses} "
              f"training_mib={self.cache_bytes / 2**20:.1f}", flush=True)

    def set_calendar_dates(self, dates):
        self.dates = np.asarray(dates, dtype=np.int32)

    def _sources(self, end_year):
        if self.index_end_year is None or self.index_end_year < end_year:
            self.index = discovery_resource(("quarterly_financial", self.root, self.first_year, end_year),
                                            lambda: FinancialQuarterlyIndex.load(self.root, self.first_year, end_year))
            self.index_end_year = end_year
        if self.market is None:
            self.market = discovery_resource(("quarterly_financial_market", self.market_root),
                                             lambda: QuarterlyMarket(self.market_root))

    @contextmanager
    def prefetch_targets(self, dates):
        if dates:
            self._sources(max(dates) // 10000)
        yield

    def _snapshot(self, date):
        self._sources(date // 10000)
        def load():
            cap = self.market.day(date)
            frame = cap.index.to_frame(index=False)
            frame["trade_date"] = date
            symbols = pd.Index(self.filters.apply(self.universe.filter(frame, date), date).ts_code)
            symbols, quarters, values, dates = self.index.snapshot(date, symbols)
            keep = np.isfinite(values[..., :_METRIC_COUNT]).any(axis=(1, 2))
            symbols = symbols[keep]
            return _Snapshot(symbols, quarters[keep], values[keep], dates[keep],
                             cap.reindex(symbols).to_numpy(dtype=np.float32))
        key = ("quarterly_pit", self.root, self.market_root, self.first_year,
               self.config.universe.id, repr(self.config.filters), date)
        return shared_prediction_day(key, load)

    def symbols(self, date):
        if date not in self.snapshots:
            inputs = self._feature_inputs(date)
            self.snapshots[date] = inputs[0]
            self.raw_inputs[date] = inputs
        return self.snapshots[date].tolist()

    def _historical_market(self, snapshot):
        available = snapshot.disclosed
        positions = np.minimum(np.searchsorted(self.dates, available), len(self.dates) - 1)
        anchors = self.dates[positions]
        market = np.full(available.shape, np.nan, dtype=np.float32)
        anchor_dates = np.unique(anchors[available > 0])
        self.market.warm(anchor_dates)
        for date in anchor_dates:
            selected = (anchors == date) & (available > 0)
            rows, cols = np.nonzero(selected)
            market[rows, cols] = self.market.day(int(date)).reindex(snapshot.symbols.take(rows)).to_numpy()
        return market

    def _scales(self, date, snapshot):
        values = snapshot.values
        metric = values[..., :_METRIC_COUNT]
        variant = self.variant
        if variant == "ratio_snapshot":
            latest = _latest(values, snapshot.quarters >= _due_quarter(date))
            current = latest[:, None, :_METRIC_COUNT]
            base = latest[:, [_POS[f] for f in DENOMINATORS[:-2]]]
            ev = _enterprise(snapshot.market, latest)
            denominator = np.column_stack((base, snapshot.market, ev))[:, None]
            return current, denominator
        if variant == "ratio_sequence":
            market = self._historical_market(snapshot)
            ev = _enterprise(market, values)
            base = values[..., [_POS[f] for f in DENOMINATORS[:-2]]]
            denominator = np.concatenate((base, market[..., None], ev[..., None]), axis=-1)
            return metric, denominator
        if variant == "market_cap_sequence":
            return _ratio(metric, snapshot.market[:, None, None]), None
        if variant == "latest_value_sequence":
            return _ratio(metric, np.abs(metric[:, -1:])), None
        if variant == "time_zscore_sequence":
            finite = np.isfinite(metric)
            count = finite.sum(axis=1, keepdims=True).clip(1)
            mean = np.where(finite, metric, 0).sum(axis=1, keepdims=True) / count
            centered = metric - mean
            variance = np.where(finite, centered ** 2, 0).sum(axis=1, keepdims=True) / count
            return _ratio(centered, np.sqrt(variance)), None
        offset = 1 if variant == "qoq_sequence" else 4
        current = metric[:, -8:]
        prior = metric[:, -(8 + offset):-offset]
        return _ratio(current - prior, np.abs(prior)), None

    def _feature_inputs(self, date):
        snapshot = self._snapshot(date)
        values, bases = self._scales(date, snapshot)
        usable = np.isfinite(values).any(axis=-1)
        if bases is not None:
            usable &= (np.isfinite(bases) & (bases > 0)).any(axis=-1)
        keep = usable.any(axis=-1)
        return snapshot.symbols[keep], values[keep], bases[keep] if bases is not None else None

    def prepare_window(self, date, stocks, *, training=False):
        if date in self.training:
            self.cache_hits += 1
            values = self.training[date]
            symbols = self.snapshots[date]
        else:
            started = perf_counter()
            self.cache_misses += 1
            inputs = self.raw_inputs.pop(date, None)
            symbols, values, bases = self._feature_inputs(date) if inputs is None else inputs
            shape = (len(symbols), self.length, len(self.columns))
            if bases is not None:
                values = _normalized_ratios(values, bases)
            else:
                flat = normalize_observed(values.reshape(len(values), -1), mad5=True, fill_value=0)
                values = np.ascontiguousarray(flat.reshape(shape))
            if training:
                self.training[date] = values
                print(f"quarterly-financial date={date} rows={len(values)} shape={shape[1:]} "
                      f"elapsed_s={perf_counter() - started:.2f}", flush=True)
        positions = symbols.get_indexer(stocks)
        if (positions < 0).any():
            raise ValueError(f"financial PIT stock universe changed on {date}")
        return values if len(positions) == len(symbols) and pd.Index(stocks).equals(symbols) else values[positions]

    def close(self):
        self.training.clear()
        self.raw_inputs.clear()
        self.snapshots.clear()
        self.index = self.market = None
        self.index_end_year = None


class QuarterlyFinancialProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(QuarterlyFinancialHistory(config))

    def dataset_identity(self):
        return {"financial_pit": VERSION, "variant": self.sequence.variant,
                "scaling": "daily_mad5_zscore_missing_zero", "periods": self.sequence.length}
