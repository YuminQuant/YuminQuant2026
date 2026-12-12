"""Read sparse, dated HIST memberships and current market capitalization."""
from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io

import json
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.graph_inputs import SectionGraphCache, binary_incidence
from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


def _disclosure_start(date):
    year, month_day = divmod(int(date), 10000)
    if month_day < 501:
        return (year - 1) * 10000 + 901
    return year * 10000 + (501 if month_day < 901 else 901)


class HistConcepts:
    def __init__(self, root, basic_root=None):
        self.root = Path(root)
        self.basic_root = Path(basic_root) if basic_root is not None else None
        self.manifest = None
        self._years = set()
        self._first_dates = {}
        self._snapshots = {}
        self._binary = SectionGraphCache()
        self._weighted = SectionGraphCache()
        self._raw_caps = {}

    def identity(self):
        if self.manifest is None:
            path = self.root / "manifest.json"
            if not data_io.exists(path):
                raise FileNotFoundError(f"missing HIST concepts: {path}; run derive-hist-concepts")
            metadata = json.loads(data_io.read_text(path, encoding="utf-8"))
            if (metadata.get("version") != "hist_mainbz_i_v1"
                    or metadata.get("source_type") != "I"
                    or metadata.get("availability") != "annual_next_may01_interim_sep01"):
                raise ValueError("incompatible HIST concept dataset")
            self.manifest = metadata
        return self.manifest

    def _index_year(self, year):
        if year in self._years:
            return
        directory = self.root / str(year)

        def read_dates():
            if not data_io.is_dir(directory):
                return ()
            return tuple(int(path.stem) for path in data_io.glob(directory, "*.parquet")
                         if len(path.stem) == 8 and path.stem.isdigit())

        for date in shared_prediction_day(("hist_dates", directory), read_dates):
            period = _disclosure_start(date)
            self._first_dates[period] = min(date, self._first_dates.get(period, date))
        self._years.add(year)

    def snapshot_date(self, date):
        """Use the earliest available file in this period, including legacy daily partitions."""
        self.identity()
        period = _disclosure_start(date)
        self._index_year(period // 10000)
        if period not in self._first_dates and period // 10000 != date // 10000:
            self._index_year(date // 10000)
        first = self._first_dates.get(period)
        if first is None or first > date:
            raise FileNotFoundError(f"no HIST snapshot between {period} and {date}; run derive-hist-concepts")
        return first

    def _read_snapshot(self, date):
        columns = ["trade_date", "ts_code", "concept_id", "end_date", "available_date"]
        with transient_parquet_tables():
            frame = data_io.read_parquet(daily_path(self.root, date), columns=columns)
        if (frame.isna().any().any() or not frame.trade_date.eq(date).all()
                or frame.duplicated(["ts_code", "concept_id"]).any()
                or not frame.available_date.le(date).all()
                or not frame.end_date.lt(frame.available_date).all()):
            raise ValueError(f"invalid/as-of-violating HIST concepts on {date}")
        groups, _ = pd.factorize(frame.concept_id, sort=True)
        return pd.Index(frame.ts_code), groups

    def _membership(self, date, symbols):
        first = self.snapshot_date(date)
        if first not in self._snapshots:
            self._snapshots[first] = shared_prediction_day(
                ("hist_concepts", self.root, first), lambda: self._read_snapshot(first))
        stocks, groups = self._snapshots[first]
        nodes = pd.Index(symbols)
        if not nodes.is_unique:
            raise ValueError("duplicate HIST stock nodes")
        rows = nodes.get_indexer(stocks)
        active = rows >= 0
        present, local = np.unique(groups[active], return_inverse=True)
        return rows[active].astype(np.int64, copy=False), local.astype(np.int64, copy=False), len(present)

    def load_binary(self, date, symbols):
        """As-of 0/1 incidence, without a market-cap dependency."""
        return self._binary.get(date, symbols, self._prepare_binary)

    def _prepare_binary(self, date, symbols):
        import torch

        stocks, concepts, count = self._membership(date, symbols)
        return binary_incidence(torch.from_numpy(stocks), torch.from_numpy(concepts), count, len(symbols), torch.float32)

    def remember_market_caps(self, date, caps):
        """HIST can project market caps along with turnover from the same basic file."""
        self._raw_caps[date] = pd.to_numeric(caps, errors="coerce")

    def _read_market_caps(self, date):
        if self.basic_root is None:
            raise ValueError("HIST market-cap weighting requires basic_root")
        with transient_parquet_tables():
            basic = data_io.read_parquet(daily_path(self.basic_root, date), columns=["ts_code", "total_mv"])
        if basic.ts_code.duplicated().any():
            raise ValueError(f"duplicate market capitalization rows on {date}")
        return pd.to_numeric(basic.set_index("ts_code").total_mv, errors="coerce")

    def valid_market_cap_symbols(self, date, symbols):
        if date not in self._raw_caps:
            self._raw_caps[date] = self._read_market_caps(date)
        caps = self._raw_caps[date].reindex(symbols).to_numpy(dtype=np.float64, na_value=np.nan)
        return np.asarray(symbols)[np.isfinite(caps) & (caps > 0)].tolist()

    def _market_caps(self, date, symbols):
        raw = self._raw_caps.get(date)
        if raw is None:
            raw = self._read_market_caps(date)
        caps = raw.reindex(list(symbols)).to_numpy(dtype=np.float64, na_value=np.nan)
        if not (np.isfinite(caps) & (caps > 0)).all():
            raise ValueError(f"missing/nonpositive total_mv for HIST nodes on {date}")
        # Dividing by a common scale preserves relative market-cap weights.
        return (caps / caps.max()).astype(np.float32)

    def _prepare_weighted(self, date, symbols):
        import torch

        stock_index, group_index, count = self._membership(date, symbols)
        stocks, concepts = torch.from_numpy(stock_index), torch.from_numpy(group_index)
        market_cap = torch.from_numpy(self._market_caps(date, symbols))
        weights = market_cap[stocks]
        denominator = weights.new_zeros(count).index_add_(0, concepts, weights)
        return stocks, concepts, count, weights / denominator[concepts]

    def load(self, date, symbols, device):
        stocks, concepts, count, weights = self._weighted.get(date, symbols, self._prepare_weighted)
        return stocks.to(device), concepts.to(device), count, weights.to(device)
