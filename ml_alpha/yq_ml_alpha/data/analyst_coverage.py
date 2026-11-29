"""Quarterly analyst/stock memberships and binary attention graphs."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.output import artifact_io as data_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


VERSION = "analyst_coverage_v1"


def _quarter(date):
    return (date // 10000, (date // 100 % 100 - 1) // 3)


class AnalystCoverage:
    """Use the calendar's expected snapshot; missing new quarters never fall back."""

    def __init__(self, root, window_months=6):
        if isinstance(window_months, bool) or int(window_months) != window_months or window_months <= 0:
            raise ValueError("coverage_window_months must be a positive integer")
        self.root = Path(root)
        self.window_months = int(window_months)
        self.manifest = None
        self.dates = []
        self.snapshot_dates = []
        self._snapshots = {}
        self._cached_snapshot = None
        self._neighbor_groups = None
        self._neighbor_count = None
        self._neighbor_cache = {}

    def identity(self):
        if self.manifest is None:
            path = self.root / "manifest.json"
            if not data_io.exists(path):
                raise FileNotFoundError(f"missing analyst coverage: {path}; run derive-analyst-coverage")
            manifest = json.loads(data_io.read_text(path, encoding="utf-8"))
            expected = dict(
                version=VERSION, relations=["analyst"], window_months=self.window_months,
                snapshot_frequency="quarterly_end", snapshot_anchor="last_open_session",
                availability="report_date_lte_snapshot", analyst_identity="institution_split_author",
            )
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise ValueError("analyst coverage dataset version/window/snapshot policy mismatch")
            self.manifest = manifest
        return self.manifest

    def set_calendar_dates(self, dates):
        dates = list(dates)
        if not dates or dates != sorted(set(dates)):
            raise ValueError("analyst coverage requires a sorted, unique trading calendar")
        # A date in the next quarter confirms that this is a completed quarter.
        # Never infer an endpoint from the end of a request or file inventory.
        self.dates = dates
        self.snapshot_dates = [left for left, right in zip(dates, dates[1:])
                               if _quarter(left) != _quarter(right)]
        self._cached_snapshot = None
        self._neighbor_groups = None
        self._neighbor_count = None
        self._neighbor_cache.clear()

    def snapshot_date(self, date):
        date = int(date)
        if not self.dates or not self.dates[0] <= date <= self.dates[-1]:
            raise ValueError(f"trading calendar does not cover analyst snapshot request {date}")
        index = bisect_right(self.snapshot_dates, date) - 1
        if index < 0:
            raise ValueError(f"no completed quarterly analyst snapshot before {date}; extend calendar history")
        return self.snapshot_dates[index]

    def _snapshot(self, date):
        snapshot = self.snapshot_date(date)
        if snapshot not in self._snapshots:
            self.identity()
            path = daily_path(self.root, snapshot)
            try:
                with transient_parquet_tables():
                    frame = data_io.read_parquet(path, columns=["trade_date", "relation", "group_id", "ts_code"])
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"missing analyst coverage snapshot {snapshot} for {date}: {path}; "
                    "run derive-analyst-coverage including the preceding quarter"
                ) from error
            if (frame.isna().any().any() or not frame.trade_date.eq(snapshot).all()
                    or not frame.relation.eq("analyst").all()
                    or frame.duplicated(["group_id", "ts_code"]).any()):
                raise ValueError(f"invalid analyst coverage memberships: {path}")
            for column in ("group_id", "ts_code"):
                if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
                    raise ValueError(f"invalid analyst coverage {column}: {path}")
            self._snapshots[snapshot] = CoverageSnapshot(frame)
        return snapshot, self._snapshots[snapshot]

    def covered_symbols(self, date):
        return self._snapshot(date)[1].symbols

    def graph(self, date, symbols):
        _, snapshot = self._snapshot(date)
        graph = snapshot.graph()
        return graph, graph.rows(symbols)

    def top_neighbors(self, date, symbols, top_k=3):
        """Rank the full snapshot by shared analyst count, excluding self.

        Current event activity, labels and candidate-universe filters do not
        affect the neighbor pool. Ties are resolved by stock code ascending.
        Only one quarter and one requested K are cached; stock pairs are not.
        """
        if isinstance(top_k, bool) or int(top_k) != top_k or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        top_k = int(top_k)
        snapshot_date, snapshot = self._snapshot(date)
        if self._cached_snapshot != snapshot_date:
            self._cached_snapshot = snapshot_date
            self._neighbor_groups = None
            self._neighbor_count = None
            self._neighbor_cache.clear()
        if self._neighbor_groups is None:
            groups = {}
            for _, rows in snapshot.memberships.groupby("group_id", sort=False):
                members = tuple(rows.ts_code)
                for stock in members:
                    groups.setdefault(stock, []).append(members)
            self._neighbor_groups = groups
        if self._neighbor_count != top_k:
            self._neighbor_count = top_k
            self._neighbor_cache.clear()
        result = {}
        for stock in symbols:
            if stock not in snapshot.symbols:
                result[stock] = []
                continue
            if stock not in self._neighbor_cache:
                counts = Counter()
                for members in self._neighbor_groups[stock]:
                    counts.update(members)
                counts.pop(stock, None)
                ordered = sorted(counts, key=lambda code: (-counts[code], code))
                self._neighbor_cache[stock] = tuple(ordered[:top_k])
            result[stock] = list(self._neighbor_cache[stock])
        return result


class CoverageSnapshot:
    def __init__(self, memberships):
        self.memberships = memberships
        self.symbols = frozenset(memberships.ts_code)
        self._graph = None

    def graph(self):
        if self._graph is None:
            self._graph = BinaryCoverageGraph(self.memberships, sorted(self.symbols))
        return self._graph


class BinaryCoverageGraph:
    """Quarterly binary stock adjacency, restricted to eligible nodes at use time."""

    def __init__(self, memberships, symbols):
        self.symbols = pd.Index(symbols)
        self.adjacency = np.eye(len(symbols), dtype=np.bool_)
        # Map the membership rows once, including the same stock in different groups.
        nodes = self.symbols.get_indexer(memberships.ts_code)
        for members in memberships.groupby("group_id", sort=False).indices.values():
            rows = nodes[members]
            self.adjacency[np.ix_(rows, rows)] = True

    def rows(self, symbols):
        index = pd.Index(symbols)
        if not index.is_unique:
            raise ValueError("duplicate analyst coverage graph nodes")
        rows = self.symbols.get_indexer(index)
        if (rows < 0).any():
            raise ValueError(f"analyst graph contains uncovered stocks: {index[rows < 0][:5].tolist()}")
        return rows
