"""Incremental aggregation of point-in-time analyst report scores."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


class RollingBrokerScores:
    """Maintain the latest in-window report date for each stock and broker."""

    def __init__(self, scored):
        keys = ["trade_date", "report_date", "ts_code", "org_name"]
        events = scored.groupby(keys, sort=True, as_index=False).score.mean()
        self.sessions = events.trade_date.to_numpy(dtype=np.int64)
        self.report_dates = events.report_date.to_numpy(dtype=np.int64)
        self.symbols = events.ts_code.to_numpy()
        self.brokers = events.org_name.to_numpy()
        self.values = events.score.to_numpy()
        self._reset()

    def _reset(self):
        self.first = self.stop = 0
        self.broker_rows = defaultdict(dict)
        self.stock_scores = {}

    def window(self, start, end):
        first = int(self.sessions.searchsorted(start, side="left"))
        stop = int(self.sessions.searchsorted(end, side="right"))
        if first < self.first or stop < self.stop:
            self._reset()
        changed = set()
        for row in range(self.first, min(first, self.stop)):
            symbol, broker = self.symbols[row], self.brokers[row]
            latest = self.broker_rows.get(symbol)
            if latest and latest.get(broker) == row:
                del latest[broker]
                changed.add(symbol)
        for row in range(max(first, self.stop), stop):
            symbol, broker = self.symbols[row], self.brokers[row]
            latest = self.broker_rows[symbol]
            previous = latest.get(broker)
            if previous is None or self.report_dates[row] >= self.report_dates[previous]:
                latest[broker] = row
                changed.add(symbol)
        self.first, self.stop = first, stop

        symbols, rows = [], []
        for symbol in changed:
            latest = self.broker_rows[symbol]
            if latest:
                # Match the original groupby order when averaging broker scores.
                symbols.extend([symbol] * len(latest))
                rows.extend(latest[broker] for broker in sorted(latest))
            else:
                del self.broker_rows[symbol]
                self.stock_scores.pop(symbol, None)
        if rows:
            updated = pd.DataFrame({"ts_code": symbols, "score": self.values[rows]}).groupby("ts_code").score.mean()
            self.stock_scores.update(updated.items())
        if not self.stock_scores:
            return pd.DataFrame({"trade_date": pd.Series(dtype=np.int64), "ts_code": pd.Series(dtype=object),
                                 "score": pd.Series(dtype=self.values.dtype)})
        symbols, scores = zip(*sorted(self.stock_scores.items()))
        return pd.DataFrame({"trade_date": end, "ts_code": symbols,
                             "score": np.asarray(scores, dtype=self.values.dtype)})
