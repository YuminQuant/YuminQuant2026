"""Shared adjusted OHLC and unadjusted trading activity for chart inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.stores import read_keyed_daily


CHART_COLUMNS = ("open", "high", "low", "close", "vol", "amount")


class AdjustedChartHistory(DailyTensorSequence):
    daily_array_dtype = np.dtype("float64")
    cache_window_alignment = False

    def __init__(self, root, length):
        super().__init__(root, CHART_COLUMNS, (len(CHART_COLUMNS),), length)

    def _load_day(self, date):
        return shared_prediction_day(("chart_ohlcva", self.root, date), lambda: self._read_day(date))

    def _read_day(self, date):
        bars = read_keyed_daily(self.root, date, CHART_COLUMNS).set_index("ts_code")
        adj = read_keyed_daily(self.root.parent / "adj_factor", date, ["adj_factor"])
        factor = adj.set_index("ts_code")["adj_factor"].reindex(bars.index).to_numpy(dtype=np.float64, na_value=np.nan)
        values = bars[list(CHART_COLUMNS)].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        values[:, :4] *= factor[:, None]
        keep = (np.isfinite(values).all(axis=1) & (values[:, :4] > 0).all(axis=1)
                & (values[:, 4:] >= 0).all(axis=1) & (factor > 0))
        return pd.DataFrame(values[keep], index=bars.index[keep], columns=list(CHART_COLUMNS))
