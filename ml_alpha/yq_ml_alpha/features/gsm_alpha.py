"""Versioned fixed-GSM sections shared by the minutes-only and dual-path models."""
import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


GSM_COLUMNS = [f"gsm_{index:04d}" for index in range(1, 801)]
DEFINITION_VERSION = 1


class GsmHistory(DailyTensorSequence):
    prediction_day_only = True

    def __init__(self, config, extra_columns=()):
        self.branches = config.features.params["branches"]
        if self.branches not in (["5m"], ["5m", "daily"]):
            raise ValueError("GSM branches must be ['5m'] or ['5m', 'daily']")
        self.gsm_columns = [f"{branch}_{name}" for branch in self.branches for name in GSM_COLUMNS]
        columns = [*self.gsm_columns, *extra_columns]
        super().__init__(config.features.root, columns, (len(columns),), length=1)
        self.branch_roots = {"5m": self.root, "daily": config.data_root / "derived/stock/gsm_alpha_daily"}
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.market_key = (tuple((branch, self.branch_roots[branch]) for branch in self.branches),
                           config.data_root, config.universe.id, config.filters)

    def _load_day(self, date):
        return shared_prediction_day(('gsm_section', self.market_key, date), lambda: self._load_section(date))

    def _load_branch(self, branch, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.branch_roots[branch], date, ["definition_version", *GSM_COLUMNS])
        if not frame.definition_version.eq(DEFINITION_VERSION).fillna(False).all():
            raise ValueError(f"unsupported GSM derived definition: {branch} {date}")
        values = frame[GSM_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite GSM feature values: {branch} {date}")
        return pd.DataFrame(values, index=pd.Index(frame.ts_code, name="ts_code"),
                            columns=[f"{branch}_{column}" for column in GSM_COLUMNS], copy=False)

    def _load_section(self, date):
        parts = []
        for branch in self.branches:
            parts.append(shared_prediction_day(('gsm_branch', self.branch_roots[branch], branch, date),
                                               lambda: self._load_branch(branch, date)))
        # Keep the stocks whose complete paths are present in all selected branches.
        frame = parts[0] if len(parts) == 1 else pd.concat(parts, axis=1, join="inner", sort=False)
        frame = frame.reset_index().assign(trade_date=date)
        frame = self.filters.apply(self.universe.filter(frame, date), date)
        frame = frame.set_index("ts_code")[self.gsm_columns].sort_index()
        return pd.DataFrame(np.ascontiguousarray(frame.to_numpy(copy=False)), index=frame.index,
                            columns=frame.columns, copy=False)


class GsmAlphaProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(GsmHistory(config))

    def dataset_identity(self):
        return {
            "definition_version": DEFINITION_VERSION,
            "branches": list(self.sequence.branches),
            "path": "fixed_ohlcv_pairs_time_zero_basepoint_order5",
            "complete_history": True,
            "market_windows": {"5m": 20, "daily": 60},
        }
