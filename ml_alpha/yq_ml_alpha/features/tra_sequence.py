"""Formal-factor history, CNE6 exposures and as-of return feedback for TRA."""
from __future__ import annotations

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.stores import read_daily, read_keyed_daily
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.graph_factor_frame import FactorHistory
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


def rank_target(values):
    """Daily percentile rank and z-score, retaining unavailable supervision."""
    raw = np.asarray(values, dtype=np.float64)
    observed = np.isfinite(raw)
    result = np.full(len(raw), np.nan, dtype=np.float32)
    if observed.any():
        ranks = pd.Series(raw[observed]).rank(pct=True).to_numpy()
        scale = ranks.std()
        result[observed] = (ranks - ranks.mean()) / scale if scale > 0 else 0
    return result


class _BarraHistory(DailyTensorSequence):
    def __init__(self, config, gp):
        params = config.features.params
        columns = list(params["barra_columns"])
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("TRA requires distinct Barra columns")
        root = config.data_root / "barra" / "stock" / "daily" / params["barra_model"]
        super().__init__(root, columns, (len(columns),), gp.length)
        self.universe, self.filters = gp.universe, gp.filters
        self.fill_value = gp.fill_value

    def _load_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, self.columns)
            frame = self.filters.apply(self.universe.filter(frame, date), date)
        risk = frame[self.columns].to_numpy(dtype=np.float64, na_value=np.nan)
        normalized = zscore_observed(risk, mad5=True, fill_value=self.fill_value)
        return pd.DataFrame(normalized, columns=self.columns, index=pd.Index(frame.ts_code), copy=False)

    def _prepare_window(self, date, symbols):
        # Both branches have the same eligible stock keys. Missing Barra
        # exposures are filled after normalization on observed Barra stocks.
        index = pd.Index(symbols)
        dates = self.window_dates(date)
        if len(dates) != self.length:
            raise ValueError(f"insufficient TRA Barra history on {date}")
        return tuple((day, frame.index.get_indexer(index)) for day, frame in self._days(dates))

    def get_prepared(self, window, selection):
        count = len(window[0][1][selection])
        history = np.full((count, self.length, len(self.columns)), self.fill_value, dtype=np.float32)
        for i, (day, rows) in enumerate(window):
            selected = rows[selection]
            present = selected >= 0
            history[present, i] = self.daily_values(day)[selected[present]]
        return history


class TraHistory(FactorHistory):
    def __init__(self, config, provider):
        super().__init__(config, provider)
        self.risk = _BarraHistory(config, self)
        self.label_root = config.label.root
        self.label_id = config.label.id
        self.horizon = config.label.lookahead_days
        if self.horizon is None or self.horizon < 1 or config.label.auxiliary:
            raise ValueError("TRA needs one label with a positive declared maturity horizon")
        self._targets = {}

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.risk.set_calendar_dates(dates)

    def mature_target(self, date, asof, symbols):
        # Check before any IO or cache access. Future supervision never enters
        # the router, including when the full offline label library is visible.
        if self.positions[date] + self.horizon > self.positions[asof]:
            raise ValueError(f"TRA label on {date} is not mature as of {asof}")
        if date not in self._targets:
            raw = read_daily(self.label_root, date, [self.label_id])
            if (not raw.trade_date.eq(date).all() or raw.ts_code.isna().any()
                    or raw.ts_code.duplicated().any()):
                raise ValueError(f"invalid TRA label keys on {date}")
            aligned = raw.set_index("ts_code")[self.label_id].reindex(symbols)
            values = pd.to_numeric(aligned, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            self._targets[date] = pd.Series(rank_target(values), index=symbols)
        return self._targets[date].reindex(symbols).to_numpy()

    def prepare_risk(self, dates):
        source_days = {day for date in dates for day in self.risk.window_dates(date)}
        for _ in self.risk._days(sorted(source_days)):
            pass

    def close(self):
        super().close()
        self.risk.close()
        self._targets.clear()


class TraSequenceProvider(DailySequenceProvider):
    def __init__(self, config, provider):
        super().__init__(TraHistory(config, provider))
        self.barra_model = config.features.params["barra_model"]

    def dataset_identity(self):
        return {"gp": "formal_factor_mad5_zscore", "risk": "barra_mad5_zscore",
                "barra_model": self.barra_model, "barra_columns": self.sequence.risk.columns,
                "history_label": self.sequence.label_id, "label_maturity_sessions": self.sequence.horizon}
