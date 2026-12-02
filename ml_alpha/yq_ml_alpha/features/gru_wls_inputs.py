"""Daily money-flow and 15-minute inputs for the Western Securities GRU."""
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path, read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.moneyflow import FLOW_COLUMNS, MoneyFlowHistory
from yq_ml_alpha.features.transforms import window_zscore, zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


BAR_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
KEYS = ("ts_code", "trade_date", "bar_index")


class _FlowHistory(MoneyFlowHistory):
    def _load_day(self, date):
        raw = super()._load_day(date)
        values = zscore_observed(raw.to_numpy(copy=False))
        return pd.DataFrame(values, index=raw.index, columns=self.columns, copy=False)


class _BarHistory(DailyTensorSequence):
    def __init__(self, root, pv_root, length, steps, eps):
        self.pv_root = pv_root
        self.steps = steps
        self.eps = eps
        columns = [f"{name}_{i}" for i in range(steps) for name in BAR_COLUMNS]
        super().__init__(root, columns, (steps, len(BAR_COLUMNS)), length=length)

    def _load_day(self, date):
        key = ("gru_wls_bars", self.root, self.pv_root, self.steps, self.eps, date)
        return shared_prediction_day(key, lambda: self._read_day(date))

    def _read_day(self, date):
        columns = [*KEYS, *BAR_COLUMNS]
        with transient_parquet_tables():
            bars = artifact_io.read_projected_frame(daily_path(self.root, date), columns, required=columns)
            daily = read_keyed_daily(self.pv_root, date, ["pre_close"]).set_index("ts_code")
        if (bars[list(KEYS)].isna().any().any() or not bars.trade_date.eq(date).all()
                or bars.duplicated(["ts_code", "bar_index"]).any()
                or not bars.bar_index.isin(range(self.steps)).all()):
            raise ValueError(f"invalid 15-minute bar keys on {date}")
        complete = bars.groupby("ts_code", sort=False).ts_code.transform("size").eq(self.steps)
        ordered = bars.loc[complete].sort_values(["ts_code", "bar_index"])
        symbols = pd.Index(ordered.ts_code.iloc[::self.steps], name="ts_code")
        values = ordered[list(BAR_COLUMNS)].to_numpy(dtype=np.float32, copy=True).reshape(
            len(symbols), self.steps, len(BAR_COLUMNS))
        reference = np.empty(values.shape[:2], dtype=np.float32)
        reference[:, 0] = daily.pre_close.reindex(symbols).to_numpy(dtype=np.float32, na_value=np.nan)
        reference[:, 1:] = values[:, :-1, 3]
        valid = (np.isfinite(values).all(axis=(1, 2)) & (values[:, :, :4] > 0).all(axis=(1, 2))
                 & (values[:, :, 4:] >= 0).all(axis=(1, 2))
                 & (np.isfinite(reference) & (reference > 0)).all(axis=1))
        values, reference, symbols = values[valid], reference[valid], symbols[valid]
        if len(symbols):
            values[:, :, :4] /= reference[:, :, None]
            values[:, :, :4] -= 1
            window_zscore(values, 1, self.eps)
        values = zscore_observed(values.reshape(len(symbols), len(self.columns)))
        return pd.DataFrame(values, index=symbols, columns=self.columns, copy=False)


class GruWlsInputs(_FlowHistory):
    # The bundle holds the union. Each branch prepares the rows it can encode.
    prewarm_bundle_rows = False

    def __init__(self, config):
        params = config.model.params
        inputs = config.features.params
        super().__init__(config.features.root, params["sequence_length"])
        self.bars = _BarHistory(config.data_root / inputs["bars_root"], config.output.base_root,
                                self.length, inputs["bars_per_day"], params["eps"])
        self.barra_root = config.data_root / inputs["barra_root"]
        self.barra_columns = list(inputs["barra_columns"])
        self.market_cap_root = config.data_root / inputs["market_cap_root"]
        self.market_cap_column = inputs["market_cap_column"]
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self._branches = {}

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.bars.set_calendar_dates(dates)

    @contextmanager
    def prefetch_targets(self, dates):
        with super().prefetch_targets(dates), self.bars.prefetch_targets(dates):
            yield

    def branch_symbols(self, date):
        if date not in self._branches:
            self._branches[date] = {
                "moneyflow": pd.Index(self.symbols(date)),
                "bar15m": pd.Index(self.bars.symbols(date)),
            }
        return self._branches[date]

    def close(self):
        super().close()
        self.bars.close()
        self._branches.clear()


class GruWlsProvider(DailySequenceProvider):
    def __init__(self, config):
        if config.features.columns != FLOW_COLUMNS:
            raise ValueError("GRU WLS requires the configured local money-flow ratio columns")
        super().__init__(GruWlsInputs(config))

    def load(self, trade_date):
        source = self.sequence
        branches = source.branch_symbols(trade_date)
        symbols = branches["moneyflow"].union(branches["bar15m"], sort=False)
        keys = pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})
        if keys.empty:
            return keys
        filters = source.filters if trade_date >= 20160101 else source.early_filters
        return filters.apply(source.universe.filter(keys, trade_date), trade_date)

    def dataset_identity(self):
        source = self.sequence
        return {"moneyflow": list(source.columns), "bars": list(BAR_COLUMNS),
                "bars_per_day": source.bars.steps, "barra_columns": source.barra_columns,
                "risk_weight": source.market_cap_column}
