"""Daily input windows for Kaiyuan's two DBD-GRU factors."""
from contextlib import closing, contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


DBD_COLUMNS = {
    "amplitude": ["adjusted_close", "amplitude"],
    "act": ["adjusted_return", "small_order_imbalance"],
}


class DbdHistory(DailyTensorSequence):
    prewarm_bundle_rows = False

    def __init__(self, config):
        inputs = config.features.params
        self.kind = str(inputs["kind"])
        columns = DBD_COLUMNS.get(self.kind)
        if columns is None or config.features.columns != columns:
            raise ValueError("invalid DBD input kind or columns")
        super().__init__(config.features.root, columns, (len(columns),), length=config.model.params["sequence_length"])
        self.adj_root = config.data_root / "chn_stock_data/daily/adj_factor"
        self.flow_root = config.data_root / "chn_stock_data/daily/moneyflow"
        self._cuts = {}

    def window_dates(self, date):
        dates = super().window_dates(date)
        return dates if dates and (self.kind != "act" or self.positions[dates[0]] > 0) else []

    def _previous(self, date):
        return self.dates[self.positions[date] - 1]

    def _prices(self, date):
        def load():
            with transient_parquet_tables():
                pv = read_keyed_daily(self.root, date, ["close", "high", "low"]).set_index("ts_code")
                adjustment = read_keyed_daily(self.adj_root, date, ["adj_factor"]).set_index("ts_code")
            close, high, low = pv[["close", "high", "low"]].to_numpy(dtype=np.float64, na_value=np.nan).T
            factor = adjustment.adj_factor.reindex(pv.index).to_numpy(dtype=np.float64, na_value=np.nan)
            valid_close = np.isfinite(close) & (close > 0) & np.isfinite(factor) & (factor > 0)
            adjusted = np.multiply(close, factor, out=np.full(len(pv), np.nan), where=valid_close)
            valid_range = np.isfinite(high) & np.isfinite(low) & (low > 0) & (high >= low)
            amplitude = np.divide(high, low, out=np.full(len(pv), np.nan), where=valid_range) - 1
            return pd.DataFrame({"adjusted_close": adjusted, "amplitude": amplitude}, index=pv.index)

        return shared_prediction_day(("dbd_prices", self.root, self.adj_root, date), load)

    def _small_order(self, date, stocks):
        names = ["buy_sm_amount", "sell_sm_amount"]
        with transient_parquet_tables():
            flow = read_keyed_daily(self.flow_root, date, names).set_index("ts_code")
        buy, sell = flow[names].reindex(stocks).to_numpy(dtype=np.float64, na_value=np.nan).T
        total = buy + sell
        valid = np.isfinite(total) & (total > 0) & (buy >= 0) & (sell >= 0)
        return np.divide(buy - sell, total, out=np.full(len(stocks), np.nan), where=valid)

    def _observations(self, prices, previous=None, small_order=None):
        if self.kind == "amplitude":
            values = prices[self.columns].to_numpy(copy=False)
        else:
            before = previous.adjusted_close.reindex(prices.index).to_numpy()
            after = prices.adjusted_close.to_numpy()
            returns = np.divide(after, before, out=np.full(len(prices), np.nan),
                                where=np.isfinite(before) & (before > 0)) - 1
            values = np.column_stack((returns, small_order))
        values = values.astype(np.float32)
        valid = np.isfinite(values).all(axis=1)
        if self.kind == "amplitude":
            valid &= values[:, 0] > 0
        return pd.DataFrame(values[valid], index=prices.index[valid], columns=self.columns, copy=False)

    def _load_day(self, date):
        prices = self._prices(date)
        previous = self._prices(self._previous(date)) if self.kind == "act" else None
        flow = self._small_order(date, prices.index) if self.kind == "act" else None
        return self._observations(prices, previous, flow)

    def _read_in_order(self, missing):
        acts = self.kind == "act"
        prices_needed = set(missing)
        if acts:
            prices_needed.update(self._previous(date) for date in missing)
        dates = sorted(prices_needed)

        def load(date):
            prices = self._prices(date)
            if acts and date in missing:
                small_order = self._small_order(date, prices.index)
                return prices, small_order
            return prices, None

        previous = None
        with closing(artifact_io.ordered_io_map(load, dates, root=self.root)) as reads:
            for date, (prices, small_order) in zip(dates, reads):
                if date in missing:
                    yield date, self._observations(prices, previous, small_order)
                previous = prices

    @contextmanager
    def prefetch_targets(self, dates):
        if list(dates) != sorted(dates):
            yield
            return
        missing = {day for date in dates for day in self.window_dates(date) if day not in self.cache}
        with closing(self._read_in_order(missing)) as reads:
            self._prefetched = reads
            try:
                yield
            finally:
                self._prefetched = None

    def prepare_cut(self, date, symbols):
        plan = self.prepare_window(date, symbols)
        a = np.column_stack([self.daily_values(day)[rows, 0] for day, rows in plan])
        high = a > np.median(a, axis=1, keepdims=True)
        usable = high.any(axis=1)
        self._cuts[date] = pd.Index(symbols)[usable], high[usable]
        return usable

    def masked_inputs(self, date, symbols):
        values = self.get(date, symbols)
        eligible, high = self._cuts[date]
        selected = eligible.get_indexer(symbols)
        if (selected < 0).any():
            raise ValueError(f"invalid DBD stock alignment on {date}")
        high = high[selected, :, None]
        if self.kind == "amplitude":
            prices = values[:, :, 0]
            prices /= prices[:, -1:].copy()
            prices -= 1
        return np.stack((np.where(high, values, 0), np.where(high, 0, values)), axis=1)

    def close(self):
        super().close()
        self._cuts.clear()


class DbdProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(DbdHistory(config))
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)

    def load(self, trade_date):
        frame = super().load(trade_date)
        if frame.empty:
            return frame
        filters = self.filters if trade_date >= 20160101 else self.early_filters
        frame = filters.apply(self.universe.filter(frame, trade_date), trade_date)
        if frame.empty:
            return frame
        return frame.loc[self.sequence.prepare_cut(trade_date, frame.ts_code)]

    def dataset_identity(self):
        return {"kind": self.sequence.kind, "columns": self.feature_columns,
                "cut": "strict_above_window_median", "price": "adjusted_close"}
