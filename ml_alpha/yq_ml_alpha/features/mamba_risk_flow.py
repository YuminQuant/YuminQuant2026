"""Shared daily inputs for the two Mamba holding-period experts."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.graph_inputs import normalized_csr
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.moneyflow import FLOW_COLUMNS, MoneyFlowHistory
from yq_ml_alpha.features.transforms import window_zscore, zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


LOGSIG = [f'logsig_{i:04d}' for i in range(1, 830)]
MOMENTS = ['price_mean', 'price_std', 'volume_mean', 'volume_std']


def coordinate_degrees():
    # The Rust standard Lyndon brackets use this length/lexicographic order.
    return [(size - word.count(4), word.count(4)) for size in range(1, 6)
            for word in product(range(5), repeat=size)
            if all(word < word[i:] + word[:i] for i in range(1, size))]


@dataclass(frozen=True)
class StockInputs:
    days: tuple
    rows: tuple
    scales: np.ndarray
    flow: np.ndarray

    def blocks(self, size):
        stocks = len(self.flow)
        for start in range(0, stocks, size):
            stop = min(start + size, stocks)
            minute = np.empty((stop - start, len(self.days), len(LOGSIG)), dtype=np.float32)
            for step, (day, rows) in enumerate(zip(self.days, self.rows)):
                minute[:, step] = day[rows[start:stop]]
            yield minute, self.scales[start:stop], self.flow[start:stop]


def similarity_csr(close, threshold, block):
    """Binary Pearson edges on complete close histories, omitting self edges."""
    valid = np.isfinite(close).all(axis=1) & (close > 0).all(axis=1)
    returns = np.zeros((len(close), close.shape[1] - 1), dtype=np.float64)
    observed = close[valid].astype(np.float64)
    returns[valid] = observed[:, 1:] / observed[:, :-1] - 1
    returns -= returns.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(returns, axis=1, keepdims=True)
    np.divide(returns, norm, out=returns, where=norm > 0)
    offsets = np.zeros(len(close) + 1, dtype=np.int32)
    neighbors = []
    for start in range(0, len(close), block):
        stop = min(start + block, len(close))
        hits = returns[start:stop] @ returns.T > threshold
        hits[np.arange(stop - start), np.arange(start, stop)] = False
        offsets[start + 1:stop + 1] = hits.sum(axis=1, dtype=np.int32)
        neighbors.append(np.nonzero(hits)[1].astype(np.int32))
    np.cumsum(offsets, out=offsets)
    return offsets, np.concatenate(neighbors) if neighbors else np.empty(0, dtype=np.int32)


class AdjustedCloseHistory(DailyTensorSequence):
    def __init__(self, root, length):
        super().__init__(root / 'pv', ['close'], (1,), length=length)
        self.adj_root = root / 'adj_factor'

    def _load_day(self, date):
        with transient_parquet_tables():
            prices = read_keyed_daily(self.root, date, ['close']).set_index('ts_code')
            adj = read_keyed_daily(self.adj_root, date, ['adj_factor']).set_index('ts_code')
        close = prices.close.to_numpy(dtype=np.float64, na_value=np.nan)
        adj = adj.adj_factor.reindex(prices.index).to_numpy(dtype=np.float64, na_value=np.nan)
        valid = np.isfinite(close) & np.isfinite(adj) & (close > 0) & (adj > 0)
        return pd.DataFrame({'close': (close[valid] * adj[valid]).astype(np.float32)}, index=prices.index[valid])

    def aligned(self, date, symbols):
        days = self.window_dates(date)
        if len(days) != self.length:
            raise ValueError(f'Mamba risk graph lacks adjusted price warm-up on {date}')
        for _ in self._days(days):
            pass
        ids = np.fromiter((self._symbol_ids.get(code, -1) for code in symbols), dtype=np.intp, count=len(symbols))
        result = np.full((len(symbols), len(days)), np.nan, dtype=np.float32)
        for index, day in enumerate(days):
            rows = self._daily_rows[day]
            requested = np.flatnonzero((ids >= 0) & (ids < len(rows)))
            positions = rows[ids[requested]]
            valid = positions >= 0
            result[requested[valid], index] = self._arrays[day][positions[valid], 0]
        return result


class MambaRiskFlowHistory(DailyTensorSequence):
    def __init__(self, config):
        params = config.features.params
        super().__init__(config.features.root, LOGSIG, (len(LOGSIG),), length=params['sequence_length'])
        root = config.data_root / 'chn_stock_data' / 'daily'
        self.include_flow = params['include_flow']
        self.flow = MoneyFlowHistory(root / 'moneyflow', self.length)
        self.close_history = AdjustedCloseHistory(root, params['correlation_history'] + 1)
        self.threshold = params['correlation_threshold']
        self.graph_block = params['correlation_block_size']
        self.barra_columns = list(params['barra_columns'])
        self.barra_root = config.data_root / 'barra' / 'stock' / 'daily' / 'CNE6'
        self.industry_path = config.data_root / 'index_data' / 'member_sw' / 'sw_members.parquet'
        self.industry = None
        self.moments = {}
        self.eps = config.model.params['eps']

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.close_history.set_calendar_dates(dates)
        self.flow.set_calendar_dates(dates)

    @contextmanager
    def prefetch_targets(self, dates):
        with ExitStack() as stack:
            stack.enter_context(super().prefetch_targets(dates))
            stack.enter_context(self.flow.prefetch_targets(dates))
            yield

    def _load_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, ['definition_version', *LOGSIG, *MOMENTS]).set_index('ts_code')
        if not frame.definition_version.eq(1).fillna(False).all():
            raise ValueError(f'unsupported minute OHLCV Logsig definition on {date}')
        values = frame[LOGSIG].to_numpy(dtype=np.float32, na_value=np.nan)
        moments = frame[MOMENTS].to_numpy(dtype=np.float64, na_value=np.nan).reshape(-1, 2, 2)
        if not np.isfinite(values).all() or not np.isfinite(moments).all() or (moments[..., 1] < 0).any():
            raise ValueError(f'invalid minute OHLCV Logsig values on {date}')
        return pd.DataFrame(values, index=frame.index, columns=self.columns, copy=False), moments

    def _remember(self, date, loaded):
        frame, self.moments[date] = loaded
        return super()._remember(date, frame)

    def eligible(self, date):
        symbols = self.symbols(date)
        if not self.window_dates(date):
            return symbols
        return pd.Index(symbols).intersection(self.flow.symbols(date), sort=False).tolist()

    def inputs(self, date, symbols):
        self.symbols(date)
        selected = self._symbols.get_indexer(symbols)
        if (selected < 0).any():
            raise ValueError(f'Mamba inputs lack complete minute history on {date}')
        dates = self.window_dates(date)
        rows = tuple(self._positions_by_day[day][selected] for day in dates)
        moments = np.stack([self.moments[day][idx] for day, idx in zip(dates, rows)], axis=1)
        means, std = moments[..., 0], moments[..., 1]
        # Both price and volume have equal per-day counts within their channel groups.
        centered = means - means.mean(axis=1, keepdims=True)
        window_std = np.sqrt((std**2 + centered**2).mean(axis=1, keepdims=True))
        scales = np.divide(std, window_std, out=np.zeros_like(std), where=window_std > self.eps)
        if not self.include_flow:
            flow = np.empty((len(symbols), self.length, 0), dtype=np.float32)
        else:
            flow = self.flow.get(date, symbols)
            window_zscore(flow, 1, self.eps)
        return StockInputs(tuple(self._arrays[day] for day in dates), rows, scales.astype(np.float32), flow)

    def _risk_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.barra_root, date, self.barra_columns)
        return frame.set_index('ts_code')[self.barra_columns]

    def risk_inputs(self, sections):
        import torch

        columns = ['ts_code', 'l1_code', 'in_date', 'out_date']
        if self.industry is None:
            frame = artifact_io.read_projected_frame(self.industry_path, columns, required=columns)
            self.industry = IndustryMembership(frame, sorted(frame.l1_code.dropna().unique()))
        dates = list(sections)
        with self.close_history.prefetch_targets(dates), closing(artifact_io.ordered_io_map(
            self._risk_day, dates, root=self.barra_root,
        )) as risk_days:
            for (date, symbols), risk in zip(sections.items(), risk_days):
                barra = risk.reindex(symbols).to_numpy(dtype=np.float32, na_value=np.nan)
                industry = self.industry.indices(symbols, date).astype(np.int32)
                close = self.close_history.aligned(date, symbols)
                offsets, columns = similarity_csr(close, self.threshold, self.graph_block)
                exposures = torch.from_numpy(zscore_observed(barra))
                groups = torch.from_numpy(industry).long() + 1
                graph = normalized_csr(torch.from_numpy(offsets), torch.from_numpy(columns), exposures.dtype)
                yield date, (exposures, groups, torch.bincount(groups) - 1, graph)

    def close(self):
        super().close()
        self.moments.clear()
        self.close_history.close()
        self.flow.close()
        self.industry = None


class MambaRiskFlowProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(MambaRiskFlowHistory(config))
        self.filters = TradeFilters(config.filters, config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)

    def load(self, trade_date):
        symbols = self.sequence.eligible(trade_date)
        frame = pd.DataFrame({'trade_date': trade_date, 'ts_code': symbols})
        return self.filters.apply(self.universe.filter(frame, trade_date), trade_date) if symbols else frame

    def dataset_identity(self):
        return {'kind': 'minute_ohlcv_logsig_four_bucket_flow_v1', 'logsig_definition_version': 1,
                'flow_columns': FLOW_COLUMNS if self.sequence.include_flow else [], 'industry': 'shenwan_level_one',
                'daily_logsig_scaling': 'rolling_shared_ohlc_and_log_volume_std'}
