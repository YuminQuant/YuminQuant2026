"""Point-in-time daily price, Barra and money-flow sequences for PatchStock."""
from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


OHLCV = ['open', 'high', 'low', 'close', 'vol']
FLOW_BUCKETS = ('sm', 'md', 'lg', 'elg')
FLOW_FIELDS = [f'{side}_{bucket}_amount' for side in ('buy', 'sell') for bucket in FLOW_BUCKETS]
FLOW_COLUMNS = [f'{feature}_{bucket}' for feature in ('imbalance', 'share') for bucket in FLOW_BUCKETS]


def _flow_values(amounts):
    buy, sell = np.split(amounts, 2, axis=1)
    turnover = buy + sell
    total = turnover.sum(axis=1, keepdims=True)
    imbalance = np.divide(buy - sell, turnover, out=np.zeros_like(turnover), where=turnover > 0)
    shares = np.divide(turnover, total, out=np.zeros_like(turnover), where=total > 0)
    return np.concatenate((imbalance, shares), axis=1).astype(np.float32)


class MoneyFlowHistory(DailyTensorSequence):
    def __init__(self, root, length):
        super().__init__(root, FLOW_COLUMNS, (len(FLOW_COLUMNS),), length=length)

    def _load_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, FLOW_FIELDS).set_index('ts_code')
        amounts = frame[FLOW_FIELDS].to_numpy(dtype=np.float64, na_value=np.nan)
        present = np.isfinite(amounts).all(axis=1) & (amounts >= 0).all(axis=1)
        return pd.DataFrame(_flow_values(amounts[present]), index=frame.index[present], columns=self.columns)


def _window_zscore(values, axes, eps):
    mean = values.mean(axis=axes, keepdims=True, dtype=np.float64)
    std = values.std(axis=axes, keepdims=True, dtype=np.float64)
    np.subtract(values, mean, out=values)
    np.divide(values, np.where(std > eps, std, 1.0), out=values)
    # Constant/near-constant series contribute no standardized signal.
    np.copyto(values, 0, where=std <= eps)


class PatchStockHistory(DailyTensorSequence):
    def __init__(self, config):
        params = config.features.params
        self.barra_columns = list(params['barra_columns'])
        if len(self.barra_columns) != 9 or len(set(self.barra_columns)) != 9:
            raise ValueError('PatchStock requires nine distinct CNE6 style columns')
        columns = [*OHLCV, *self.barra_columns]
        super().__init__(config.features.root, columns, (len(columns),), length=params['sequence_length'])
        self.barra_root = config.data_root / 'barra' / 'stock' / 'daily' / 'CNE6'
        self.adj_root = self.root.parent / 'adj_factor'
        self.flow = MoneyFlowHistory(self.root.parent / 'moneyflow', params['flow_length'])
        self.start = params['history_start_date']
        self.eps = config.model.params['eps']

    def set_calendar_dates(self, dates):
        eligible = [date for date in dates if date >= self.start]
        super().set_calendar_dates(eligible)
        self.flow.set_calendar_dates(eligible)

    @contextmanager
    def prefetch_targets(self, dates):
        eligible = [date for date in dates if self.positions.get(date, -1) + 1 >= self.length]
        with ExitStack() as stack:
            stack.enter_context(super().prefetch_targets(eligible))
            stack.enter_context(self.flow.prefetch_targets(eligible))
            yield

    def _load_day(self, date):
        with transient_parquet_tables():
            price = read_keyed_daily(self.root, date, OHLCV).set_index('ts_code')
            adj = read_keyed_daily(self.adj_root, date, ['adj_factor']).set_index('ts_code')
            barra = read_keyed_daily(self.barra_root, date, self.barra_columns).set_index('ts_code')
        risk_raw = barra[self.barra_columns].to_numpy(dtype=np.float64, na_value=np.nan)
        present = np.isfinite(risk_raw).any(axis=1)
        risk = pd.DataFrame(zscore_observed(risk_raw[present]), index=barra.index[present], columns=self.barra_columns)
        symbols = price.index.intersection(risk.index, sort=False)
        market = price.loc[symbols, OHLCV].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        adjustment = adj.adj_factor.reindex(symbols).to_numpy(dtype=np.float64, na_value=np.nan)
        valid = (np.isfinite(market).all(axis=1) & (market[:, :4] > 0).all(axis=1) & (market[:, 4] >= 0)
                 & np.isfinite(adjustment) & (adjustment > 0))
        market[:, :4] *= adjustment[:, None]
        symbols = symbols[valid]
        values = np.concatenate((market[valid].astype(np.float32), risk.loc[symbols].to_numpy()), axis=1)
        return pd.DataFrame(values, index=symbols, columns=self.columns, copy=False)

    def eligible(self, date):
        if self.positions.get(date, -1) + 1 < self.length:
            return []
        market = pd.Index(self.symbols(date))
        return market.intersection(self.flow.symbols(date), sort=False).tolist()

    def inputs(self, date, symbols):
        daily = self.get(date, symbols)
        market = np.ascontiguousarray(daily[:, :, :len(OHLCV)])
        barra = np.ascontiguousarray(daily[:, :, len(OHLCV):])
        flow = self.flow.get(date, symbols)
        _window_zscore(market[:, :, :4], (1, 2), self.eps)
        _window_zscore(market[:, :, 4:], 1, self.eps)
        _window_zscore(flow, 1, self.eps)
        return barra, market, flow

    def close(self):
        super().close()
        self.flow.close()


class PatchStockProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(PatchStockHistory(config))
        self.filters = TradeFilters(config.filters, config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)

    def load(self, trade_date):
        symbols = self.sequence.eligible(trade_date)
        frame = pd.DataFrame({'trade_date': trade_date, 'ts_code': symbols})
        return self.filters.apply(self.universe.filter(frame, trade_date), trade_date) if symbols else frame

    def dataset_identity(self):
        return {'kind': 'patchstock_daily_flow_v1', 'ohlcv': OHLCV, 'flow_columns': FLOW_COLUMNS,
                'price_normalization': 'adjusted_shared_ohlc_window_zscore_and_separate_volume',
                'risk_normalization': 'daily_cross_section_zscore_observed_then_zero',
                'flow_normalization': 'bucket_imbalance_and_share_then_stock_window_zscore',
                'stock_membership': 'complete_history_intersection_and_target_date_filters'}
