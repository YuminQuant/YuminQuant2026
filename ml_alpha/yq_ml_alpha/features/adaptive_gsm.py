"""GSM risk inputs and point-in-time broad-market regimes."""
from contextlib import closing

import numpy as np
import pandas as pd

from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.gsm_alpha import DEFINITION_VERSION
from yq_ml_alpha.features.gsm_risk import GsmRiskHistory
from yq_ml_alpha.features.regime_sampling import plan_regime_split as _plan_regime_split
from yq_ml_alpha.output import artifact_io


STATES = ('up_high', 'up_low', 'flat_high', 'flat_low', 'down_high', 'down_low')
INDEX_COLUMNS = ['trade_date', 'close', 'pre_close']


class IndexMarket:
    def __init__(self, root, params):
        self.root = root / 'index_data' / 'daily' / params['market_index'].replace('.', '_')
        self.lookback = params['market_lookback']
        self.trend_threshold = params['trend_threshold']
        self.volatility_threshold = params['volatility_threshold']
        self.years = {}

    def _year(self, year):
        if year not in self.years:
            self.years[year] = self._read_year(year)
        return self.years[year]

    def _read_year(self, year):
        path = self.root / f'{year}.parquet'
        if artifact_io.exists(path):
            return artifact_io.read_parquet(path, columns=INDEX_COLUMNS)
        paths = sorted(artifact_io.glob(self.root / str(year), '*.parquet'))
        if not paths:
            return pd.DataFrame(columns=INDEX_COLUMNS, dtype=np.float64)
        with closing(artifact_io.ordered_io_map(
            lambda day: artifact_io.read_parquet(day, columns=INDEX_COLUMNS), paths, root=self.root,
        )) as reads:
            return pd.concat(reads, ignore_index=True)

    def metrics(self, calendar_dates, start, end):
        dates = np.asarray(calendar_dates, dtype=np.int64)
        left, right = dates.searchsorted([start, end], side='left')
        if right < len(dates) and dates[right] == end:
            right += 1
        sessions = dates[max(0, left - self.lookback + 1):right]
        years = np.unique(sessions // 10000)
        if not len(years):
            raise ValueError(f'no trading dates for market index {self.root} between {start} and {end}')
        frames = [frame for year in years if not (frame := self._year(int(year))).empty]
        if not frames:
            raise ValueError(f'no observations for market index {self.root} between {start} and {end}')
        source = pd.concat(frames, ignore_index=True)
        source = source.loc[source.trade_date.isin(sessions)].set_index('trade_date').sort_index()
        if source.index.has_duplicates:
            raise ValueError(f'duplicate market index dates in {self.root}')
        aligned = source.reindex(sessions)
        close, previous = aligned[['close', 'pre_close']].to_numpy(dtype=np.float64).T
        observed = np.isfinite(close) & (close > 0) & np.isfinite(previous) & (previous > 0)
        if observed.any():
            first = np.flatnonzero(observed)[0]
            missing = sessions[first:][~observed[first:]]
            if len(missing):
                raise ValueError(f'missing/invalid market index sessions in {self.root}: {missing[:8].tolist()}')
        values = pd.DataFrame(index=pd.Index(sessions, name='trade_date'), columns=['trend', 'volatility'], dtype=float)
        if len(sessions) >= self.lookback:
            x = np.arange(self.lookback, dtype=np.float64)
            x -= x.mean()
            prices = np.lib.stride_tricks.sliding_window_view(close, self.lookback)
            with np.errstate(divide='ignore', invalid='ignore'):
                trend = (prices @ x) * (100 / (x @ x)) / prices[:, 0]
                daily_returns = close / previous - 1
            daily_returns[~observed] = np.nan
            volatility = np.lib.stride_tricks.sliding_window_view(daily_returns, self.lookback).std(axis=1)
            values.iloc[self.lookback - 1:] = np.column_stack((trend, volatility))
        values = values.loc[start:end].dropna()
        trend, volatility = values.to_numpy().T
        direction = np.select([trend > self.trend_threshold, trend <= -self.trend_threshold], [0, 4], default=2)
        return values.assign(state=direction + (volatility <= self.volatility_threshold))


def _percentiles(values, reference):
    return np.column_stack([
        (column.searchsorted(values[:, i], 'left') + column.searchsorted(values[:, i], 'right')) / (2 * len(column))
        for i, column in enumerate(reference)
    ])


def market_geometry(metrics):
    values = metrics[['trend', 'volatility']].to_numpy()
    if not len(values):
        raise ValueError('no complete market regime observations in the training window')
    reference = np.sort(values, axis=0).T
    quantiles = _percentiles(values, reference)
    states = metrics.state.to_numpy()
    centers = [quantiles[states == i].mean(axis=0).tolist() if (states == i).any() else None
               for i in range(len(STATES))]
    return {'reference': reference.tolist(), 'centers': centers}


def regime_weights(values, reference, centers):
    valid = np.isfinite(centers).all(axis=1)
    weights = np.zeros(len(STATES))
    point = _percentiles(np.asarray(values).reshape(1, 2), reference)[0]
    distance = np.linalg.norm(centers[valid] - point, axis=1)
    exact = distance == 0
    influence = exact.astype(float) if exact.any() else 1 / distance
    weights[valid] = influence / influence.sum()
    return weights


def plan_regime_split(train, valid, states, params):
    return _plan_regime_split(train, valid, states, params, STATES)


class AdaptiveGsmHistory(GsmRiskHistory):
    def __init__(self, config):
        super().__init__(config)
        self.market = IndexMarket(config.data_root, config.features.params)
        self.prediction_end = config.dates.predict[1]
        self.prediction_markets = {}
        self.split = self.geometry = None

    def market_point(self, date):
        return self.prediction_markets[date]

    def prepare_market(self, dates):
        missing = [date for date in dates if date not in self.prediction_markets]
        if missing:
            years = {date // 10000 for date in missing}
            for year in sorted(years):
                # Read only once per active year; rolling features at T depend only on data through T.
                series = self.market.metrics(self.dates, year * 10000 + 101,
                                             min(year * 10000 + 1231, self.prediction_end))
                self.prediction_markets.update(zip(series.index, series[['trend', 'volatility']].to_numpy()))
        absent = [date for date in dates if date not in self.prediction_markets]
        if absent:
            raise ValueError(f'market index lacks complete regime observations on {absent[:8]}')


class AdaptiveGsmProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(AdaptiveGsmHistory(config))
        self.params = config.model.params

    def select_training_dates(self, window):
        source = self.sequence
        metrics = source.market.metrics(source.dates, window.training_start_date, window.training_cutoff_date)
        source.geometry = market_geometry(metrics)
        source.split = plan_regime_split(window.train_dates, window.valid_dates, metrics.state, self.params)
        return source.split.load_dates()

    def dataset_identity(self):
        return {'gsm_definition_version': DEFINITION_VERSION, 'branches': self.sequence.branches,
                'risk_normalization': 'eligible_section_zscore_zero_fill',
                'market_regime': 'asof_index_ols_trend_and_std_daily_returns'}
