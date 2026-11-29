"""GSM risk inputs and point-in-time broad-market regimes."""
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.gsm_alpha import DEFINITION_VERSION, GsmHistory
from yq_ml_alpha.features.transforms import zscore_observed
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


@dataclass
class RegimeSplit:
    base_train: list[int]
    base_valid: list[int]
    specialists: list[tuple[list[int], list[int]]]
    counts: dict

    def load_dates(self):
        train, valid = set(self.base_train), set(self.base_valid)
        for specialist_train, specialist_valid in self.specialists:
            train.update(specialist_train)
            valid.update(specialist_valid)
        # A backfilled validation date is in the settled training pool.
        supplemental = set().union(*(row['backfilled_dates'] for row in self.counts.values()))
        train.update(supplemental)
        return sorted(train), sorted(valid - supplemental)


def plan_regime_split(train, valid, states, params):
    """Keep the default date grid and add only as many dates as a state needs."""
    stride = params['sample_stride']
    base_train, base_valid = train[::stride], valid[::stride]
    train_grid, valid_grid = set(base_train), set(base_valid)
    min_train, min_valid = params['min_state_train_dates'], params['min_state_valid_dates']
    specialists, counts = [], {}
    for i, name in enumerate(STATES):
        all_train = [date for date in train if states.get(date) == i]
        all_valid = [date for date in valid if states.get(date) == i]
        train_sample = [date for date in all_train if date in train_grid]
        valid_sample = [date for date in all_valid if date in valid_grid]
        n_train, n_valid = len(train_sample), len(valid_sample)
        deficit = max(0, min_valid - len(all_valid))
        backfilled = []
        if (not deficit or params['allow_validation_backfill']) and len(all_train) >= min_train + deficit:
            if deficit:
                reserved = [d for d in reversed(all_train) if d not in train_grid]
                reserved.extend(d for d in reversed(all_train) if d in train_grid)
                backfilled = sorted(reserved[:deficit])
            held_out = set(backfilled)
            train_sample = _add_dates([d for d in train_sample if d not in held_out],
                                      [d for d in all_train if d not in held_out], min_train)
            valid_sample = _add_dates(valid_sample, all_valid, min_valid) + backfilled
        else:
            train_sample, valid_sample = [], []
        specialists.append((train_sample, sorted(valid_sample)))
        counts[name] = dict(train_daily=len(all_train), valid_daily=len(all_valid), train_default=n_train,
                            valid_default=n_valid, train_selected=len(train_sample), valid_selected=len(valid_sample),
                            backfilled_dates=backfilled, backfilled_seen_by_base=sum(d in train_grid for d in backfilled))
    return RegimeSplit(base_train, base_valid, specialists, counts)


def _add_dates(selected, candidates, minimum):
    needed = minimum - len(selected)
    if needed <= 0:
        return selected
    chosen = set(selected)
    remaining = [date for date in candidates if date not in chosen]
    count = min(needed, len(remaining))
    if not count:
        return selected
    # Spread additional dates across the available observations of this state.
    positions = (np.arange(count) * 2 + 1) * len(remaining) // (2 * count)
    return sorted([*selected, *(remaining[i] for i in positions)])


class AdaptiveGsmHistory(GsmHistory):
    def __init__(self, config):
        self.risk_columns = list(config.features.params['barra_columns'])
        if len(self.risk_columns) != 9 or len(set(self.risk_columns)) != 9:
            raise ValueError('adaptive GSM requires nine distinct Barra risk columns')
        super().__init__(config, extra_columns=self.risk_columns)
        if self.branches != ['5m', 'daily']:
            raise ValueError('adaptive GSM requires the minute and daily features')
        self.barra_root = config.data_root / 'barra' / 'stock' / 'daily' / 'CNE6'
        self.market = IndexMarket(config.data_root, config.features.params)
        self.prediction_end = config.dates.predict[1]
        self.prediction_markets = {}
        self.split = self.geometry = None

    def _load_day(self, date):
        gsm = super()._load_day(date)
        if gsm.empty:
            return gsm.reindex(columns=self.columns).astype(np.float32)
        barra = read_keyed_daily(self.barra_root, date, self.risk_columns).set_index('ts_code')
        raw = barra.reindex(gsm.index)[self.risk_columns].to_numpy(dtype=np.float64, na_value=np.nan)
        values = np.empty((len(gsm), len(self.columns)), dtype=np.float32)
        values[:, :len(self.gsm_columns)] = gsm.to_numpy(copy=False)
        values[:, len(self.gsm_columns):] = zscore_observed(raw)
        return pd.DataFrame(values, index=gsm.index, columns=self.columns, copy=False)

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
