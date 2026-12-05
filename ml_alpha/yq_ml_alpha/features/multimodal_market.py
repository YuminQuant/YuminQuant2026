"""Shared daily market history, weekly candles and the four aligned model inputs."""

from __future__ import annotations

from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import BarTensorWindow, _feature_columns
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.kline_coordinates import (
    CHART_DAYS,
    COORDINATES,
    chart_coordinates,
)
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io


RAW = ("open", "high", "low", "close", "vol", "amount")
MARKET = ("open", "high", "low", "close", "vwap", "volume", "amount")
DAILY_FEATURES = (
    "open_relative",
    "high_relative",
    "low_relative",
    "close_relative",
    "vwap_relative",
    "log_volume",
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "overnight_return",
    "intraday_return",
    "high_low_range",
    "close_range_position",
    "volume_relative_5d",
    "volume_relative_20d",
    "amount_relative_5d",
    "amount_relative_20d",
)
MINUTE_FEATURES = (
    "open_close_return",
    "open_vwap_return",
    "vwap_close_return",
    "high_open_return",
    "low_open_return",
    "high_low_range",
    "close_range_position",
    "max_drawdown",
    "realized_variance",
    "up_variance",
    "down_variance",
    "bipower_variation",
    "jump_variance_share",
    "return_skew",
    "return_excess_kurtosis",
    "positive_minute_share",
    "flat_minute_share",
    "log_volume",
    "log_amount",
    "active_minute_share",
    "top10_volume_share",
    "top10_amount_share",
    "volume_entropy",
    "amount_entropy",
    "volume_hhi",
    "return_volume_corr",
    "return_amount_corr",
    "abs_return_volume_corr",
    "abs_return_amount_corr",
    "amount_weighted_return",
    "amount_weighted_abs_return",
    "up_volume_share",
    "down_volume_share",
    "am_first_return",
    "am_first_volatility",
    "am_first_volume_share",
    "am_first_amount_share",
    "am_last_return",
    "am_last_volatility",
    "am_last_volume_share",
    "am_last_amount_share",
    "pm_first_return",
    "pm_first_volatility",
    "pm_first_volume_share",
    "pm_first_amount_share",
    "pm_last_return",
    "pm_last_volatility",
    "pm_last_volume_share",
    "pm_last_amount_share",
    "return_lag1_corr",
    "return_flip_share",
    "max_minute_return",
    "min_minute_return",
    "rv5_rv1_ratio",
    "below_running_high_share",
)
BRANCH_WIDTHS = (
    len(MINUTE_FEATURES),
    len(DAILY_FEATURES),
    len(COORDINATES),
    len(COORDINATES),
)
FEATURES = (
    *MINUTE_FEATURES,
    *("daily_" + name for name in DAILY_FEATURES),
    *("day_chart_" + name for name in COORDINATES),
    *("week_chart_" + name for name in COORDINATES),
)


def _divide(value, base):
    return np.divide(
        value,
        base,
        out=np.full(np.broadcast_shapes(np.shape(value), np.shape(base)), np.nan),
        where=base > 0,
    )


def daily_features(bars):
    """Compute the 21 features at the last session of a 21-session window."""
    close = bars[:, :, 3]
    current = bars[:, -1]
    log_volume = np.log1p(current[:, 5])
    prices = _divide(current[:, :5], close[:, :-1].mean(axis=1, keepdims=True))
    returns = close[:, 1:] / close[:, :-1] - 1
    horizons = [close[:, -1] / close[:, -1 - lag] - 1 for lag in (1, 5, 10, 20)]
    vols = [returns[:, -lag:].std(axis=1) for lag in (5, 10, 20)]
    opening, high, low, closing = current[:, :4].T
    activities = [
        _divide(current[:, col], bars[:, -lag - 1 : -1, col].mean(axis=1))
        for col in (5, 6)
        for lag in (5, 20)
    ]
    return np.column_stack(
        (
            prices,
            log_volume,
            *horizons,
            *vols,
            opening / close[:, -2] - 1,
            closing / opening - 1,
            high / low - 1,
            _divide(closing - low, high - low),
            *activities,
        )
    )


class _MarketHistory(DailyTensorSequence):
    daily_array_dtype = np.dtype("float64")

    def _load_day(self, date):
        prices = read_keyed_daily(self.root, date, RAW).set_index("ts_code")
        factors = read_keyed_daily(
            self.root.parent / "adj_factor", date, ["adj_factor"]
        ).set_index("ts_code")
        adj = factors.adj_factor.reindex(prices.index).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        raw = prices[list(RAW)].to_numpy(dtype=np.float64, na_value=np.nan)
        ohlc = raw[:, :4] * adj[:, None]
        volume, amount = raw[:, 4:].T
        vwap = _divide(amount * 10, volume) * adj
        valid = (
            np.isfinite(adj)
            & (adj > 0)
            & np.isfinite(ohlc).all(axis=1)
            & (ohlc > 0).all(axis=1)
            & np.isfinite(volume)
            & np.isfinite(amount)
            & (volume >= 0)
            & (amount >= 0)
        )
        return pd.DataFrame(
            np.column_stack((ohlc, vwap, volume, amount))[valid],
            index=prices.index[valid],
            columns=MARKET,
        )


class _IntradayHistory(DailyTensorSequence):
    def _load_day(self, date):
        frame = read_keyed_daily(self.root, date, MINUTE_FEATURES).set_index("ts_code")
        values = frame[list(MINUTE_FEATURES)].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        return pd.DataFrame(
            zscore_observed(values, mad5=True),
            index=frame.index,
            columns=MINUTE_FEATURES,
        )


def completed_trading_weeks(dates):
    """Index weeks by their final exchange session, including shortened weeks."""
    stamps = pd.to_datetime([str(day) for day in dates], format="%Y%m%d")
    by_week = [
        list(rows)
        for _, rows in groupby(
            zip(stamps.to_period("W-FRI"), dates), key=lambda row: row[0]
        )
    ]
    # A later week proves the last observed session of a holiday-shortened week.
    return {week[-1][1]: [date for _, date in week] for week in by_week[:-1]}


class MultimodalMarketProvider(FeatureProvider):
    filter_history_st = False

    def __init__(self, config):
        self.root = Path(config.features.root)
        params = config.features.params
        self.day_sessions = CHART_DAYS + int(params["daily_chart_warmup"])
        self.week_sessions = CHART_DAYS + int(params["weekly_chart_warmup"])
        self.macd = tuple(
            int(params[key]) for key in ("macd_fast", "macd_slow", "macd_signal")
        )
        fast, slow, signal = self.macd
        if (
            not 0 < fast < slow
            or signal < 1
            or min(self.day_sessions, self.week_sessions) < CHART_DAYS + slow + signal
        ):
            raise ValueError(
                "multimodal chart input requires valid MACD periods and warmup"
            )
        self.lookback_sessions = self.day_sessions
        self.market = _MarketHistory(self.root, MARKET, (len(MARKET),), CHART_DAYS)
        minute_root = config.data_root / params["intraday_root"]
        self.minute = _IntradayHistory(
            minute_root, MINUTE_FEATURES, (len(MINUTE_FEATURES),), CHART_DAYS
        )
        self.daily = DailyTensorSequence(
            self.root, DAILY_FEATURES, (len(DAILY_FEATURES),), CHART_DAYS
        )
        self.week = DailyTensorSequence(
            self.root, MARKET, (len(MARKET),), self.week_sessions
        )
        self.week.daily_array_dtype = np.dtype("float64")
        self.stock_path = config.data_root / "chn_stock_data/info/stock_basic.parquet"
        self.listings = None
        self.week_charts = {}
        self.feature_columns = _feature_columns(list(FEATURES), CHART_DAYS)

    def set_calendar_dates(self, dates):
        for series in (self.market, self.minute, self.daily):
            series.set_calendar_dates(dates)
        self.weeks = completed_trading_weeks(dates)
        self.week_ends = list(self.weeks)
        self.week.set_calendar_dates(self.week_ends)

    def _plan(self, date):
        dates = self.market.dates
        end = self.market.positions[date] + 1
        week_end = bisect_right(self.week_ends, date)
        if (
            end < max(self.day_sessions, 2 * CHART_DAYS)
            or week_end < self.week_sessions
        ):
            return None
        weeks = self.week_ends[week_end - self.week_sessions : week_end]
        first_week = self.market.positions[self.weeks[weeks[0]][0]]
        start = min(first_week, end - max(self.day_sessions, 2 * CHART_DAYS))
        return dates[start:end], dates[end - CHART_DAYS : end], weeks

    def required_history_dates(self, dates):
        plan = self._plan(dates[-1]) if dates else None
        return [] if plan is None else plan[0]

    @contextmanager
    def prefetch_target_sessions(self, dates):
        plans = [plan for date in dates if (plan := self._plan(date)) is not None]
        with ExitStack() as stack:
            daily = sorted({day for plan in plans for day in plan[0]})
            intraday = sorted({day for plan in plans for day in plan[1]})
            stack.enter_context(self.market.prefetch_sources(daily))
            stack.enter_context(self.minute.prefetch_sources(intraday))
            yield

    def _normalized_day(self, date):
        if date in self.daily.cache:
            return self.daily.day(date)
        end = self.market.positions[date] + 1
        sources = self.market.dates[end - 21 : end]
        symbols = self.market.day(date).index
        bars = self.market.align_days(sources, symbols)
        all_valid = np.isfinite(bars[:, :, [0, 1, 2, 3, 5, 6]]).all(axis=(1, 2))
        values = daily_features(bars[all_valid])
        frame = pd.DataFrame(
            zscore_observed(values, mad5=True),
            index=symbols[all_valid],
            columns=DAILY_FEATURES,
        )
        return self.daily._remember(date, frame)

    def _week_bar(self, date):
        if date in self.week.cache:
            return
        pieces = [self.market.day(day) for day in self.weeks[date]]
        bars = pd.concat([part.loc[part.volume > 0] for part in pieces])
        grouped = bars.groupby(level=0, sort=True).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            amount=("amount", "sum"),
        )
        # Weekly chart reads adjusted OHLC and original volume only.
        grouped["vwap"] = np.nan
        self.week._remember(date, grouped[list(MARKET)].astype(np.float64))

    def _weekly_chart(self, weeks):
        date = weeks[-1]
        if date not in self.week_charts:
            for day in weeks:
                self._week_bar(day)
            stocks = self.week.day(date).index
            keep, coords = chart_coordinates(
                self.week.align_days(weeks, stocks), self.macd
            )
            self.week_charts[date] = (stocks[keep], coords)
        return self.week_charts[date]

    def _listed(self, symbols, date):
        if self.listings is None:
            columns = ["ts_code", "list_date", "delist_date"]
            frame = artifact_io.read_projected_frame(
                self.stock_path, columns, required=columns
            ).set_index("ts_code")
            self.listings = frame[columns[1:]].apply(pd.to_numeric, errors="coerce")
        shares = self.listings.reindex(symbols)
        cutoff = int(
            (pd.Timestamp(str(date)) - pd.DateOffset(years=1)).strftime("%Y%m%d")
        )
        keep = shares.list_date.le(cutoff) & (
            shares.delist_date.isna() | shares.delist_date.gt(date)
        )
        return symbols[keep.to_numpy(dtype=bool, na_value=False)]

    def empty_tensor_window(self, trade_date=None):
        values = np.empty((0, CHART_DAYS, len(FEATURES)), dtype=np.float32)
        return BarTensorWindow(
            pd.DataFrame(columns=["trade_date", "ts_code"]),
            {"bar": values},
            {"bar": self.feature_columns},
        )

    def load(self, trade_date):
        raise NotImplementedError(
            "multimodal inputs require calendar-aware tensor loading"
        )

    def load_window_tensor(
        self,
        trade_date,
        history_dates,
        *,
        exclude_bj=False,
        st_symbols_by_date=None,
        progress=None,
    ):
        plan = self._plan(trade_date)
        if plan is None:
            return self.empty_tensor_window(trade_date)
        days, features, weeks = plan
        for _ in self.market._days(days):
            pass
        for _ in self.minute._days(features):
            pass
        stocks = self._listed(self.market.day(trade_date).index, trade_date)
        if exclude_bj:
            stocks = stocks[~stocks.str.endswith(".BJ")]
        for day in features:
            stocks = stocks.intersection(self.minute.day(day).index, sort=False)
            stocks = stocks.intersection(self._normalized_day(day).index, sort=False)
        weekly_names, weekly_coords = self._weekly_chart(weeks)
        stocks = stocks.intersection(weekly_names, sort=False)
        chart_days = days[-self.day_sessions :]
        keep, day_coords = chart_coordinates(
            self.market.align_days(chart_days, stocks), self.macd
        )
        stocks = stocks[keep]
        if stocks.empty:
            return self.empty_tensor_window(trade_date)
        values = np.concatenate(
            (
                self.minute.align_days(features, stocks),
                self.daily.align_days(features, stocks),
                day_coords,
                weekly_coords[weekly_names.get_indexer(stocks)],
            ),
            axis=2,
        )
        frame = pd.DataFrame({"trade_date": trade_date, "ts_code": stocks})
        return BarTensorWindow(frame, {"bar": values}, {"bar": self.feature_columns})

    def dataset_identity(self):
        return {
            "multimodal_features_version": 1,
            "weekly_clock": "completed_exchange_week",
            "minute_columns": MINUTE_FEATURES,
        }

    def close(self):
        for sequence in (self.market, self.minute, self.daily, self.week):
            sequence.close()
        self.week_charts.clear()
