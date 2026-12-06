"""Build GLZQ IPCA instruments from point-in-time stock data."""
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.quarterly_financial import load_formal_financial_events
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.quarterly_financial import FinancialQuarterlyIndex
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


COLUMNS = (
    "size", "book_to_market", "profitability", "investment", "momentum", "accruals",
    "market_beta", "cashflow_to_price", "earnings_to_price", "liquidity", "long_reversal",
    "quality", "residual_variance", "short_reversal", "earnings_surprise",
    "semibeta_up_up", "semibeta_down_down", "semibeta_up_down", "semibeta_down_up",
)
FINANCIAL_FIELDS = (
    "total_hldr_eqy_exc_min_int", "total_assets", "total_liab", "revenue", "oper_cost",
    "n_income_attr_p", "n_cashflow_act",
)


def _ratio(numerator, denominator):
    valid = np.isfinite(denominator) & (denominator > 0)
    shape = np.broadcast_shapes(numerator.shape, denominator.shape)
    return np.divide(numerator, denominator, out=np.full(shape, np.nan), where=valid)


def _ranks(values):
    values = pd.DataFrame(values).replace([np.inf, -np.inf], np.nan)
    ranks = values.rank(method="average").to_numpy(dtype=np.float32) / len(values) - 0.5
    return np.nan_to_num(ranks, copy=False, nan=0.0)


def _financial_instruments(quarters, market_cap):
    book, assets, liabilities, revenue, cost, profit, cashflow = np.moveaxis(quarters, -1, 0)
    gross_profit = (revenue[:, -4:] - cost[:, -4:]).sum(axis=1, dtype=np.float64)
    profit_ttm = profit[:, -4:].sum(axis=1, dtype=np.float64)
    cashflow_ttm = cashflow[:, -4:].sum(axis=1, dtype=np.float64)
    gross_profitability = _ratio(gross_profit, assets[:, -1])
    investment = _ratio(assets[:, -1], assets[:, -5]) - 1
    quality = _ranks(np.column_stack((
        gross_profitability, _ratio(profit_ttm, assets[:, -1]), -_ratio(liabilities[:, -1], assets[:, -1]),
    ))).mean(axis=1)
    quality[~np.isfinite(gross_profitability) & ~np.isfinite(profit_ttm) & ~np.isfinite(liabilities[:, -1])] = np.nan
    changes = profit[:, 4:].astype(np.float64) - profit[:, :-4]
    history = changes[:, :-1]
    count = np.isfinite(history).sum(axis=1)
    average = _ratio(np.nansum(history, axis=1), count)
    variance = _ratio(np.nansum((history - average[:, None]) ** 2, axis=1), count - 1)
    surprise = _ratio(changes[:, -1] - average, np.sqrt(variance))
    surprise[count < 4] = np.nan
    return (
        _ratio(book[:, -1], market_cap), gross_profitability, investment,
        _ratio(profit_ttm - cashflow_ttm, assets[:, -1]), _ratio(cashflow_ttm, market_cap),
        _ratio(profit_ttm, market_cap), quality, surprise,
    )


@dataclass(frozen=True)
class _MarketDay:
    prices: pd.Series
    amount: np.ndarray
    eligible: np.ndarray


class _RollingMarket:
    """Add and remove daily sufficient statistics on shared stock row numbers."""

    def __init__(self, days, sessions, min_observations):
        self.days = days
        self.sessions = sessions
        self.min_observations = min_observations
        self.rows = pd.Index([], dtype=object)
        self.totals = np.zeros((0, 11))
        self.members = {}

    def _contributions(self, position):
        today = self.days[position]
        previous = self.days.get(position - 1)
        if previous is None:
            return None
        returns = _ratio(today.prices.to_numpy(), previous.prices.reindex(today.prices.index).to_numpy()) - 1
        observed = np.isfinite(returns) & np.isfinite(today.amount) & (today.amount > 0)
        eligible = observed & today.eligible
        if not eligible.any():
            return None
        market = returns[eligible].mean()
        r = returns[observed]
        cross = r * market
        zeros = np.zeros_like(r)
        instruments = np.column_stack((
            np.ones_like(r), r, r * r, np.full_like(r, market), np.full_like(r, market * market), cross,
            np.where((r > 0) & (market > 0), cross, zeros),
            np.where((r < 0) & (market < 0), cross, zeros),
            np.where((r > 0) & (market < 0), cross, zeros),
            np.where((r < 0) & (market > 0), cross, zeros),
            np.abs(r) / today.amount[observed],
        ))
        symbols = today.prices.index[observed]
        rows = self.rows.get_indexer(symbols)
        missing = rows == -1
        if missing.any():
            new = symbols[missing]
            rows[missing] = np.arange(len(self.rows), len(self.rows) + len(new))
            self.rows = self.rows.append(new)
            self.totals = np.pad(self.totals, ((0, len(new)), (0, 0)))
        return rows, instruments

    def features(self, position, symbols):
        wanted = range(max(0, position - self.sessions + 1), position + 1)
        for old in list(self.members):
            if old not in wanted:
                daily = self.members.pop(old)
                if daily is not None:
                    rows, values = daily
                    self.totals[rows] -= values
        for day in wanted:
            if day not in self.members:
                daily = self.members[day] = self._contributions(day)
                if daily is not None:
                    rows, values = daily
                    self.totals[rows] += values
        rows = self.rows.get_indexer(symbols)
        totals = np.zeros((len(symbols), self.totals.shape[1]))
        totals[rows >= 0] = self.totals[rows[rows >= 0]]
        n, r, r2, m, m2, rm, *semi, amihud = totals.T
        market_var = m2 - _ratio(m * m, n)
        covariance = rm - _ratio(r * m, n)
        beta = _ratio(covariance, market_var)
        residual = np.maximum(0, _ratio(r2 - _ratio(r * r, n) - beta * covariance, n - 2))
        result = np.column_stack((beta, residual, -_ratio(amihud, n), _ratio(np.asarray(semi).T, m2[:, None])))
        result[n < self.min_observations] = np.nan
        return result


class IPCADailyProvider(FeatureProvider):
    applies_stock_filters = True

    def __init__(self, config):
        self.root = config.features.root
        self.data_root = config.data_root
        self.feature_columns = list(COLUMNS)
        if config.features.columns != self.feature_columns:
            raise ValueError("IPCA requires its 19 configured instruments in order")
        params = config.features.params
        self.market_start = int(params["market_history_start"])
        self.financial_start_year = int(params["financial_start_year"])
        self.skip_recent = int(params["skip_recent_sessions"])
        self.momentum_length = int(params["momentum_sessions"])
        self.reversal_length = int(params["long_reversal_sessions"])
        self.short_reversal = int(params["short_reversal_sessions"])
        self.risk_sessions = int(params["risk_sessions"])
        minimum = int(params["min_risk_observations"])
        if not (0 < self.skip_recent < self.momentum_length < self.reversal_length
                and self.short_reversal > 0 and 2 < minimum <= self.risk_sessions):
            raise ValueError("invalid IPCA rolling feature parameters")
        self.price_lags = {self.skip_recent, self.momentum_length, self.reversal_length, self.short_reversal}
        self.universe = Universe(config.universe.id, self.data_root)
        self.filters = TradeFilters(config.filters, self.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), self.data_root)
        self.days = {}
        self.snapshots = {}
        self.financial = None
        self.financial_events = None
        self.financial_loaded_until = self.financial_start_year - 1
        self.moments = _RollingMarket(self.days, self.risk_sessions, minimum)

    def set_calendar_dates(self, dates):
        self.dates = [date for date in dates if date >= self.market_start]
        self.positions = {date: index for index, date in enumerate(self.dates)}

    def dataset_identity(self):
        return {
            "source": "daily_pv_adj_basic_and_formal_financial_statements",
            "market_return": "equal_weight_positive_amount_eligible_stocks",
            "beta": "rolling_daily_market_beta",
            "liquidity": "negative_amihud",
            "quality": "gross_profitability_roa_negative_leverage",
            "financial_availability": "announced_strictly_before_feature_date",
            "missing": "zero_after_cross_section_rank",
        }

    def _market_day(self, position):
        date = self.dates[position]
        sibling = self.root.parent
        with transient_parquet_tables():
            pv = read_keyed_daily(self.root, date, ["close", "amount"])
            adjustment = read_keyed_daily(sibling / "adj_factor", date, ["adj_factor"]).set_index("ts_code")
            filters = self.early_filters if date < 20160101 else self.filters
            eligible = filters.apply(self.universe.filter(pv[["ts_code"]], date), date)
        symbols = pd.Index(pv.ts_code)
        close = pv.close.to_numpy(dtype=np.float64, na_value=np.nan)
        factor = adjustment.adj_factor.reindex(symbols).to_numpy(dtype=np.float64, na_value=np.nan)
        prices = np.where((close > 0) & (factor > 0), close * factor, np.nan)
        amount = pv.amount.to_numpy(dtype=np.float32, na_value=np.nan)
        return position, _MarketDay(pd.Series(prices, index=symbols), amount, symbols.isin(eligible.ts_code))

    def _market_cap(self, position):
        date = self.dates[position]
        with transient_parquet_tables():
            basic = read_keyed_daily(self.root.parent / "basic", date, ["total_mv"])
        return position, basic.set_index("ts_code").total_mv

    def _past_prices(self, position, lag, symbols):
        day = self.days.get(position - lag)
        return day.prices.reindex(symbols).to_numpy() if day is not None else np.full(len(symbols), np.nan)

    def _snapshot(self, position, market_cap):
        today = self.days[position]
        eligible = today.eligible & np.isfinite(today.prices.to_numpy())
        symbols = today.prices.index[eligible]
        date = self.dates[position]
        if symbols.empty:
            return pd.DataFrame(columns=["trade_date", "ts_code", *COLUMNS])
        beta, residual, liquidity, *semibeta = self.moments.features(position, symbols).T
        prices = today.prices.to_numpy()[eligible]
        recent = self._past_prices(position, self.skip_recent, symbols)
        past = self._past_prices(position, self.momentum_length, symbols)
        momentum = _ratio(recent, past) - 1
        long_reversal = 1 - _ratio(past, self._past_prices(position, self.reversal_length, symbols))
        short_reversal = 1 - _ratio(prices, self._past_prices(position, self.short_reversal, symbols))
        cap = market_cap.reindex(symbols).to_numpy(dtype=np.float64, na_value=np.nan) * 10_000
        available, _, quarters, _ = self.financial.snapshot(date - 1, symbols, anchor_at_due=False)
        financial = np.full((len(symbols), 8), np.nan)
        locations = symbols.get_indexer(available)
        if len(locations):
            financial[locations] = np.column_stack(_financial_instruments(quarters, cap[locations]))
        book, profit, investment, accruals, cfp, ep, quality, surprise = financial.T
        instruments = np.column_stack((
            np.where(cap > 0, cap, np.nan), book, profit, investment, momentum, accruals,
            beta, cfp, ep, liquidity, long_reversal, quality, residual, short_reversal, surprise, *semibeta,
        ))
        frame = pd.DataFrame(_ranks(instruments), columns=COLUMNS, copy=False)
        frame.insert(0, "ts_code", symbols)
        frame.insert(0, "trade_date", date)
        return frame

    def _prepare_financial(self, year):
        if year <= self.financial_loaded_until:
            return
        events = load_formal_financial_events(
            self.data_root, self.financial_loaded_until + 1, year, FINANCIAL_FIELDS,
        )
        if self.financial_events is not None:
            events = pd.concat([self.financial_events, events], ignore_index=True)
        if events.empty:
            raise ValueError("no available point-in-time financial records for IPCA")
        self.financial = FinancialQuarterlyIndex(events.copy(), FINANCIAL_FIELDS)
        self.financial_events = events
        self.financial_loaded_until = year

    @contextmanager
    def training_window(self, window):
        dates = window.valid_dates or window.train_dates
        if dates:
            self._prepare_financial(dates[-1] // 10000)
        yield

    def load_many(self, dates):
        positions = [self.positions[date] for date in dates]
        ordered = sorted(set(positions))
        missing = [p for p in ordered if p not in self.snapshots]
        if missing:
            self._prepare_financial(self.dates[missing[-1]] // 10000)
            needed = set()
            processed_until = -1
            for p in missing:
                # The rolling moments need consecutive returns; momentum/reversal only need endpoints.
                needed.update(range(max(processed_until + 1, p - self.risk_sessions), p + 1))
                needed.update(p - lag for lag in self.price_lags if p >= lag)
                processed_until = p
            with closing(artifact_io.ordered_io_map(self._market_day, sorted(needed - self.days.keys()),
                                                   root=self.root)) as reads:
                self.days.update(reads)
        with closing(artifact_io.ordered_io_map(self._market_cap, missing, root=self.root)) as caps:
            for p in ordered:
                if p not in self.snapshots:
                    _, cap = next(caps)
                    self.snapshots[p] = self._snapshot(p, cap)
                if positions == ordered:
                    yield self.snapshots[p]
            if positions != ordered:
                for p in positions:
                    yield self.snapshots[p]

    def load(self, trade_date):
        with closing(self.load_many([trade_date])) as frames:
            return next(frames)

    def close(self):
        self.days.clear()
        self.snapshots.clear()
        self.moments = _RollingMarket(self.days, self.risk_sessions, self.moments.min_observations)
        self.financial = None
        self.financial_events = None
        self.financial_loaded_until = self.financial_start_year - 1
