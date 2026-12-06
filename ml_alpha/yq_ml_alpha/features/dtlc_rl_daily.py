"""Aligned daily price-volume, market risk, and PIT financial inputs for DTLC."""
from contextlib import contextmanager

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.quarterly_financial import DEBT_FIELDS, load_native_quarterly_events
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.price_volume_instruments import (
    PRICE_VOLUME_COLUMNS, PRICE_VOLUME_SESSIONS, price_volume_ema_weights, price_volume_instruments,
)
from yq_ml_alpha.features.quarterly_financial import NativeFinancialQuarterlyIndex
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


BETA_COLUMNS = ("beta_mkt", "beta_vol", "beta_liq", "beta_size", "beta_sent")
THETA_COLUMNS = ("pe_ttm", "pb", "dv_ttm", "roe_mean_to_std", "roe_qoq", "eps_yoy", "operating_margin", "roic")
MARKET_COLUMNS = ("market_return_20d", "market_volatility_20d", "market_turnover", "breadth")
COLUMNS = [*BETA_COLUMNS, *PRICE_VOLUME_COLUMNS]
FINANCIAL_FIELDS = (
    "basic_eps", "n_income_attr_p", "total_hldr_eqy_exc_min_int", "revenue", "operate_profit",
    "ebit", "income_tax", "total_profit", "money_cap", *DEBT_FIELDS,
)
PV_COLUMNS = ["close", "pre_close", "open", "vol", "amount"]
BASIC_COLUMNS = ["turnover_rate_f", "circ_mv", *THETA_COLUMNS[:3]]
RAW_COLUMNS = ["close_adj", "return", "gap", "vol", *BASIC_COLUMNS, "vwap_adj", "is_st", "is_limit"]
ST_START = 20160101
RISK_SESSIONS = 60
VOLATILITY_SESSIONS = 20


def _ratio(value, denominator):
    return np.divide(value, denominator, where=np.isfinite(denominator) & (denominator > 0),
                     out=np.full_like(value, np.nan))


def _correlation(left, right):
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean()
    return _ratio(left @ right, np.linalg.norm(left, axis=1) * np.linalg.norm(right))


def _stock_market_pool(symbols, st):
    return ~symbols.str.endswith(".BJ") & ~st.astype(bool)


class _MarketDays(DailyTensorSequence):
    def __init__(self, config):
        super().__init__(config.features.root, RAW_COLUMNS, (len(RAW_COLUMNS),), length=1)
        self.filter_root = config.data_root / "chn_stock_data" / "daily" / "trade_filter"
        self.exclude_limit = config.filters.exclude_limit

    def _load_day(self, day):
        def load():
            with transient_parquet_tables():
                pv = read_keyed_daily(self.root, day, PV_COLUMNS).set_index("ts_code")
                adj = read_keyed_daily(self.root.parent / "adj_factor", day, ["adj_factor"]).set_index("ts_code")
                basic = read_keyed_daily(self.root.parent / "basic", day, BASIC_COLUMNS).set_index("ts_code")
                flags = (["is_st"] if day >= ST_START else []) + (["is_limit"] if self.exclude_limit else [])
                filters = read_keyed_daily(self.filter_root, day, flags).set_index("ts_code") if flags else None
            close, previous, opening, volume, amount = pv[PV_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan).T
            factor = adj.adj_factor.reindex(pv.index).to_numpy(dtype=np.float32, na_value=np.nan)
            basic = basic[BASIC_COLUMNS].reindex(pv.index).to_numpy(dtype=np.float32, na_value=np.nan)
            basic[:, 0] = np.where(basic[:, 0] >= 0, basic[:, 0], np.nan)
            status = (filters.reindex(pv.index)[flags].eq(True).fillna(False) if flags
                      else pd.DataFrame(index=pv.index))
            status = status.reindex(columns=["is_st", "is_limit"], fill_value=False).to_numpy(dtype=np.float32)
            returns = _ratio(np.where(close > 0, close, np.nan), previous) - 1
            gap = _ratio(np.where(opening > 0, opening, np.nan), previous) - 1
            vwap = _ratio(amount * 10, volume) * factor
            price = np.where((close > 0) & (factor > 0), close * factor, np.nan)
            values = np.column_stack((price, returns, gap, volume, basic, vwap, status)).astype(np.float32, copy=False)
            return pd.DataFrame(values, index=pv.index, columns=self.columns, copy=False)

        return shared_prediction_day(("dtlc-market", self.root, self.filter_root, self.exclude_limit, day), load)


def _theta_financial(values, min_observed):
    eps, profit, equity, revenue, operating, ebit, tax, profit_before_tax, cash, *_ = np.moveaxis(values, -1, 0)
    roe = _ratio(profit, equity)
    observed = np.isfinite(roe)
    count = observed.sum(axis=1)
    mean = _ratio(np.where(observed, roe, 0).sum(axis=1), count)
    variance = _ratio(np.where(observed, (roe - mean[:, None]) ** 2, 0).sum(axis=1), count)
    stable_roe = np.where(count >= min_observed, _ratio(mean, np.sqrt(variance)), np.nan)
    qoq = _ratio(roe[:, -1] - roe[:, -2], np.abs(roe[:, -2]))
    yoy = _ratio(eps[:, -1] - eps[:, -5], np.abs(eps[:, -5]))
    margin = _ratio(operating[:, -1], revenue[:, -1])
    debt = values[:, -2:, -len(DEBT_FIELDS):]
    debt_sum = np.where(np.isfinite(debt).any(axis=-1), np.nansum(debt, axis=-1), np.nan)
    capital = equity[:, -2:] + debt_sum - cash[:, -2:]
    tax_rate = _ratio(tax[:, -1], profit_before_tax[:, -1])
    tax_rate = np.where(np.isfinite(tax_rate), np.clip(tax_rate, 0.0, 1.0), 0.0)
    roic = _ratio(ebit[:, -1] * (1 - tax_rate), capital.mean(axis=1))
    return np.column_stack((stable_roe, qoq, yoy, margin, roic))


class DtlcRlHistory(DailyTensorSequence):
    def __init__(self, config):
        super().__init__(config.features.root, COLUMNS, (len(COLUMNS),), config.model.params["sequence_length"])
        if config.features.columns != COLUMNS:
            raise ValueError("DTLC requires the configured beta and alpha columns in order")
        params = config.features.params
        self.data_root = config.data_root
        self.raw = _MarketDays(config)
        self.filters = config.filters
        self.universe = Universe(config.universe.id, config.data_root)
        self.financial_start_year = int(params["financial_start_year"])
        self.min_observed_roe = int(params["min_observed_roe"])
        self.liquidity_weights = np.asarray(params["liquidity_weights"], dtype=np.float32)
        if not 1 <= self.min_observed_roe <= 12 or self.liquidity_weights.shape != (3,):
            raise ValueError("DTLC requires a valid quarterly observation count and three liquidity weights")
        self.ema_weights = price_volume_ema_weights()
        self.financial_through = self.financial_start_year - 1
        self.financial_events = None
        self.financial = None
        self.market_daily = {}
        self.market_state = {}
        self.eligible = {}

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.raw.set_calendar_dates(dates)

    def window_dates(self, day):
        dates = super().window_dates(day)
        warmup = RISK_SESSIONS + VOLATILITY_SESSIONS - 2
        return dates if dates and self.positions[dates[0]] >= warmup else []

    def _input_days(self, day):
        end = self.positions[day] + 1
        return self.dates[end - (RISK_SESSIONS + VOLATILITY_SESSIONS - 1):end]

    @contextmanager
    def prefetch_targets(self, targets):
        missing = {day for target in targets for day in self.window_dates(target) if day not in self.cache}
        raw_days = sorted({raw_day for day in missing for raw_day in self._input_days(day)})
        for _ in self.raw._days(raw_days):
            pass
        yield

    def _days(self, dates):
        for day in dates:
            yield day, self.day(day)

    def _market_day(self, day):
        if day not in self.market_daily:
            symbols = self.raw.cache[day][0].index
            raw = self.raw.daily_values(day)
            pool = _stock_market_pool(symbols, raw[:, -2])
            returns = raw[pool & np.isfinite(raw[:, 1]), 1]
            turnover = raw[pool & np.isfinite(raw[:, 4]), 4]
            if not len(returns) or not len(turnover):
                raise ValueError(f"DTLC market return or turnover has no observations on {day}")
            self.market_daily[day] = (returns.mean(), turnover.mean(), np.sign(returns).mean())
        return self.market_daily[day]

    def _load_day(self, day):
        dates = self._input_days(day)
        for _ in self.raw._days(dates):
            pass
        market, turnover, breadth = np.asarray([self._market_day(date) for date in dates], dtype=np.float32).T
        market_vol = np.lib.stride_tricks.sliding_window_view(market, VOLATILITY_SESSIONS).std(axis=1)
        self.market_state[day] = np.array(
            [np.prod(1 + market[-VOLATILITY_SESSIONS:]) - 1, market_vol[-1], turnover[-1], breadth[-1]],
            dtype=np.float32,
        )
        raw_day = self.raw.cache[day][0]
        values = self.raw.daily_values(day)
        usable = np.isfinite(values[:, :4]).all(axis=1) & (values[:, 3] >= 0)
        symbols = raw_day.index[usable]
        history = self.raw.align_days(dates[-(RISK_SESSIONS + 1):], symbols, columns=np.arange(5))
        alpha, volatility = price_volume_instruments(
            history[:, -PRICE_VOLUME_SESSIONS:, :4], self.ema_weights, self.liquidity_weights,
        )
        returns = history[:, -RISK_SESSIONS:, 1]
        market_caps = values[usable, 5]
        ranking_pool = _stock_market_pool(symbols, values[usable, -2]) & (market_caps > 0)
        ranks = pd.Series(np.where(ranking_pool, market_caps, np.nan)).rank(pct=True).to_numpy()
        beta = np.column_stack((
            _correlation(returns, market[-RISK_SESSIONS:]),
            _ratio(volatility, market_vol[-1]),
            _correlation(np.diff(history[:, :, 4], axis=1), turnover[-RISK_SESSIONS:]),
            ranks,
            _correlation(returns, market_vol),
        ))
        combined = zscore_observed(np.column_stack((beta, alpha)))
        return pd.DataFrame(combined, index=symbols, columns=self.columns, copy=False)

    def eligible_symbols(self, day):
        if day in self.eligible:
            return self.eligible[day]
        common = self.symbols(day)
        if not common:
            return pd.DataFrame({"ts_code": common})
        raw = self.raw.cache[day][0].reindex(common)
        keep = np.ones(len(common), dtype=bool)
        if self.filters.exclude_bj:
            keep &= ~raw.index.str.endswith(".BJ")
        if self.filters.exclude_st:
            keep &= ~raw.is_st.to_numpy(dtype=bool)
        if self.filters.exclude_limit:
            keep &= ~raw.is_limit.to_numpy(dtype=bool)
        self.eligible[day] = self.universe.filter(pd.DataFrame({"ts_code": raw.index[keep]}), day)
        return self.eligible[day]

    def prepare_financial(self, year):
        if year <= self.financial_through:
            return
        events = load_native_quarterly_events(
            self.data_root, self.financial_through + 1, year, FINANCIAL_FIELDS,
        )
        self.financial_events = pd.concat((self.financial_events, events), ignore_index=True)
        if self.financial_events.empty:
            raise ValueError("DTLC requires PIT financial statement events")
        self.financial = NativeFinancialQuarterlyIndex(self.financial_events.copy(), FINANCIAL_FIELDS)
        self.financial_through = year

    def _theta(self, day, symbols):
        self.prepare_financial(day // 10000)
        codes, _, statements, _ = self.financial.snapshot(day, symbols, anchor_at_due=False)
        financial = np.full((len(symbols), len(THETA_COLUMNS) - 3), np.nan, dtype=np.float32)
        financial[symbols.get_indexer(codes)] = _theta_financial(statements, self.min_observed_roe)
        market = self.raw.cache[day][0].reindex(symbols)[list(THETA_COLUMNS[:3])].to_numpy()
        return zscore_observed(np.column_stack((market, financial)), mad5=True)

    def inputs(self, day, stocks):
        symbols = pd.Index(self.eligible_symbols(day).ts_code)
        index = symbols.get_indexer(stocks)
        if (index < 0).any():
            raise ValueError(f"DTLC requested an ineligible input on {day}")
        daily = self.get(day, stocks)
        return daily, self._theta(day, symbols)[index], self.market_state[day]

    def contrast_paths(self, day, symbols, sessions, before):
        position = self.positions[day]
        dates = self.dates[position + 1:position + 2 + sessions]
        if len(dates) != sessions + 1 or dates[-1] >= before:
            raise ValueError(f"DTLC contrast labels for {day} have not matured before {before}")
        for _ in self.raw._days(dates):
            pass
        vwap = self.raw.align_days(dates, symbols, columns=np.array([RAW_COLUMNS.index("vwap_adj")]))[:, :, 0]
        valid = np.isfinite(vwap).all(axis=1) & (vwap > 0).all(axis=1)
        paths = _ratio(vwap[:, 1:], vwap[:, :-1]) - 1
        paths[~valid] = np.nan
        return paths

    def close(self):
        super().close()
        self.raw.close()
        self.market_daily.clear()
        self.market_state.clear()
        self.eligible.clear()
        self.financial = self.financial_events = None
        self.financial_through = self.financial_start_year - 1


class DtlcRlDailyProvider(DailySequenceProvider):
    applies_stock_filters = True

    def __init__(self, config):
        super().__init__(DtlcRlHistory(config))

    def load(self, trade_date):
        return self.sequence.eligible_symbols(trade_date).assign(trade_date=trade_date)[["trade_date", "ts_code"]]

    def dataset_identity(self):
        return {"beta": BETA_COLUMNS, "alpha": PRICE_VOLUME_COLUMNS, "theta": THETA_COLUMNS,
                "market": MARKET_COLUMNS, "benchmark": "equal_weight_ex_bj_ex_st_since_2016",
                "financial_time": "point-in-time-native-quarter"}
