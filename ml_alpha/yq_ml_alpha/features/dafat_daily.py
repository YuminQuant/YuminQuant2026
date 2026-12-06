"""Daily, market-state, and point-in-time quarterly inputs for DAFAT."""
from contextlib import contextmanager
from datetime import date as calendar_date

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.quarterly_financial import load_formal_financial_events
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.quarterly_financial import FinancialQuarterlyIndex
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


COLUMNS = ["pvo", "sse", "liq", "skew", "gap", "vts", "vcll", "rvr",
           "csl", "rev", "vclb", "kurtosis", "lip", "bread", "volatility_20d"]
VALUATIONS = ["pb", "pe_ttm", "ps_ttm", "dv_ttm"]
FINANCIAL_FIELDS = ("basic_eps", "n_income_attr_p", "total_hldr_eqy_exc_min_int", "total_liab")
_RAW = ["adjusted_close", "return", "gap", "vol", "float_share"]
_QUARTER_ENDS = (331, 630, 930, 1231)


def _ratio(value, denominator):
    return np.divide(value, denominator, where=np.abs(denominator) > 0,
                     out=np.full_like(value, np.nan))


def _growth(value, previous):
    return _ratio(value - previous, np.abs(previous))


def _calendar_signals(day):
    year, remainder = divmod(day, 10000)
    month, day_of_month = divmod(remainder, 100)
    phases = (calendar_date(year, month, day_of_month).weekday() / 5, (month - 1) / 12, (month - 1) // 3 / 4)
    angles = 2 * np.pi * np.array(phases)
    return np.stack((np.sin(angles), np.cos(angles)), axis=1).reshape(-1).astype(np.float32)


class _MarketDays(DailyTensorSequence):
    def __init__(self, root):
        super().__init__(root, _RAW, (len(_RAW),), length=1)

    def _load_day(self, day):
        def load():
            with transient_parquet_tables():
                pv = read_keyed_daily(self.root, day, ["close", "pre_close", "open", "vol"]).set_index("ts_code")
                adj = read_keyed_daily(self.root.parent / "adj_factor", day, ["adj_factor"]).set_index("ts_code")
                basic = read_keyed_daily(self.root.parent / "basic", day, ["float_share"]).set_index("ts_code")
            close, previous, opening, volume = pv[["close", "pre_close", "open", "vol"]].to_numpy(
                dtype=np.float32, na_value=np.nan,
            ).T
            factor = adj.adj_factor.reindex(pv.index).to_numpy(dtype=np.float32, na_value=np.nan)
            float_share = basic.float_share.reindex(pv.index).to_numpy(dtype=np.float32, na_value=np.nan)
            good = (close > 0) & (previous > 0) & (opening > 0) & (factor > 0) & (volume >= 0)
            values = np.column_stack((close[good] * factor[good], close[good] / previous[good] - 1,
                                      opening[good] / previous[good] - 1, volume[good], float_share[good]))
            return pd.DataFrame(values, index=pv.index[good], columns=self.columns, copy=False)

        return shared_prediction_day(("dafat-market", self.root, day), load)


def _price_volume(history, ema_weights, liquidity_weights):
    close, returns, gap, volume = np.moveaxis(history[:, :, :4], -1, 0)
    last20 = returns[:, -20:]
    dispersion = last20.std(axis=1)
    z_returns = _ratio(last20 - last20.mean(axis=1, keepdims=True), dispersion[:, None])
    latest_volume = volume[:, -1]
    avg_volume = volume[:, -20:].mean(axis=1)
    shock = np.column_stack([
        _ratio(np.abs(volume[:, end - 1] - volume[:, end - 2]), volume[:, end - 20:end].std(axis=1))
        for end in range(volume.shape[1], volume.shape[1] - 3, -1)
    ])
    lagged = returns[:, -21:-1]
    lag_cov = ((last20 - last20.mean(axis=1, keepdims=True))
               * (lagged - lagged.mean(axis=1, keepdims=True))).mean(axis=1)
    return np.column_stack((
        _ratio(close[:, -1] - close @ ema_weights, avg_volume),
        _ratio(np.ptp(close[:, -20:], axis=1), avg_volume), shock[:, 0],
        np.power(z_returns, 3).mean(axis=1), gap[:, -1],
        _ratio(returns[:, -10:].std(axis=1), returns[:, -30:].std(axis=1)),
        _ratio(latest_volume, avg_volume), _ratio(returns[:, -1], dispersion),
        _ratio(close[:, -1], close.mean(axis=1)) - 1,
        _ratio(lag_cov, dispersion * lagged.std(axis=1)), _ratio(returns[:, -5:].std(axis=1), dispersion),
        np.power(z_returns, 4).mean(axis=1), shock @ liquidity_weights,
    )), dispersion


class DafatHistory(DailyTensorSequence):
    def __init__(self, config):
        super().__init__(config.features.root, COLUMNS, (len(COLUMNS),), config.model.params["sequence_length"])
        params = config.features.params
        self.data_root = config.data_root
        self.financial_year = int(params["financial_start_year"])
        self.financial_through = self.financial_year - 1
        self.financial_events = None
        self.financial = None
        self.quarters = int(config.model.params["quarters"])
        if not 1 <= self.quarters <= 8 or config.features.columns != COLUMNS:
            raise ValueError("DAFAT expects the configured channels and up to eight quarters")
        self.liquidity_weights = np.asarray(params["liquidity_weights"], dtype=np.float32)
        if self.liquidity_weights.shape != (3,) or not np.isfinite(self.liquidity_weights).all():
            raise ValueError("DAFAT requires three finite liquidity weights, newest first")
        self.ema_weights = (1 / 3 * np.power(2 / 3, np.arange(59, -1, -1))).astype(np.float32)
        self.ema_weights[0] *= 3
        self.annualize = np.float32(np.sqrt(params["volatility_annual_sessions"]))
        self.raw = _MarketDays(self.root)
        self.industry_path = config.data_root / "index_data" / "member_sw" / "sw_members.parquet"
        self.industry = None
        self.industry_count = 0
        self.industry_returns = {}
        self.market = {}
        self.period_sessions = {}
        self.valuation = {}

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.raw.set_calendar_dates(dates)
        quarter_ends = [year * 10000 + end for year in range(dates[0] // 10000, dates[-1] // 10000 + 1)
                        for end in _QUARTER_ENDS]
        positions = np.searchsorted(dates, quarter_ends, side="right") - 1
        self.period_sessions = {}
        for end, pos in zip(quarter_ends, positions):
            if pos >= 0 and end // 10000 == dates[pos] // 10000:
                quarter = _QUARTER_ENDS.index(end % 10000)
                first_month = 1 + quarter * 3
                if dates[pos] // 100 % 100 >= first_month:
                    self.period_sessions[end // 10000 * 4 + quarter] = dates[pos]

    def window_dates(self, day):
        dates = super().window_dates(day)
        return dates if dates and self.positions[dates[0]] >= 59 else []

    @contextmanager
    def prefetch_targets(self, targets):
        missing = {day for target in targets for day in self.window_dates(target) if day not in self.cache}
        raw_days = sorted({source for day in missing for source in self._history_days(day)})
        for _ in self.raw._days(raw_days):
            pass
        yield

    def _history_days(self, day):
        end = self.positions[day] + 1
        return self.dates[end - 60:end]

    def _days(self, dates):
        for day in dates:
            yield day, self.day(day)

    def _industry_day(self, day):
        if day not in self.industry_returns:
            if self.industry is None:
                columns = ["ts_code", "l1_code", "in_date", "out_date"]
                frame = artifact_io.read_projected_frame(self.industry_path, columns, required=columns)
                codes = sorted(frame.l1_code.dropna().unique())
                self.industry = IndustryMembership(frame, codes)
                self.industry_count = len(codes)
            symbols = self.raw.cache[day][0].index
            groups = self.industry.indices(symbols, day)
            returns = self.raw.daily_values(day)[:, 1]
            valid = (groups >= 0) & np.isfinite(returns)
            count = np.bincount(groups[valid], minlength=self.industry_count)
            total = np.bincount(groups[valid], weights=returns[valid], minlength=self.industry_count)
            self.industry_returns[day] = _ratio(total, count)
        return self.industry_returns[day]

    def _load_day(self, day):
        dates = self._history_days(day)
        for _ in self.raw._days(dates):
            pass
        symbols = self.raw.cache[day][0].index
        current = self.raw.daily_values(day)
        history = self.raw.align_days(dates, symbols)
        features, volatility = _price_volume(history, self.ema_weights, self.liquidity_weights)
        breadth = np.sign(current[:, 1]).mean() if len(current) else 0.0
        # Breadth is already a bounded market-wide scalar, constant across a date.
        values = np.column_stack((zscore_observed(features), np.full(len(symbols), breadth, dtype=np.float32),
                                  np.where(np.isfinite(volatility), volatility * self.annualize, -1)))
        industry = np.stack([self._industry_day(date) for date in dates[-20:]], axis=0)
        sector_returns = np.prod(1 + industry[:, np.isfinite(industry).all(axis=0)], axis=0) - 1
        available = volatility[np.isfinite(volatility)]
        eligible = np.isfinite(current[:, 4]) & (current[:, 4] > 0)
        turnover = current[eligible, 3].sum() / current[eligible, 4].sum() if eligible.any() else 0.0
        self.market[day] = np.array([np.median(available) if len(available) else 0.0,
                                     sector_returns.std() if len(sector_returns) else 0.0, turnover],
                                    dtype=np.float32)
        return pd.DataFrame(values, index=symbols, columns=self.columns, copy=False)

    def prepare_financial(self, year):
        if year <= self.financial_through:
            return
        frame = load_formal_financial_events(self.data_root, self.financial_through + 1, year, FINANCIAL_FIELDS)
        self.financial_events = pd.concat((self.financial_events, frame), ignore_index=True)
        if self.financial_events.empty:
            raise ValueError("DAFAT requires point-in-time formal financial statements")
        self.financial = FinancialQuarterlyIndex(self.financial_events.copy(), FINANCIAL_FIELDS)
        self.financial_through = year

    def _valuation(self, period):
        if period not in self.valuation:
            day = self.period_sessions[period]
            with transient_parquet_tables():
                frame = read_keyed_daily(self.root.parent / "basic", day, VALUATIONS).set_index("ts_code")
            self.valuation[period] = frame[VALUATIONS].astype(np.float32)
        return self.valuation[period]

    def _quarterly(self, day, symbols):
        self.prepare_financial(day // 10000)
        stocks, periods, values, disclosed = self.financial.snapshot(day, symbols)
        eps, profit, equity, liabilities = np.moveaxis(values, -1, 0)
        roe = _ratio(profit, np.where(equity > 0, equity, np.nan))
        report = np.stack((_growth(eps[:, 4:], eps[:, :-4]), _growth(profit[:, 4:], profit[:, :-4]),
                           _growth(roe[:, 4:], roe[:, 3:-1]),
                           _ratio(profit[:, 4:], np.where(liabilities[:, 4:] > 0, liabilities[:, 4:], np.nan))),
                          axis=-1)[:, -self.quarters:]
        periods, disclosed = periods[:, -self.quarters:], disclosed[:, -self.quarters:]
        valuations = np.full((*periods.shape, len(VALUATIONS)), np.nan, dtype=np.float32)
        for period in np.unique(periods[disclosed > 0]):
            if int(period) in self.period_sessions:
                rows, steps = np.where((periods == period) & (disclosed > 0))
                valuations[rows, steps] = self._valuation(int(period)).reindex(stocks[rows]).to_numpy()
        combined = np.concatenate((report, valuations), axis=-1)
        observed = np.isfinite(combined)
        width = combined.shape[-1]
        normalized = zscore_observed(combined.reshape(len(stocks), self.quarters * width), mad5=True)
        shape = (len(symbols), self.quarters, width * 2)
        quarterly = np.zeros(shape, dtype=np.float32)
        quarterly[symbols.get_indexer(stocks)] = np.concatenate(
            (normalized.reshape(-1, self.quarters, width), observed), axis=-1,
        )
        return quarterly

    def inputs(self, day, symbols):
        available = pd.Index(self.symbols(day))
        daily = self.get(day, symbols)
        dates = self.window_dates(day)
        state = np.stack([self.market[source] for source in dates])
        state = zscore_observed(state)
        calendar = np.stack([_calendar_signals(source) for source in dates])
        quarterly = self._quarterly(day, available)
        return daily, quarterly[available.get_indexer(symbols)], calendar, state

    def close(self):
        super().close()
        self.raw.close()
        self.market.clear()
        self.industry_returns.clear()
        self.valuation.clear()
        self.financial = self.financial_events = None
        self.financial_through = self.financial_year - 1


class DafatDailyProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(DafatHistory(config))

    def dataset_identity(self):
        return {"daily_columns": self.sequence.columns, "quarterly_columns": [*FINANCIAL_FIELDS, *VALUATIONS],
                "financial_time": "point-in-time-formal", "valuation_time": "quarter_end",
                "industry": "shenwan_l1"}
