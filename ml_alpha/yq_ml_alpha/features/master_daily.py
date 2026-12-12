"""MSZQ MASTER. Date-local stock inputs and broad-index market state."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.market_indices import read_index_daily
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


BARS = ("high", "open", "low", "close", "amount", "volume", "vwap")
FACTORS = (
    "amt_1m_3m", "clo_5d_60d", "mom_1y", "swap_1m", "swap_3m", "swap_1y", "reverse_1m",
    "corr_close_turnover", "ivr", "illiq",
    *(f"ln_volume_{stat}_{n}m" for stat in ("mean", "std") for n in (1, 3, 6, 12)),
    *(f"turnover_{stat}_{n}m" for stat in ("mean", "std", "stdrate") for n in (1, 3, 6)),
    "volume_1m_div_12m", "volume_1m_minus_12m", "volume_std_1m_div_12m",
    "close_max_div_min_1m", "close_max_div_min_3m", "close_max_div_min_6m", "vwap_5d_60d",
    "return_max_1m", "return_std_1m", "return_std_1w", "return_std_3m", "return_std_6m",
    "return_std_12m", "ideal_reversal", "up_list", "down_list", "mom_3m", "mom_6m",
    "mom_2y", "mom_1y_1m", "spread_bias", "duvol", "ncskew", "specific_mom1",
    "specific_mom6", "specific_mom12",
)


def _ratio(x, y):
    return np.divide(x, y, where=np.isfinite(y) & (y != 0),
                     out=np.full(np.broadcast_shapes(x.shape, y.shape), np.nan, dtype=np.float32))


def index_state(quotes, windows):
    returns = quotes.close.div(quotes.pre_close) - 1
    amount = quotes.amount.where(quotes.amount > 0)
    columns = []
    for n in windows:
        ret = returns.rolling(n)
        amt = amount.rolling(n)
        columns.extend((ret.mean(), ret.std(ddof=0), amt.mean() / amount, amt.std(ddof=0) / amount))
    columns.append(returns)
    return pd.concat(columns, axis=1).replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32)


def _peer_spread(returns, start, peers, device):
    """Select peers by trailing 252-day correlation, then standardize the log NAV gap over 60 days."""
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.as_tensor(returns, dtype=torch.float32, device=device)
    result = data.new_full((len(data) - start, data.size(1)), torch.nan)
    for t in range(max(start, 251), len(data)):
        trailing = data[t - 251:t + 1].T.contiguous()
        centered = trailing - trailing.mean(1, keepdim=True)
        norms = centered.norm(dim=1)
        rows = (norms.isfinite() & (norms > 0)).nonzero(as_tuple=True)[0]
        if rows.numel() <= peers:
            continue
        z = centered[rows] / norms[rows, None]
        corr = z @ z.T
        corr.fill_diagonal_(-torch.inf)
        nearest = corr.topk(peers, sorted=False).indices
        recent = trailing[rows, -60:]
        gap = (recent[nearest].mean(1).log1p() - recent.log1p()).cumsum(1)
        result[t - start, rows] = (gap[:, -1] - gap.mean(1)) / gap.std(1, unbiased=False)
    return result.cpu().numpy()


def daily_factors(raw, start, params, device):
    """Compute the appendix indicators across dates once, outside the training loop."""
    close, amount, volume, vwap, turnover, returns = np.moveaxis(raw, -1, 0)
    out = np.empty((len(close) - start, close.shape[1], len(FACTORS)), dtype=np.float32)
    def emit(name, values):
        out[:, :, FACTORS.index(name)] = values[start:]

    def rolling(x, n, statistic="mean"):
        window = pd.DataFrame(x).rolling(n)
        result = window.std(ddof=0) if statistic == "std" else getattr(window, statistic)()
        return result.to_numpy(dtype=np.float32)

    def lag_return(n):
        values = np.full_like(close, np.nan)
        values[n:] = _ratio(close[n:], close[:-n]) - 1
        return values

    emit("amt_1m_3m", _ratio(rolling(amount, 21), rolling(amount, 63)))
    emit("clo_5d_60d", _ratio(rolling(close, 5), rolling(close, 60)))
    emit("vwap_5d_60d", _ratio(rolling(vwap, 5), rolling(vwap, 60)))
    momentum = lag_return(252)
    reversal = lag_return(21)
    emit("mom_1y", momentum)
    emit("reverse_1m", reversal)
    emit("mom_1y_1m", momentum - reversal)
    emit("mom_3m", lag_return(63))
    emit("mom_6m", lag_return(126))
    emit("mom_2y", lag_return(504))
    emit("illiq", rolling(_ratio(np.abs(returns) * 1e8, amount), 21))
    emit("return_max_1m", rolling(returns, 21, "max"))
    emit("return_std_1w", rolling(returns, 5, "std"))
    with np.errstate(divide="ignore", invalid="ignore"):
        for n in (1, 3, 6, 12):
            days = n * 21
            emit(f"return_std_{n}m", rolling(returns, days, "std"))
            vm, vs = rolling(volume, days), rolling(volume, days, "std")
            emit(f"ln_volume_mean_{n}m", np.log(vm))
            emit(f"ln_volume_std_{n}m", np.log(vs))
            if n == 1:
                mean21, std21 = vm, vs
            if n == 12:
                emit("volume_1m_div_12m", _ratio(mean21, vm))
                emit("volume_1m_minus_12m", mean21 - vm)
                emit("volume_std_1m_div_12m", _ratio(std21, vs))
            tm = rolling(turnover, days)
            if n != 6:
                emit(f"swap_{n}m" if n != 12 else "swap_1y", np.log(tm))
            if n < 12:
                ts = rolling(turnover, days, "std")
                emit(f"turnover_mean_{n}m", tm)
                emit(f"turnover_std_{n}m", ts)
                emit(f"turnover_stdrate_{n}m", _ratio(ts, tm))
                emit(f"close_max_div_min_{n}m", _ratio(rolling(close, days, "max"), rolling(close, days, "min")))
    emit("corr_close_turnover", _ratio(rolling(close * turnover, 21) - rolling(close, 21) * rolling(turnover, 21),
                                      rolling(close, 21, "std") * rolling(turnover, 21, "std")))

    # The report leaves the residual model unspecified. Fit a trailing market regression
    # and use the same date's coefficients for each residual momentum horizon.
    market = np.nanmean(returns, axis=1, keepdims=True)
    mean = rolling(returns, 252)
    beta = _ratio(rolling(returns * market, 252) - mean * rolling(market, 252), rolling(market, 252, "std") ** 2)
    emit("ivr", np.sqrt(np.maximum(rolling(returns, 252, "std") ** 2 -
                                  (beta * rolling(market, 252, "std")) ** 2, 0)))
    for n in (1, 6, 12):
        days = n * 21
        emit(f"specific_mom{n}", rolling(returns, days, "sum") - beta * rolling(market, days, "sum"))
    # Rank top/bottom decile occurrences over a month. No transaction counts
    # are available, so order reversal days by total daily traded amount.
    ranks = pd.DataFrame(returns).rank(axis=1, pct=True).to_numpy(np.float32)
    emit("up_list", rolling(np.where(np.isfinite(ranks), ranks > 0.9, np.nan), 21))
    emit("down_list", rolling(np.where(np.isfinite(ranks), ranks <= 0.1, np.nan), 21))
    length = params["ideal_reversal_days"]
    for i in range(start, len(returns)):
        segment = slice(i + 1 - length, i + 1)
        order = np.argpartition(amount[segment], (9, length - 10), axis=0)
        high = np.take_along_axis(returns[segment], order[-10:], axis=0)
        low = np.take_along_axis(returns[segment], order[:10], axis=0)
        diff = np.prod(1 + high, axis=0) - np.prod(1 + low, axis=0)
        out[i - start, :, FACTORS.index("ideal_reversal")] = np.where(np.isfinite(amount[segment]).all(0), diff, np.nan)
    emit("ncskew", -rolling(returns, 60, "skew"))
    def tail_vol(mask):
        count = rolling(mask.astype(np.float32), 60, "sum")
        tail = np.where(mask, returns, 0)
        avg = _ratio(rolling(tail, 60, "sum"), count)
        return np.sqrt(np.maximum(_ratio(rolling(tail ** 2, 60, "sum"), count) - avg ** 2, 0))
    emit("duvol", _ratio(tail_vol(returns > 0), tail_vol(returns < 0)))
    out[:, :, FACTORS.index("spread_bias")] = _peer_spread(returns, start, params["peer_count"], device)
    return out


class MasterHistory(DailyTensorSequence):
    def __init__(self, config):
        self.config = config
        self.params = config.features.params
        self.barra = self.params["barra_columns"]
        self.risk_window = config.model.params["risk_window"]
        self.market_window = max(config.model.params["risk_windows"])
        super().__init__(config.features.root, BARS + FACTORS, (len(BARS) + len(FACTORS),),
                         length=self.params["sequence_length"])
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.market = {}
        self.risk = {}
        self.returns = {}
        self.raw = {}
        self.index_quotes = {}
        self.market_width = len(self.params["market_indices"]) * (4 * len(self.params["market_windows"]) + 1)

    def set_calendar_dates(self, dates):
        super().set_calendar_dates([d for d in dates if d >= self.params["history_start"]])

    def window_dates(self, date):
        first = self.positions[date] - max(self.length, self.market_window) - self.risk_window + 2
        return super().window_dates(date) if first >= 0 and self.dates[first] >= self.params["barra_start"] else []

    def _raw_day(self, date):
        p = self.params
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, ["high", "open", "low", "close", "pre_close", "amount", "vol"])
            filters = self.filters if date >= 20160101 else self.early
            frame = filters.apply(self.universe.filter(frame, date), date).set_index("ts_code")
            index = frame.index
            def side(root, columns):
                table = read_keyed_daily(root, date, columns).set_index("ts_code").reindex(index)
                return table[columns].to_numpy(np.float32, na_value=np.nan)
            adj = side(self.root.parent / "adj_factor", ["adj_factor"])
            turn = side(self.root.parent / "basic", [p["turnover_column"]])
            risk = None
            if date >= p["barra_start"]:
                risk = side(self.config.data_root / "barra/stock/daily/CNE6", self.barra)
        price = frame[list(BARS[:4])].to_numpy(np.float32)
        amount, volume = frame.amount.to_numpy(np.float32) * 1000, frame.vol.to_numpy(np.float32) * 100
        valid = np.isfinite(price).all(1) & (price > 0).all(1) & (adj[:, 0] > 0)
        valid &= np.isfinite(amount) & (amount >= 0) & np.isfinite(volume) & (volume >= 0)
        returns = _ratio(price[:, 3], frame.pre_close.to_numpy(np.float32)) - 1
        vwap = np.where(volume > 0, _ratio(amount, volume) * adj[:, 0], 0)
        bars = np.column_stack((price * adj, amount, volume, vwap, turn, returns))[valid]
        return index[valid], bars, risk[valid] if risk is not None else None

    @contextmanager
    def prefetch_targets(self, targets):
        targets = [t for t in targets if self.window_dates(t)]
        if targets:
            left = self.positions[min(targets)] - max(self.length, self.market_window) - self.risk_window + 2
            right = self.positions[max(targets)] + 1
            missing = [d for d in self.dates[left:right] if d not in self.cache]
            if missing:
                self._prepare(missing)
        yield

    def _prepare(self, dates):
        first = self.positions[dates[0]]
        sessions = self.dates[max(first - 504, 0):self.positions[dates[-1]] + 1]
        start = sessions.index(dates[0])
        missing = [d for d in sessions if d not in self.raw]
        for d, day in zip(missing, artifact_io.ordered_io_map(self._raw_day, missing, root=self.root)):
            self.raw[d] = day
        # Read a year's quotes once. Only the backward-looking slice enters the gate.
        active = sessions[max(0, start - max(self.params["market_windows"]) + 1):]
        years = {d // 10000 for d in active}
        indices = []
        for code in self.params["market_indices"]:
            quotes = self.index_quotes.get(code)
            new_years = years if quotes is None else years.difference(quotes.index // 10000)
            if new_years:
                calendar = [d for d in self.dates if d // 10000 in new_years]
                loaded = read_index_daily(self.config, code, calendar)
                quotes = loaded if quotes is None else pd.concat([quotes, loaded])
                self.index_quotes[code] = quotes
            indices.append(index_state(quotes.loc[active], self.params["market_windows"]))
        states = dict(zip(active, np.concatenate(indices, axis=1)))
        symbols = pd.Index(sorted({s for d in sessions for s in self.raw[d][0]}))
        raw = np.full((len(sessions), len(symbols), 6), np.nan, np.float32)
        for i, date in enumerate(sessions):
            index, values, _ = self.raw[date]
            raw[i, symbols.get_indexer(index)] = values[:, 3:]
        indicators = daily_factors(raw, start, self.params, self.config.model.params["device"])
        for date in dates:
            i = self.positions[date] - self.positions[sessions[0]]
            index, values, risk = self.raw[date]
            self.market[date] = states[date]
            self.returns[date] = values[:, -1]
            bars = values[:, :len(BARS)]
            median = np.median(bars, axis=0)
            spread = 5 * np.median(np.abs(bars - median), axis=0)
            clipped = np.clip(bars, median - spread, median + spread)
            factors = zscore_observed(indicators[i - start, symbols.get_indexer(index)], mad5=True)
            day = pd.DataFrame(np.column_stack((clipped, factors)), index=index, columns=self.columns, copy=False)
            self._remember(date, day)
            self.risk[date] = zscore_observed(np.column_stack((clipped, risk)), mad5=True)

    def symbols(self, date):
        if date not in self.cache and self.window_dates(date):
            with self.prefetch_targets([date]):
                pass
        return super().symbols(date)

    def get_prepared(self, window, selection):
        values = super().get_prepared(window, selection)
        bars = values[:, :, :len(BARS)]
        bars[:] = _ratio(bars, bars[:, -1:, :])
        np.nan_to_num(bars, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return values

    def close(self):
        super().close()
        for mapping in (self.raw, self.risk, self.returns, self.market, self.index_quotes):
            mapping.clear()


class MasterDailyProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(MasterHistory(config))

    def dataset_identity(self):
        return dict(inputs="master_mszq_40d_v1", residual_model="equal_weight_market_252d",
                    reversal_order="daily_amount", ranking="21d_top_bottom_decile_frequency",
                    spread_bias="252d_return_peers_60d_gap", price_basis="adjusted")
