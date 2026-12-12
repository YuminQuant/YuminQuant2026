"""Point-in-time Smart Beta panel, monthly climate and weekly regime signals."""
from collections import deque
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.market_indices import read_index_daily
from yq_ml_alpha.features.neutralization import industry_size_residual
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


STYLES = ("value", "dividend", "growth", "quality", "analyst", "low_volatility",
          "low_turnover", "reversal", "momentum")
AXES = ("pressure", "capacity", "impulse", "leadership", "appetite", "dispersion", "rotation")
NOWCAST = tuple(f"{style}_tilt" for style in STYLES)
COLUMNS = (*STYLES, *AXES, "transition", *NOWCAST, "jump_ready", "session")
LFQ = ("book_to_market", "earnings_yield", "dividend_yield", "parent_profit_yoy", "revenue_yoy",
       "sue", "roa", "roe", "analyst_coverage", "analyst_upgrade_share_60d", "analyst_revision_60d")


def _divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.isfinite(b) & (b > 0))


def _standardize(values, axis=0):
    centered = values - values.mean(axis=axis, keepdims=True)
    return centered / np.maximum(values.std(axis=axis, keepdims=True), 1e-10)


def _combine(values):
    """Equal-weight observed components. No observations means no individual style exposure."""
    count = np.isfinite(values).sum(1)
    return _divide(zscore_observed(values, mad5=True).sum(1), count)


def _top(values, proportion):
    n = max(1, int(np.ceil(len(values) * proportion)))
    return np.argpartition(values, len(values) - n, axis=0)[-n:]


def _state_path(distance, penalty):
    # Viterbi path with a constant switching cost for the two states.
    cost = distance[0].copy()
    parent = np.empty(distance.shape, dtype=np.int8)
    for i in range(1, len(distance)):
        a, b = cost
        parent[i] = (b + penalty < a, b < a + penalty)
        cost = distance[i] + (min(a, b + penalty), min(b, a + penalty))
    states = np.empty(len(distance), dtype=np.int8)
    states[-1] = cost.argmin()
    for i in range(len(distance) - 1, 0, -1):
        states[i - 1] = parent[i, states[i]]
    return states


@dataclass
class _Jump:
    mean: np.ndarray
    scale: np.ndarray
    selected: np.ndarray
    centers: np.ndarray

    def probability(self, values):
        distance = np.square(((values - self.mean) / self.scale)[..., self.selected, None]
                             - self.centers.T).sum(axis=-2)
        return 1.0 / (1.0 + np.exp(np.clip((distance[..., 1] - distance[..., 0]) / 2, -60, 60)))


def _fit_jump(samples, params, active=None):
    mean, scale = samples.mean(0), np.maximum(samples.std(0), 1e-10)
    x = (samples - mean) / scale
    # Deterministic first principal direction only initializes the two clusters.
    direction = np.linalg.eigh(x.T @ x)[1][:, -1]
    projected = x @ direction
    states = (projected > np.median(projected)).astype(np.int8)
    if states.max() == states.min():
        return None
    for _ in range(params["jump_iterations"]):
        centers = np.stack([x[states == k].mean(0) for k in range(2)])
        between = ((centers[1] - centers[0]) ** 2) * states.mean() * (1 - states.mean())
        selected = np.argsort(-between, kind="stable")[:params["jump_features"]]
        distance = np.square(x[:, None, selected] - centers[:, selected]).sum(axis=-1)
        nxt = _state_path(distance, params["switch_penalty"])
        if not nxt.any() or nxt.all() or np.array_equal(nxt, states):
            break
        states = nxt
    centers = np.stack([x[states == k].mean(0) for k in range(2)])
    jump = _Jump(mean, scale, selected, centers[:, selected])
    if active is not None:
        probability = np.clip(jump.probability(samples), 1e-12, 1 - 1e-12)
        if np.average(active, weights=probability) < np.average(active, weights=1 - probability):
            jump.centers = jump.centers[::-1]
    return jump


class _Weekly:
    """Update probabilities only on a completed trading week. No historical relabeling."""
    def __init__(self, params):
        self.params = params
        self.market, self.returns, self.inputs = [], [], []
        self.transition = 0.0
        self.tilt = np.zeros(len(STYLES))
        self.duration = np.zeros(len(STYLES))
        self.sign = np.zeros(len(STYLES))
        self.models = None
        self.period = None

    def update(self, date, market, active, axes):
        self.market.append(market)
        self.returns.append(active)
        if len(self.returns) < 26:
            return
        r = np.stack(self.returns[-26:])
        wealth = np.cumprod(1 + r, axis=0)
        peak = np.maximum.accumulate(np.maximum(wealth, 1), axis=0)
        risks = np.column_stack([r[-13:].std(0), np.minimum(r[-13:], 0).std(0),
                                 (1 - wealth / peak).max(0)])
        style = np.column_stack([*[(1 + r[-w:]).prod(0) - 1 for w in (1, 4, 13, 26)], risks,
                                 np.broadcast_to(axes[[0, 4, 2]], (len(STYLES), 3))])
        current = market.copy()
        current[[0, 2]] -= np.mean(self.market[-26:], axis=0)[[0, 2]]
        current[5:] -= self.market[-5][5:]
        self.inputs.append((current, style))
        params = self.params
        if len(self.inputs) < params["min_weeks"]:
            return
        period = (date // 10000, date % 10000 >= 700)
        if period != self.period:
            self.period = period
            history = self.inputs[-params["lookback_weeks"]:]
            samples, styles = map(np.stack, zip(*history))
            realized = np.stack(self.returns[-len(history):])
            self.models = [_fit_jump(samples, params)] + [
                _fit_jump(styles[:, j], params, realized[:, j]) for j in range(len(STYLES))
            ]
        jump = self.models[0]
        # Compare both weeks under the same model, even on a refit date.
        change = abs(jump.probability(current) - jump.probability(self.inputs[-2][0])) if jump else 0.
        self.transition = max(change, self.transition * 0.5 ** (1 / params["half_life_weeks"]))
        u = np.array([2 * model.probability(row) - 1 if model else 0.
                      for model, row in zip(self.models[1:], style)])
        self.duration = np.where(self.sign == np.sign(u), self.duration + 1, 1)
        self.sign = np.sign(u)
        self.tilt = _standardize(u) * np.minimum(1, self.duration / params["persistence_weeks"])


class _Climate:
    def __init__(self, params):
        self.params = params
        self.axes = np.zeros(len(AXES))
        self.monthly = []
        self.ranks = []
        self.weekly = _Weekly(params)

    def month(self, data, active):
        self.ranks.append(pd.Series(active).rank().to_numpy())
        rotation = np.std(self.ranks[-6:], axis=0).mean()
        pulse = data[3:7] - self.monthly[-1][3:7] if self.monthly else np.zeros(4)
        self.monthly.append(np.r_[data, pulse, rotation])
        history = np.stack(self.monthly)
        # Table 3: pressure and capacity. Table 4: sector leadership, breadth, dispersion.
        # Table 5: liquidity pulse and the expanding standardization of rotation.
        pressure = _standardize(history[-36:, :7])[-1]
        leadership = _standardize(history[-60:, 7:15])[-1]
        impulse = _standardize(history[-36:, 15:19])[-1]
        rotation = _standardize(history[:, -1])[-1]
        clip = self.params["state_clip"]
        pressure, leadership, impulse = [val.clip(-clip, clip) for val in (pressure, leadership, impulse)]
        self.axes = np.array([pressure[:3].mean(), pressure[3:].mean(), impulse.mean(),
                              leadership[:6].mean(), leadership[6], leadership[7], rotation.clip(-clip, clip)])


def _leader(returns, industry, bucket):
    # One vote per industry, independently at both levels.
    observed = np.isfinite(returns) & (industry >= 0)
    signs, groups, values = bucket[observed], industry[observed], returns[observed]
    means = []
    for sign in (1, -1):
        use = signs == sign
        if not use.any():
            return 0.
        counts = np.bincount(groups[use])
        means.append((np.bincount(groups[use], values[use])[counts > 0] / counts[counts > 0]).mean())
    return means[0] - means[1]


@dataclass
class _Day:
    prices: np.ndarray
    trade: np.ndarray
    cap: np.ndarray
    free_cap: np.ndarray
    turnover: np.ndarray
    eligible: np.ndarray
    limit: np.ndarray


def _portfolio_return(rows, prices, previous):
    returns = _divide(prices[rows], previous[rows]) - 1
    finite = np.isfinite(returns)
    return _divide(np.nansum(returns, axis=0), finite.sum(0))


class Climate7Provider(FeatureProvider):
    applies_stock_filters = True

    def __init__(self, config):
        self.config = config
        self.params = config.features.params
        if tuple(config.features.columns) != STYLES:
            raise ValueError("CLIMATE-7 requires nine ordered Smart Beta styles")
        if not (2 <= self.params["min_weeks"] <= self.params["lookback_weeks"]
                and 1 <= self.params["jump_features"] <= 8 and self.params["jump_iterations"] > 0
                and 1 <= self.params["min_listed_sessions"] <= 240):
            raise ValueError("invalid CLIMATE-7 history or jump settings")
        self.feature_columns = list(COLUMNS)
        self.root = config.features.root
        self.data = config.data_root / "chn_stock_data"
        self.climate = _Climate(self.params)
        self.snapshots = {}
        self.books = {}
        self.days = []
        self.loaded = False

    def set_calendar_dates(self, dates):
        start = int(self.params["history_start"])
        dates = np.asarray(dates)
        first = int(dates.searchsorted(start))
        if first < 240:
            raise ValueError("CLIMATE-7 needs 240 trading sessions of market history before history_start")
        self.dates = dates[first - 240:].tolist()
        self.positions = {date: i for i, date in enumerate(self.dates)}
        calendar = pd.to_datetime(self.dates, format="%Y%m%d")
        self.weeks = set(np.flatnonzero(calendar.to_period("W")[:-1] != calendar.to_period("W")[1:]))
        self.months = set(np.flatnonzero(calendar.month[:-1] != calendar.month[1:]))
        # Last observation is not a period end unless known from the exchange calendar.
        if calendar[-1].weekday() == 4:
            self.weeks.add(len(calendar) - 1)
        if calendar[-1].is_month_end:
            self.months.add(len(calendar) - 1)

    def _initialize(self):
        stock = self.data / "info/stock_basic.parquet"
        fields = ["ts_code", "list_date", "delist_date"]
        master = artifact_io.read_projected_frame(stock, fields, required=fields).set_index("ts_code")
        self.symbols = master.index
        self.listed = pd.to_numeric(master.list_date, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        self.delisted = pd.to_numeric(master.delist_date, errors="coerce").fillna(99991231).to_numpy(float)
        self.pool = np.ones(len(self.symbols), dtype=bool)
        if self.config.filters.exclude_bj:
            self.pool &= ~self.symbols.str.endswith(".BJ")
        path = self.config.data_root / "index_data/member_sw/sw_members.parquet"
        fields = ["ts_code", "l1_code", "l2_code", "in_date", "out_date"]
        members = artifact_io.read_projected_frame(path, fields, required=fields)
        codes = sorted(members.l1_code.dropna().unique())
        self.sectors = IndustryMembership(members, codes)
        sub = members.drop(columns="l1_code").rename(columns={"l2_code": "l1_code"})
        self.industries = IndustryMembership(sub, sorted(sub.l1_code.dropna().unique()))
        self.sector_sign = np.r_[[int(code in self.params["offensive"]) - int(code in self.params["defensive"])
                                  for code in codes], 0]
        self.indices = {}
        self.loaded = True

    def _index(self, end):
        for year in range(self.dates[0] // 10000, self.dates[end] // 10000 + 1):
            if year in self.indices:
                continue
            dates = [date for date in self.dates if date // 10000 == year]
            frames = [read_index_daily(self.config, code, dates).close for code in self.params["indices"]]
            self.indices[year] = pd.concat(frames, axis=1)
        self.index_close = pd.concat(self.indices.values()).to_numpy(float)

    def _day(self, position):
        date = self.dates[position]
        root = self.data / "daily"

        def read(folder, columns):
            frame = read_keyed_daily(root / folder, date, columns)
            return frame.set_index("ts_code")[columns].reindex(self.symbols).to_numpy(
                dtype=np.float64, na_value=np.nan).T

        with transient_parquet_tables():
            price, amount = read("pv", ["close", "amount"])
            adj, = read("adj_factor", ["adj_factor"])
            total, free, turnover = read("basic", ["total_mv", "free_share", "turnover_rate_f"])
            upper, lower = read("limit", ["up_limit", "down_limit"])
            eligible = self.pool & (price > 0) & (amount > 0) & (adj > 0) & (total > 0)
            if date >= 20160101 and self.config.filters.exclude_st:
                excluded, = read("trade_filter", ["is_st"])
                eligible &= excluded != 1
        prices = np.where((price > 0) & (adj > 0), price * adj, np.nan)
        limit = (price >= upper).astype(np.int8) - (price <= lower).astype(np.int8)
        return _Day(prices, amount.astype("f4"), total.astype("f4"), (free * price).astype("f4"),
                    turnover.astype("f4"), eligible, limit)

    def _lfq(self, position):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, self.dates[position], LFQ)
        return frame.set_index("ts_code")

    def dataset_identity(self):
        return dict(source="LFQ and adjusted daily market", lfq=list(LFQ),
                    neutralization="SW_L1 + log(total_mv)", market="eligible equal-weight",
                    active_return="lagged top decile minus lagged eligible equal-weight")

    def _append(self, position, day):
        if position == 0:
            self.month_totals = np.zeros((8, len(self.symbols)), dtype=float)
            self.quarter_totals = np.zeros((6, len(self.symbols)), dtype=float)
            self.recent = deque()
            self.market = []
            self.updown = []
            self.nav = [1.]
            self.volume = []
        prev = self.days[-1].prices if self.days else day.prices
        r = _divide(day.prices, prev) - 1
        eligible = day.eligible
        traded = eligible & np.isfinite(r)
        market = r[traded].mean() if traded.any() else 0.
        self.nav.append(self.nav[-1] * (1 + market))
        self.market.append(market)
        self.volume.append(np.nansum(day.trade[eligible], dtype=float))
        self.updown.append([(day.limit[eligible] == sign).mean() for sign in (1, -1)])
        item = np.stack([np.nan_to_num(r), np.nan_to_num(r*r), np.isfinite(r),
                         np.nan_to_num(day.turnover), np.isfinite(day.turnover), np.isfinite(day.trade),
                         np.nan_to_num(day.trade), np.nan_to_num(day.free_cap)])
        self.recent.append(item)
        self.month_totals += item
        self.quarter_totals += item[:6]
        if len(self.recent) > 20:
            self.month_totals -= self.recent[-21]
        if len(self.recent) > 60:
            self.quarter_totals -= self.recent.popleft()[:6]
        self.days.append(day)

    @staticmethod
    def _vol_turn(stats):
        sums, squares, count, turnover, observed = stats[:5]
        variance = _divide(squares, count) - _divide(sums, count) ** 2
        return np.where(count >= 2, np.sqrt(np.maximum(variance, 0)), np.nan), _divide(turnover, observed)

    def _style(self, p, lfq):
        day = self.days[p]
        date = self.dates[p]
        cutoff = self.dates[p + 1 - self.params["min_listed_sessions"]]
        keep = day.eligible & (self.listed <= cutoff) & (self.delisted > date)
        if self.config.filters.exclude_limit:
            keep &= day.limit == 0
        ix = np.flatnonzero(keep)
        symbols = self.symbols[ix]
        if not len(ix):
            raise ValueError(f"empty CLIMATE-7 universe on {date}")
        sectors = self.sectors.indices(symbols, date)
        financial = lfq.reindex(symbols).to_numpy(dtype=float, na_value=np.nan)
        changes = _divide(day.prices[ix, None],
                          np.stack([self.days[p-lag].prices[ix] for lag in (20, 60, 120, 240)], axis=1)) - 1
        vol_turn = [self._vol_turn(stats[:, ix]) for stats in (self.month_totals, self.quarter_totals)]
        vol, turn = (np.column_stack(values) for values in zip(*vol_turn))
        components = [_combine(financial[:, sl]) for sl in (slice(2), slice(2, 3), slice(3, 6),
                                                            slice(6, 8), slice(8, 11))]
        components.extend([-_combine(vol), -_combine(turn), -_combine(changes[:, :2]),
                           changes[:, 3] - changes[:, 0]])
        size = np.log(day.cap[ix])
        residuals = np.column_stack([industry_size_residual(style, size, sectors) for style in components])
        usable = np.isfinite(residuals).any(1)
        if not usable.any():
            raise ValueError(f"no neutralizable CLIMATE-7 exposures on {date}")
        ranks = pd.DataFrame(residuals[usable]).rank(method="average", pct=True)
        return ix[usable], ranks.fillna(0.5).to_numpy(dtype=np.float32) - 0.5, changes[usable], sectors[usable]

    def _market_inputs(self, p, ix, changes, sectors):
        day = self.days[p]
        industries = self.industries.indices(self.symbols[ix], self.dates[p])
        leaders = [_leader(ret, groups, self.sector_sign[sectors])
                   for groups in (sectors, industries) for ret in changes[:, :3].T]
        good = np.isfinite(changes[:, 0])
        returns, size = changes[good, 0], day.cap[ix[good]]
        if not len(returns):
            raise ValueError(f"no trailing 20-session returns at {self.dates[p]}")
        spread = returns[_top(-size, 0.30)].mean() - returns[_top(size, 0.30)].mean()
        index_returns = _divide(self.index_close[p], self.index_close[p-20]) - 1
        if np.isfinite(index_returns).sum() < 2:
            raise ValueError(f"insufficient broad-index coverage at {self.dates[p]}")
        dispersion = np.nanstd(index_returns)
        up, down = np.mean(self.updown[-5:], axis=0)
        traded, cash, cap = self.month_totals[5:, day.eligible]
        # Tushare amount is in thousands, free_share * price in ten thousands.
        turnover = _divide(cash, cap) / 10
        amount = _divide(cash, traded)
        amount = amount[np.isfinite(amount)]
        level = np.log(np.mean(self.volume[-20:]))
        median = np.nanmedian(turnover)
        concentration = amount[_top(amount, 0.05)].sum() / amount.sum()
        climate = np.array([np.std(self.market[-20:]), 1 - self.nav[-1] / max(self.nav[-120:]), down,
                            level, median, concentration, up, *leaders, spread, dispersion])
        weekly = np.array([median, np.nanstd(turnover), level, concentration, up - down,
                           np.mean(returns > 0), np.mean(leaders), dispersion])
        return climate, weekly

    def _active(self, key, p, ix, styles):
        previous = self.books.get(key)
        self.books[key] = (p, ix, ix[_top(styles, self.params["top_fraction"])])
        if previous is None:
            return None
        old, market, leaders = previous
        current, prior = self.days[p].prices, self.days[old].prices
        return np.nan_to_num(_portfolio_return(leaders, current, prior) - _portfolio_return(market, current, prior))

    def _snapshot(self, p, lfq):
        ix, styles, changes, sectors = self._style(p, lfq)
        state = self.climate
        if p in self.weeks or p in self.months:
            climate, weekly = self._market_inputs(p, ix, changes, sectors)
            if p in self.months:
                realized = self._active("month", p, ix, styles)
                state.month(climate, np.zeros(len(STYLES)) if realized is None else realized)
            if p in self.weeks:
                realized = self._active("week", p, ix, styles)
                if realized is not None:
                    state.weekly.update(self.dates[p], weekly, realized, state.axes)
        self.snapshots[p] = (ix, styles, np.r_[state.axes, state.weekly.transition, state.weekly.tilt,
                                                state.weekly.models is not None, p].astype("f4"))

    def _extend(self, end, requested):
        if not self.loaded:
            self._initialize()
        self._index(end)
        start = len(self.days)
        positions = range(start, end + 1)
        snapshots = {p for p in positions if p >= 240 and
                     (p in requested or p in self.weeks or p in self.months)}
        # Order both streams by session. Each source date is read just once across
        # training, validation and subsequent prediction batches on this provider.
        def read(p):
            return self._day(p), self._lfq(p) if p in snapshots else None

        with closing(artifact_io.ordered_io_map(read, positions, root=self.root)) as reads:
            for p, (day, lfq) in zip(positions, reads):
                self._append(p, day)
                if lfq is not None:
                    self._snapshot(p, lfq)

    def load_many(self, dates):
        positions = [self.positions[int(date)] for date in dates]
        if not positions:
            return
        if min(positions) < 240:
            raise ValueError("requested CLIMATE-7 date precedes history_start")
        if max(positions) >= len(self.days):
            self._extend(max(positions), set(positions))
        for p in positions:
            if p not in self.snapshots:
                # An out-of-order request for a previously unsampled mid-period day.
                # Restore its moments from immutable observations, never from later data.
                original = self.month_totals, self.quarter_totals
                try:
                    window = self.days[p-60:p+1]
                    prices = np.stack([d.prices for d in window])
                    r = _divide(prices[1:], prices[:-1]) - 1
                    t = np.stack([d.turnover for d in window[1:]])
                    stats = np.stack([np.nan_to_num(r), np.nan_to_num(r*r), np.isfinite(r),
                                      np.nan_to_num(t), np.isfinite(t)])
                    self.month_totals = stats[:, -20:].sum(1)
                    self.quarter_totals = stats.sum(1)
                    ix, styles, _, _ = self._style(p, self._lfq(p))
                    q = max((i for i in self.weeks | self.months if 240 <= i < p), default=None)
                    saved = self.snapshots[q][2].copy() if q is not None else np.zeros(len(COLUMNS)-len(STYLES))
                    saved[-1] = p
                    self.snapshots[p] = ix, styles, saved
                finally:
                    self.month_totals, self.quarter_totals = original
            ix, styles, state = self.snapshots[p]
            frame = pd.DataFrame(np.column_stack((styles, np.broadcast_to(state, (len(ix), state.size)))),
                                 columns=COLUMNS)
            frame.insert(0, "ts_code", self.symbols[ix])
            frame.insert(0, "trade_date", self.dates[p])
            yield frame

    def load(self, trade_date):
        return next(self.load_many([trade_date]))

    def close(self):
        self.days.clear()
        self.snapshots.clear()
        self.books.clear()
        self.climate = _Climate(self.params)
        self.loaded = False
