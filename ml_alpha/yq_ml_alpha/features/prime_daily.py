"""PRIME cross-sections from adjusted quotes, point-in-time LFQ and CNE6."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import warnings

import numpy as np
import pandas as pd

from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.features.market_indices import read_index_daily
from yq_ml_alpha.features.rawbar_sequence import AdjustedRawBarHistory, RAWBAR_AMOUNT_COLUMNS
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


MACRO = ("cn_rate_10y_chg", "cn_rate_5y_chg", "cn_term_spread", "us_dgs10",
         "us_term_spread", "us_cpi_yoy", "vix")
MARKET = ("csi300_ret_20d", "csi300_vol_20d", "size_style")
LFQ = ("analyst_coverage", "fund_holding_ratio", "fund_holding_qoq", "earnings_yield",
       "operating_cash_yield", "roe", "gross_margin", "operating_cash_margin", "liabilities_to_assets")
STYLES = ("SIZE", "MOMENTUM", "Mid_Cap", "VALUE", "Earnings_Yield", "GROWTH",
          "Leverage", "Beta", "VOLATILITY", "LIQUIDITY", "Residual_Volatility")
BULL = ("ret20", "ret60", "ret120", "close_ma20", "amount_growth5", "vol_price_corr20",
        "up_share20", "down_share20", "ret250", "ret500", "mom_12_1", "close_5_60",
        "vwap_5_60", "ncskew", *LFQ[:3], *STYLES[:3])
BEAR = ("ret1", "ret5", "reverse1", "reverse5", "intraday", "overnight", "high20",
        "high60", "high250", "close_ma60", "position20", "position60", "drawdown60",
        "overhead20", "overhead60", "amplitude", "turnover", "volume_5_60", "close_vwap",
        "volume_20_250", "volume_diff", "duvol", *LFQ[3:], *STYLES[3:7])
FRICTION = ("vol20", "vol60", "amplitude20", "gap_abs", "turn20", "turn_std20",
            "illiq20", "amount_growth20", "amount_20_60", "volume_std_ratio",
            "range60", "range120", "vol120", "vol250",
            *(f"turn_{k}_{n}" for n in (60, 120) for k in ("mean", "std", "cv")),
            *(f"log_vol_{k}_{n}" for n in (60, 120, 250) for k in ("mean", "std")),
            *STYLES[7:])
GROUPS = (BULL, BEAR, FRICTION)
STOCK = BULL + BEAR + FRICTION
CONTROLS = ("industry", "log_mv")


def _macro_asof(path, sessions):
    # A record is usable at the close of available_date, not its observation date.
    frame = artifact_io.read_parquet(path, columns=["available_date", *MACRO])
    dates = pd.to_numeric(frame.pop("available_date"), errors="raise").astype(np.int64)
    if dates.duplicated().any():
        raise ValueError("PRIME needs one macro update row per available_date")
    frame.index = dates
    frame = frame.astype(float).replace([np.inf, -np.inf], np.nan).sort_index().ffill()
    return frame.reindex(sessions, method="ffill")


def environment(config, sessions):
    params = config.features.params
    large = read_index_daily(config, params["large_index"], sessions)
    small = read_index_daily(config, params["small_index"], sessions)
    returns = large.close / large.pre_close - 1
    market = pd.DataFrame({
        MARKET[0]: large.close / large.close.shift(20) - 1,
        MARKET[1]: returns.rolling(20).std(ddof=0),
        MARKET[2]: small.close / small.pre_close - 1 - returns,
    })
    if params["environment"] == "macro":
        market = market.join(_macro_asof(config.data_root / params["macro_file"], market.index))
    elif params["environment"] != "market":
        raise ValueError("PRIME environment must be market or macro")
    length = int(params["environment_sessions"])
    if length < 2 or length % 2:
        raise ValueError("environment_sessions must split into two equal intervals")
    rolling = market.replace([np.inf, -np.inf], np.nan).rolling(length)
    half = market.rolling(length // 2).mean()
    return pd.concat([rolling.mean().add_suffix("_mean"),
                      (half - half.shift(length // 2)).add_suffix("_delta"),
                      rolling.std(ddof=0).add_suffix("_std")], axis=1)


def _ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def _price_features(panel):
    # The time axis ends on the sample day. Use actual trades for activity shares.
    op, hi, lo, close, vwap, vol, amt, turn = panel
    last = close[-1]
    ret = _ratio(close[-250:], close[-251:-1]) - 1
    amplitude = _ratio(hi[-20:] - lo[-20:], close[-21:-1])
    share = lambda x: _ratio(np.nansum(x, axis=0), np.nansum(vol[-20:], axis=0))
    features = {f"ret{n}": _ratio(last, close[-1-n]) - 1 for n in (1, 5, 20, 60, 120, 250, 500)}
    mean = lambda x, n: np.nanmean(x[-n:], axis=0)
    dv = vol[-20:] - mean(vol, 20)
    dp = close[-20:] - mean(close, 20)
    demean = ret[-60:] - mean(ret, 60)
    sigma = np.nanstd(demean, axis=0)
    short = mean(vol, 20)
    long = mean(vol, 250)
    features.update(
        reverse1=-features["ret1"], reverse5=-features["ret5"],
        intraday=_ratio(last, op[-1]) - 1, overnight=_ratio(op[-1], close[-2]) - 1,
        mom_12_1=_ratio(close[-21], close[-251]) - 1,
        close_5_60=_ratio(mean(close, 5), mean(close, 60)),
        vwap_5_60=_ratio(mean(vwap, 5), mean(vwap, 60)),
        vol_price_corr20=_ratio(np.nansum(dv * dp, axis=0),
                                np.sqrt(np.nansum(dv**2, axis=0) * np.nansum(dp**2, axis=0))),
        up_share20=share(np.where(ret[-20:] > 0, vol[-20:], 0)),
        down_share20=share(np.where(ret[-20:] < 0, vol[-20:], 0)),
        ncskew=-_ratio(mean(demean**3, 60), sigma**3),
        duvol=np.log(_ratio(np.nanstd(np.where(demean < 0, demean, np.nan), axis=0),
                            np.nanstd(np.where(demean > 0, demean, np.nan), axis=0))),
        amplitude=amplitude[-1], amplitude20=mean(amplitude, 20),
        turnover=turn[-1], turn20=mean(turn, 20), turn_std20=np.nanstd(turn[-20:], axis=0),
        volume_5_60=_ratio(mean(vol, 5), mean(vol, 60)), close_vwap=_ratio(last, vwap[-1]) - 1,
        volume_20_250=_ratio(short, long), volume_diff=short - long,
        amount_20_60=_ratio(mean(amt, 20), mean(amt, 60)),
        volume_std_ratio=_ratio(np.nanstd(vol[-20:], axis=0), np.nanstd(vol[-250:], axis=0)),
        illiq20=mean(_ratio(np.abs(ret[-20:]), amt[-20:]), 20),
        drawdown60=_ratio(last, np.nanmax(close[-60:], axis=0)) - 1,
    )
    features["gap_abs"] = np.abs(features["overnight"])
    for n in (5, 20):
        features[f"amount_growth{n}"] = _ratio(mean(amt, n), mean(amt[:-n], n)) - 1
    for n in (20, 60, 120, 250):
        features[f"vol{n}"] = np.nanstd(ret[-n:], axis=0)
        if n != 120:
            peak = np.nanmax(hi[-n:], axis=0)
            features[f"high{n}"] = _ratio(last, peak) - 1
        if n in (20, 60):
            floor = np.nanmin(lo[-n:], axis=0)
            features[f"position{n}"] = _ratio(last - floor, peak - floor)
            features[f"close_ma{n}"] = _ratio(last, mean(close, n))
            pressure = np.where(vwap[-n:] > last, vol[-n:], 0)
            features[f"overhead{n}"] = _ratio(np.nansum(pressure, axis=0), np.nansum(vol[-n:], axis=0))
        if n in (60, 120):
            avg, std = mean(turn, n), np.nanstd(turn[-n:], axis=0)
            features[f"turn_mean_{n}"], features[f"turn_std_{n}"] = avg, std
            features[f"turn_cv_{n}"] = _ratio(std, avg)
            features[f"range{n}"] = _ratio(np.nanmax(close[-n:], axis=0), np.nanmin(close[-n:], axis=0))
        if n >= 60:
            logged = np.log1p(vol[-n:])
            features[f"log_vol_mean_{n}"] = mean(logged, n)
            features[f"log_vol_std_{n}"] = np.nanstd(logged, axis=0)
    return features


class PrimeProvider(FeatureProvider):
    applies_stock_filters = True

    def __init__(self, config):
        self.config = config
        self.params = config.features.params
        bars = replace(config.features, params=dict(self.params, sequence_length=1))
        self.quotes = AdjustedRawBarHistory(replace(config, features=bars),
                                            columns=RAWBAR_AMOUNT_COLUMNS, filter_history=False)
        self.root = config.features.root
        self.basic = self.root.parent / "basic"
        self.lfq = config.data_root / self.params["lfq_path"]
        self.barra = config.data_root / "barra/stock/daily" / self.params["barra_model"]
        self.filters = TradeFilters(config.filters, config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.membership = None
        self.market = None
        mode = self.params["environment"]
        if mode not in ("market", "macro"):
            raise ValueError("PRIME environment must be market or macro")
        inputs = MARKET + MACRO if mode == "macro" else MARKET
        self.feature_columns = [*STOCK, *CONTROLS,
                                *(f"{name}_{stat}" for stat in ("mean", "delta", "std") for name in inputs)]
        self.symbols = pd.Index([], dtype=object)
        self.panel = None
        self.last = None

    def set_calendar_dates(self, dates):
        self.dates = list(dates)
        self.positions = {date: i for i, date in enumerate(self.dates)}

    def _read(self, item):
        day, target = item
        with transient_parquet_tables():
            quotes = self.quotes._load_day(day)
            turnover = self.params["turnover_column"]
            fields = [turnover, "total_mv"] if target else [turnover]
            basic = read_keyed_daily(self.basic, day, fields).set_index("ts_code").reindex(quotes.index)
            values = np.column_stack((quotes.to_numpy(), basic[turnover].to_numpy(dtype=np.float32, na_value=np.nan)))
            if not target:
                return day, quotes.index, values, None
            frame = basic[["total_mv"]].reset_index().assign(trade_date=day)
            frame = self.filters.apply(self.universe.filter(frame, day), day)
            for root, columns in ((self.barra, STYLES), (self.lfq, LFQ)):
                extra = read_keyed_daily(root, day, columns)
                frame = frame.merge(extra, on=["trade_date", "ts_code"], how="left", validate="one_to_one")
        return day, quotes.index, values, frame

    def _append(self, symbols, values):
        # Keep two copies of the rolling ring for contiguous, zero-copy 501-day slices.
        unseen = symbols[~symbols.isin(self.symbols)]
        if len(unseen):
            self.symbols = self.symbols.append(unseen)
        if self.panel is None or self.panel.shape[2] < len(self.symbols):
            size = max(len(self.symbols) + 256, 1)
            panel = np.full((8, 1002, size), np.nan, dtype=np.float32)
            if self.panel is not None:
                panel[:, :, :self.panel.shape[2]] = self.panel
            self.panel = panel
        slot = self.cursor % 501
        self.panel[:, slot] = np.nan
        self.panel[:, slot, self.symbols.get_indexer(symbols)] = values.T
        self.panel[:, slot + 501] = self.panel[:, slot]
        self.cursor += 1
        return self.panel[:, slot + 1:slot + 502, :len(self.symbols)]

    def _section(self, date, frame, panel):
        groups = self.membership.indices(frame.ts_code, date)
        rows = self.symbols.get_indexer(frame.ts_code)
        mv = frame.total_mv.to_numpy(dtype=float, na_value=np.nan)
        minimum = self.params["minimum_history_sessions"]
        keep = ((groups >= 0) & (mv > 0) & np.isfinite(mv)
                & np.isfinite(panel[3, -minimum:]).all(axis=0)[rows])
        frame = frame.loc[keep].reset_index(drop=True)
        rows = rows[keep]
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            # Missing prices before listing leave individual long-horizon statistics undefined.
            warnings.filterwarnings("ignore", "Mean of empty slice|Degrees of freedom|All-NaN slice", RuntimeWarning)
            features = _price_features(panel)
        values = np.column_stack([features[name][rows] if name in features else
                                  frame[name].to_numpy(dtype=np.float32, na_value=np.nan) for name in STOCK])
        frame = frame[["trade_date", "ts_code"]]
        inputs = pd.DataFrame(zscore_observed(values, mad5=True), columns=STOCK)
        inputs["industry"] = groups[keep]
        inputs["log_mv"] = np.log(mv[keep])
        market = self.market.loc[date]
        if not np.isfinite(market).all():
            missing = market.index[~np.isfinite(market)].tolist()
            raise ValueError(f"PRIME missing causal environment inputs at {date}: {missing}")
        return pd.concat([frame, inputs.assign(**market.to_dict())], axis=1)

    def load_many(self, dates):
        if not dates:
            return
        if self.market is None:
            self.market = environment(self.config, self.dates)
        if self.membership is None:
            path = self.config.data_root / "index_data/member_sw/sw_members.parquet"
            fields = ["ts_code", "l1_code", "in_date", "out_date"]
            data = artifact_io.read_projected_frame(path, fields, required=fields)
            self.membership = IndustryMembership(data, sorted(data.l1_code.dropna().unique()))
        if list(dates) != sorted(set(dates)):
            raise ValueError("PRIME requires chronological, unique target dates")
        start = self.positions[dates[0]]
        if self.last is None or self.last >= start or start - self.last > 501:
            self.panel, self.cursor = None, 0
            start = max(0, start - 500)
        else:
            start = self.last + 1
        targets = set(dates)
        tasks = ((day, day in targets) for day in self.dates[start:self.positions[dates[-1]] + 1])
        with closing(artifact_io.ordered_io_map(self._read, tasks, root=self.root)) as reads:
            for day, symbols, values, frame in reads:
                panel = self._append(symbols, values)
                self.last = self.positions[day]
                if frame is not None:
                    yield self._section(day, frame, panel)

    def load(self, trade_date):
        with closing(self.load_many([trade_date])) as result:
            return next(result)
