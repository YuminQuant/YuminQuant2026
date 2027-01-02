"""Paired futures exits evaluated independently at each observed entry."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd


HORIZONS = (5, 10, 15, 30, 60)
INDEX = ["trade_date", "ts_code"]


def _close_minute(desc):
    times = [60 * int(h) + int(m) for h, m in re.findall(r"(\d{1,2}):(\d{2})", desc)]
    for text in re.findall(r"下午([\x00-\x7f]+)", desc):
        times.extend(720 + 60 * int(h) + int(m)
                     for h, m in re.findall(r"(\d{1,2}):(\d{2})", text)
                     if 1 <= int(h) <= 5)
    return max(t for t in times if 780 <= t <= 1020)


def _product(symbol):
    return re.match(r"[A-Za-z]+", symbol).group().upper()


def _key(symbol):
    return re.sub(r"^([A-Za-z]+)\d(\d{3}\.ZCE)$", r"\1\2", symbol)


def _lookup(frame):
    table = {}
    for row in frame.itertuples(index=False):
        table[row.trade_date, row.ts_code] = row
        table.setdefault((row.trade_date, _key(row.ts_code)), row)
    return table


def _fee(spec, price, multiplier, product, today):
    def valid(x):
        return math.isfinite(x) and x >= 0

    flat, rate = spec.trading_fee, spec.trading_fee_rate
    if today and spec.exchange == "CZCE" and valid(spec.offset_today_fee):
        return spec.offset_today_fee
    if spec.exchange == "CFFEX":
        if product in {"IF", "IH", "IC", "IM"}:
            flat = np.nan
        else:
            rate = np.nan
    if not valid(flat) and not valid(rate):
        raise ValueError(f"No fee terms for {spec.ts_code}")
    return (flat if valid(flat) else 0) + price * multiplier * (rate if valid(rate) else 0) / 10000


def round_trips(trades):
    """Pair open fills with all partial closes on the same contract and side."""
    active = {}
    for fill in trades.sort_values("fill_id").itertuples(index=False):
        key = fill.symbol, fill.side in ("buy", "sell")
        if fill.side in ("buy", "short"):
            if key in active:
                raise ValueError(f"Unexpected scale-in at {fill.fill_id}")
            active[key] = [fill, fill.quantity, fill.net_realized_pnl, fill.fee + fill.slippage_cost]
        else:
            state = active[key]
            state[1] -= fill.quantity
            state[2] += fill.net_realized_pnl
            state[3] += fill.fee + fill.slippage_cost
            if state[1] < 0:
                raise ValueError(f"Over-close at {fill.fill_id}")
            if state[1] == 0:
                yield state[0], fill, state[2], state[3]
                del active[key]
    if active:
        raise ValueError("Signal account must finish flat for paired comparisons")


def paired_exits(trades, market, basic, settlements, limits, order_limits):
    """Replay each entry against independent volume. Settlement dates are
    effective trading dates, after mapping previous-session cost snapshots.
    The caller supplies all contract bars up to the end of the observation.
    """
    specs = _lookup(settlements)
    bands = _lookup(limits)
    sizes = _lookup(order_limits)
    meta = basic.set_index("ts_code")
    trips = {}
    for trip in round_trips(trades):
        trips.setdefault(trip[0].symbol, []).append(trip)
    out = []
    for symbol, frame in market.groupby("ts_code", sort=False):
        if symbol not in trips:
            continue
        product = _product(symbol)
        contract = meta.loc[symbol]
        close = _close_minute(contract.trade_time_desc)
        frame = frame.sort_values(INDEX + ["trade_time"])
        days = frame.trade_date.to_numpy()
        times = frame.trade_time.astype(str).to_numpy()
        prices = frame.open.to_numpy(float)
        vols = frame.vol.fillna(0).to_numpy(float)
        idx = {(day, tm): i for i, (day, tm) in enumerate(zip(days, times))}
        if len(idx) != len(frame):
            raise ValueError(f"Duplicate market key for {symbol}")
        cutoffs = {}
        rules = {}
        for day, block in frame.groupby("trade_date", sort=False):
            expiry = product in {"T", "TF", "TS", "TL"} and day == contract.delist_date
            minute = 690 if expiry else close
            minutes = block.trade_time.str[-8:-6].astype(int) * 60 + block.trade_time.str[-5:-3].astype(int)
            first = np.flatnonzero(minutes.between(minute - 5, minute))
            start = idx[day, block.trade_time.iloc[0]]
            cutoffs[day] = start + (first[0] if len(first) else len(block))
            band = bands.get((day, symbol), bands.get((day, _key(symbol))))
            size = sizes.get((day, symbol), sizes.get((day, _key(symbol))))
            rules[day] = (specs.get((day, symbol)), band, size.min_close_lots if size else 1)
        for entry, last, signal_net, signal_cost in trips.pop(symbol):
            i = idx[entry.trade_date, entry.fill_time]
            if not math.isclose(prices[i], entry.price, abs_tol=0.001):
                raise ValueError(f"Unexpected entry price for {symbol} at {times[i]}")
            sign = 1 if entry.side == "buy" else -1
            multiplier = entry.notional / entry.quantity / entry.price
            slip = entry.slippage_cost / entry.quantity
            common = dict(entry_id=entry.fill_id, trade_date=entry.trade_date,
                          product=product, symbol=symbol, side=entry.side,
                          entry_time=times[i], entry_price=entry.price, quantity=entry.quantity,
                          signal_net=signal_net, signal_cost=signal_cost, signal_exit=last.fill_time,
                          signal_bars=idx[last.trade_date, last.fill_time] - i)
            for h in HORIZONS:
                due = min(i + h, cutoffs[entry.trade_date])
                remaining, j = entry.quantity, due
                gross, fee, friction = 0.0, entry.fee, entry.slippage_cost
                while remaining and j < len(days):
                    day, price = days[j], prices[j]
                    spec, band, lot = rules[day]
                    allowed = spec is not None and vols[j] > 0
                    if band is not None:
                        bound = band.down_limit if sign > 0 else band.up_limit
                        if np.isfinite(bound) and bound >= 0:
                            allowed &= sign * (price - bound) > price * 1e-7
                    if allowed:
                        qty = math.floor(min(remaining, vols[j]) / lot) * lot
                        if qty:
                            gross += qty * sign * multiplier * (price - entry.price)
                            fee += qty * _fee(spec, price, multiplier, product, day == entry.trade_date)
                            friction += qty * slip
                            remaining -= qty
                    if remaining:
                        j += 1
                out.append(dict(**common, horizon=h, early=due < i + h, delayed=j > due,
                                completed=remaining == 0, actual_bars=j - i if not remaining else None,
                                exit_time=times[j] if not remaining else None,
                                exit_date=days[j] if not remaining else None,
                                gross=gross if not remaining else np.nan, fee=fee, slippage=friction,
                                net=gross - fee - friction if not remaining else np.nan))
    if trips:
        raise ValueError(f"Missing market for {list(trips)}")
    return pd.DataFrame(out).sort_values(["entry_id", "horizon"])
