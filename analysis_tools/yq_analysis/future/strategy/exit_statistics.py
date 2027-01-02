"""Exit-horizon diagnostics for minute futures strategies, independent of storage."""

import numpy as np
import pandas as pd


def signal_decay(frame):
    """Input is the price-aligned main sequence with a single score column."""
    keys = ["product", "trade_date"]
    z = frame.sort_values(keys + ["trade_time"]).reset_index(drop=True)
    if z.duplicated(keys + ["trade_time"]).any():
        raise ValueError("Ambiguous main-contract minute")
    group = z.groupby(keys, sort=False)
    cuts = group.score.quantile([.01, .99]).unstack()
    cut = cuts.groupby(level=0).transform(lambda x: x.rolling(5).mean().shift())
    z = z.join(cut.rename(columns={.01: "lo", .99: "hi"}), on=keys)
    direction = (z.score > z.hi).astype(int) - (z.score < z.lo).astype(int)
    direction = direction.where((direction != 0) & (z.hi > z.lo))
    result = []
    entry = group.open.shift(-1)
    for h in (1, 3, 5, 10, 15, 30, 60, 120):
        y = (group.open.shift(-1 - h) / entry - 1) * 10000
        x = z.score.where(y.notna()).astype(float)
        y = y.where(x.notna()).astype(float)
        tail = direction * y
        values = z[keys].assign(n=x.notna().astype(int), x=x, y=y, xx=x*x, yy=y*y,
                                xy=x*y, hits=tail.notna().astype(int), signed=tail,
                                wins=tail.gt(0).astype(int), tx=x.where(tail.notna()),
                                ty=y.where(tail.notna()), txx=(x*x).where(tail.notna()),
                                tyy=(y*y).where(tail.notna()), txy=(x*y).where(tail.notna()))
        result.append(values.groupby(keys).sum().reset_index().assign(horizon=h))
    return pd.concat(result, ignore_index=True)


def correlation(m, prefix=""):
    n = m["hits" if prefix else "n"]
    x, y, xx, yy, xy = (m[prefix + k] for k in ("x", "y", "xx", "yy", "xy"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n*xy-x*y) / np.sqrt((n*xx-x*x).clip(lower=0)*(n*yy-y*y).clip(lower=0))


def describe(scope, daily, horizon, fills, paired, decay, sample):
    """Summarize a product, sector or account using the same starting cash."""
    money = daily.groupby("trade_date")[["net_pnl", "gross_pnl", "fee", "slippage"]].sum()
    net = money.net_pnl
    capital = 1e8 + net.cumsum()
    ret = net / capital.shift(fill_value=1e8)
    costs = (money.fee + money.slippage).sum()
    chunks = np.random.default_rng(42).integers(0, len(net), (2000, (len(net)+4)//5, 1))
    indices = ((chunks + np.arange(5)) % len(net)).reshape(2000, -1)[:, :len(net)]
    low, high = np.percentile(net.to_numpy()[indices].sum(axis=1), [2.5, 97.5])
    by_product = daily.groupby("product").net_pnl.sum()
    out = dict(scope=scope, horizon=horizon, sample=sample, days=len(net),
               gross=money.gross_pnl.sum(), fee=money.fee.sum(), slippage=money.slippage.sum(),
               net=net.sum(), cost150=net.sum()-.5*costs, cost200=net.sum()-costs,
               coverage=money.gross_pnl.sum()/costs if costs else np.nan,
               positive_products=(by_product > 0).mean(),
               positive_months=(net.groupby(net.index//100).sum() > 0).mean(),
               sharpe=ret.mean()/ret.std()*np.sqrt(240) if ret.std() > 0 else np.nan,
               drawdown=(capital/capital.cummax().clip(lower=1e8)-1).min(),
               ci_low=low, ci_high=high, fills=daily.trade_count.sum())
    for n in (1, 3, 5):
        out[f"ex_best_{n}"] = net.sum()-net.nlargest(n).sum()
        out[f"ex_worst_{n}"] = net.sum()-net.nsmallest(n).sum()
        out[f"ex_product_{n}"] = net.sum()-by_product.nlargest(n).sum()
    for n in (20, 60):
        roll = net.rolling(n).sum().dropna()
        out[f"rolling_positive_{n}"] = (roll > 0).mean()
    if len(fills):
        out.update(entries=len(fills), mean_trade=fills.net.mean(), median_trade=fills.net.median(),
                   win_rate=(fills.net > 0).mean(), mean_bars=fills.bars.mean(),
                   position_bars=fills.bars.sum(), per_bar=fills.net.sum()/max(1, fills.bars.sum()),
                   early=fills.early.mean(), delayed=fills.delayed.mean())
    if len(paired):
        complete = paired[paired.completed]
        full = complete[(~complete.early) & (~complete.delayed)]
        out.update(paired_n=len(complete), unmatched=len(paired)-len(complete),
                   paired=complete.net.sum(), matched_signal=complete.signal_net.sum(),
                   paired_diff=(complete.net-complete.signal_net).sum(),
                   full_n=len(full), full_net=full.net.sum(), full_signal=full.signal_net.sum(),
                   paired_early=complete.early.mean(), paired_delayed=complete.delayed.mean())
    if len(decay):
        out.update(pool_ic=correlation(pd.DataFrame([decay.sum(numeric_only=True)])).iloc[0],
                   product_day_ic=correlation(decay).mean(),
                   tail_ic=correlation(pd.DataFrame([decay.sum(numeric_only=True)]), "t").iloc[0],
                   tail_bp=decay.signed.sum()/max(1, decay.hits.sum()))
    return out


def observed_trips(trades, positions, horizon):
    """Resolve actual holding bars from a contract clock at each fill."""
    group = trades.copy().sort_values("fill_id")
    group["long"] = group.side.isin(["buy", "sell"])
    group["entry"] = group.side.isin(["buy", "short"])
    group["key"] = group.groupby(["symbol", "long"]).entry.cumsum()
    keys = ["symbol", "long", "key"]
    starts = group[group.entry].set_index(keys)
    settled = group[~group.entry & group.position_qty_after.eq(0)].set_index(keys)
    out = starts[["trade_date", "quantity", "fill_time"]].copy()
    out["net"] = group.groupby(keys).net_realized_pnl.sum()
    out["exit"] = settled.fill_time
    out["exit_date"] = settled.trade_date
    out = out.reset_index()
    out["product"] = out.symbol.str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
    out["bars"] = positions(out.symbol, out.exit_date, out.exit) - positions(
        out.symbol, out.trade_date, out.fill_time)
    out["early"] = out.bars.lt(horizon) if horizon else np.nan
    out["delayed"] = out.bars.gt(horizon) if horizon else np.nan
    return out
