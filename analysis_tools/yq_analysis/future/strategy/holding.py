"""Match actual fills on each contract's trading clock."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..calendar import trading_clock
from ..contracts import futures_products


def _match_futures_holding(fills, minute_bars, *, by_trade_date=False):
    fields = ["fill_id", "symbol", "side", "quantity", "fill_time"]
    if by_trade_date:
        fields.append("trade_date")
    ordered = fills[fields].sort_values("fill_id")
    if not by_trade_date:
        ordered["trade_date"] = 0
    closing = pd.DataFrame(columns=["symbol", "trade_date", "lot_minutes", "closed_lots"])
    if ordered.empty:
        return closing, {}
    if ordered.fill_id.duplicated().any():
        raise ValueError("Expected fills from a single backtest run")
    timestamps = ordered.fill_time.astype("string")
    if not timestamps.str.match(r"^\d{4}-?\d{2}-?\d{2}[ T]").fillna(False).all():
        raise ValueError("Holding duration requires dated execution timestamps")
    ordered = ordered.assign(fill_time=pd.to_datetime(timestamps, errors="raise")).merge(
        trading_clock(minute_bars), on=["symbol", "fill_time"], how="left", validate="many_to_one",
    )
    if ordered.trading_minute.isna().any():
        missing = ordered.loc[ordered.trading_minute.isna(), ["symbol", "fill_time"]].iloc[0]
        raise ValueError(f"No market minute for {missing.symbol} at {missing.fill_time}")
    positions = defaultdict(deque)
    lot_minutes = defaultdict(float)
    closed_lots = defaultdict(float)
    for row in ordered[["symbol", "side", "quantity", "trading_minute", "trade_date"]].itertuples(index=False):
        quantity = row.quantity
        if not np.isfinite(quantity) or quantity <= 0:
            raise ValueError(f"Invalid fill quantity for {row.symbol}")
        if row.side in ("buy", "short"):
            positions[row.symbol, row.side].append((row.trading_minute, quantity))
            continue
        opening_side = {"sell": "buy", "cover": "short"}.get(row.side)
        queue = positions[row.symbol, opening_side]
        key = (row.symbol, row.trade_date)
        while quantity > 1e-9:
            if not queue:
                raise ValueError(f"Unmatched closing fill for {row.symbol}")
            started, held = queue.popleft()
            matched = min(quantity, held)
            elapsed = row.trading_minute - started
            if elapsed < 0:
                raise ValueError(f"Closing fill precedes open for {row.symbol}")
            lot_minutes[key] += matched * elapsed
            closed_lots[key] += matched
            quantity -= matched
            if held - matched > 1e-9:
                queue.appendleft((started, held - matched))
    open_lots = defaultdict(float)
    for (symbol, _), queue in positions.items():
        open_lots[symbol] += sum(quantity for _, quantity in queue)
    closing = pd.DataFrame(
        [(symbol, date, lot_minutes[symbol, date], lots) for (symbol, date), lots in closed_lots.items()],
        columns=closing.columns,
    )
    return closing, open_lots


def futures_holding_duration(fills: pd.DataFrame, minute_bars: pd.DataFrame) -> dict:
    """Pair fills FIFO by contract and side, counting the contract's trading minutes."""
    closing, open_lots = _match_futures_holding(fills, minute_bars)
    totals = closing[["lot_minutes", "closed_lots"]].sum()
    return {
        "avg_holding_minutes": totals.lot_minutes / totals.closed_lots if totals.closed_lots else np.nan,
        "closed_lots": totals.closed_lots,
        "open_lots": sum(open_lots.values()),
    }


def futures_holding_totals_by_product(
    fills: pd.DataFrame, minute_bars: pd.DataFrame, *, by_year: bool = False,
) -> pd.DataFrame:
    """Return lot-minutes and quantities for combining independent runs by product."""
    closing, open_lots = _match_futures_holding(fills, minute_bars, by_trade_date=by_year)
    closing["product"] = futures_products(pd.Index(closing.symbol))
    quantities = ["lot_minutes", "closed_lots"]
    if by_year:
        closing["year"] = closing.trade_date // 10000
        return closing.groupby(["year", "product"])[quantities].sum()
    totals = closing.groupby("product")[quantities].sum()
    if open_lots:
        holdings = pd.Series(open_lots, dtype=float)
        holdings = holdings.groupby(futures_products(holdings.index)).sum().rename("open_lots").rename_axis("product")
        return totals.join(holdings, how="outer").fillna(0.0)
    return totals.assign(open_lots=0.0)


def futures_daily_holding_totals_by_product(fills: pd.DataFrame, minute_bars: pd.DataFrame) -> pd.DataFrame:
    """Return lot-minutes and closed lots by product and closing trade date."""
    closing, _ = _match_futures_holding(fills, minute_bars, by_trade_date=True)
    closing["product"] = futures_products(pd.Index(closing.symbol))
    return closing.groupby(["trade_date", "product"])[["lot_minutes", "closed_lots"]].sum()
