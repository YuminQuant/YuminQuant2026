"""Performance and product attribution for futures strategy day-end outputs."""

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np
import pandas as pd

from yq_analysis.common.account import SIDES
from yq_analysis.common.paths import FUTURE_RUNS
from ..contracts import futures_products
from .holding import futures_daily_holding_totals_by_product


def _load_run(path):
    config = tomllib.loads((path / "run_config.toml").read_text(encoding="utf-8"))
    cash = float(config["initial_cash"])
    if not np.isfinite(cash) or cash <= 0:
        raise ValueError(f"Invalid initial_cash in {path}")
    account = pd.read_parquet(path / "holdings.parquet").set_index("trade_date").sort_index()
    products = pd.read_parquet(path / "product_pnl.parquet").sort_values(["trade_date", "product"])
    if account.empty or not account.index.is_unique or products.duplicated(["trade_date", "product"]).any():
        raise ValueError(f"Empty account or duplicate daily rows in {path}")
    aggregate = products.groupby("trade_date")["net_pnl"].sum()
    if not aggregate.index.equals(account.index):
        raise ValueError(f"Account and product dates differ in {path}")
    net_pnl = account.account_pnl.diff()
    net_pnl.iloc[0] = account.account_pnl.iloc[0]
    np.testing.assert_allclose(aggregate, net_pnl, atol=0.0100001, rtol=0, err_msg=str(path))
    # Account PnL is rounded to cents; allow half a cent plus 0.0001 yuan
    # for numerical accumulation in the unrounded product totals.
    np.testing.assert_allclose(aggregate.cumsum(), account.account_pnl, atol=0.0051, rtol=0, err_msg=str(path))
    equity = cash + account.account_pnl
    previous_equity = equity.shift(fill_value=cash)
    totals = products.groupby("trade_date").agg(
        gross_pnl=("gross_pnl", "sum"), fee=("fee", "sum"), slippage=("slippage", "sum"),
    )
    totals["net_pnl"] = net_pnl
    totals["daily_return"] = (net_pnl / previous_equity).where(previous_equity.gt(0) & equity.gt(0))
    totals["fill_count"] = account[SIDES].sum(axis=1)
    totals["turnover"] = products.groupby("trade_date").turnover_notional.sum() / previous_equity.where(previous_equity.gt(0))
    products["pnl_contribution"] = products.net_pnl / cash
    products["initial_cash"] = cash
    products["run_start"] = int(account.index[0])
    contribution_by_product = products.groupby("product").pnl_contribution
    equity_ratio = 1.0 + contribution_by_product.cumsum()
    previous_ratio = equity_ratio.groupby(products["product"]).shift(fill_value=1.0)
    products["daily_return"] = (products.pnl_contribution / previous_ratio).where(
        previous_ratio.gt(0) & equity_ratio.gt(0),
    )
    return totals, products


def _load_traded_market_minutes(market_root, dates, fills):
    spans = fills.groupby("symbol").trade_date.agg(["min", "max"])
    bars = []
    for date in dates:
        symbols = spans.index[(spans["min"] <= date) & (date <= spans["max"])]
        if not symbols.empty:
            path = market_root / str(date // 10000) / f"{date}.parquet"
            bars.append(pd.read_parquet(path, columns=["ts_code", "trade_time"],
                                        filters=[("ts_code", "in", symbols.tolist())]))
    return pd.concat(bars, ignore_index=True).rename(columns={"ts_code": "symbol"})


def _load_holding_totals(path, market_root, dates, products):
    trade_path = path / "trades.parquet"
    expected = products.set_index(["trade_date", "product"]).trade_count
    if not trade_path.is_file():
        missing = expected[expected.gt(0)].index
        return None, {(date // 10000, product) for date, product in missing}
    fills = pd.read_parquet(trade_path, columns=["trade_date", "fill_id", "symbol", "side", "quantity", "fill_time"])
    traded_products = futures_products(pd.Index(fills.symbol))
    counts = fills.groupby([fills.trade_date, traded_products]).size().rename_axis(["trade_date", "product"])
    if not expected.subtract(counts, fill_value=0).eq(0).all():
        raise ValueError(f"Fill counts differ from product PnL in {path}")
    if fills.empty:
        return None, set()
    market = _load_traded_market_minutes(market_root, dates, fills)
    return futures_daily_holding_totals_by_product(fills, market), set()


def _collect_holding_totals(runs, output, market_root):
    totals, missing = [], set()
    for path, (account, products) in zip(runs, output):
        by_product, unavailable = _load_holding_totals(path, market_root, account.index, products)
        if by_product is not None:
            totals.append(by_product)
        missing.update(unavailable)
    return pd.concat(totals) if totals else None, missing


def load_result(signal, root=FUTURE_RUNS, market_root=None, year=None):
    root = Path(root)
    folder = root / signal
    if market_root is None:
        market_root = root.parent.parent / "future_data/minute"
    if not folder.is_dir():
        raise FileNotFoundError(f"Strategy directory not found: {folder}")
    runs = sorted(path for path in folder.iterdir() if path.is_dir() and len(path.name) == 4 and path.name.isdigit())
    if not runs:
        runs = [folder]
    elif year is not None:
        runs = [path for path in runs if path.name == str(year)]
        if not runs:
            raise FileNotFoundError(f"Strategy has no annual run for {year}: {folder}")
    output = [_load_run(path) for path in runs]
    daily = pd.concat([a for a, _ in output], verify_integrity=True).sort_index()
    if year is not None and not (daily.index // 10000 == year).all():
        raise ValueError(f"Selected run must be wholly within {year}: {folder}")
    products = pd.concat([b for _, b in output], ignore_index=True).sort_values(["trade_date", "product"])
    holding, missing = _collect_holding_totals(runs, output, Path(market_root))
    return daily, products, holding, missing
