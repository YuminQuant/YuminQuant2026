from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd




LEGS = ["long", "short"]
SECTOR_PREFIX = "sector:"


def orient_future_returns(frame: pd.DataFrame, direction: pd.Series) -> pd.DataFrame:
    """Sign the long and short legs using the supplied product direction."""
    positive = direction.gt(0)
    valid = direction.gt(0) | direction.lt(0)
    upper, lower = frame["long_rtn"], frame["short_rtn"]
    return pd.DataFrame({
        "long": upper.where(positive, lower).where(valid),
        "short": -lower.where(positive, upper).where(valid),
    })


def make_future_backtest_report(
    summary: pd.DataFrame, sectors: pd.DataFrame, *, direction: pd.Series | None = None,
) -> dict:
    """Prepare period means for one physical output."""
    if summary.ts_code.duplicated().any() or not summary.ts_code.eq("all").any():
        raise ValueError("Expected one interval per scope for a single factor_id")
    indexed = summary.set_index("ts_code")
    products = indexed.loc[~indexed.index.str.startswith(SECTOR_PREFIX) & (indexed.index != "all")]
    if not products.index.difference(sectors.index).empty:
        raise ValueError("Unknown product in futures summary")
    if direction is None:
        direction = np.sign(products["ic"])
    directed = orient_future_returns(products, direction.reindex(products.index))
    product = directed.assign(net=products.holding_rtn, trade_num=products.trade_num)
    groups = indexed.loc[indexed.index.str.startswith(SECTOR_PREFIX)].copy()
    groups.index = groups.index.str.removeprefix(SECTOR_PREFIX)
    groups = groups.reindex([code for code in sectors.abbr.unique() if code in groups.index])
    legs = directed.join(sectors["abbr"]).dropna(subset=LEGS).groupby("abbr", observed=True)[LEGS].mean()
    sector = legs.reindex(groups.index).assign(net=groups.holding_rtn, trade_num=groups.trade_num)
    all_scopes = pd.concat([indexed.loc[["all"]].rename(index={"all":"All"}), groups]).rename_axis("sector")
    return {
        "market": indexed.loc["all"],
        "product": product,
        "sector": sector.rename_axis("sector"),
        "sector_ic": all_scopes[["ic", "cosic"]],
        "scope_metrics": all_scopes,
    }


def make_future_sector_metrics(report: Mapping, sectors: pd.DataFrame, *, periods_per_year: int = 240) -> pd.DataFrame:
    """Return All and sector performance from interval summaries."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    frame = report["scope_metrics"]
    annual = frame.holding_rtn * periods_per_year / 10000
    return frame[["ic", "cosic", "holding_rtn", "holding_minutes", "trade_num", "return_days", "payoff_ratio"]].assign(
        annual_return_pct=annual * 100,
        win_rate_pct=100 * frame.win_rate,
        calmar=annual / (-frame.max_drawdown).where(frame.max_drawdown < 0),
        sharpe=frame.sharpe * np.sqrt(periods_per_year / 240),
        max_drawdown_pct=frame.max_drawdown * 100,
    )
