import numpy as np
import pandas as pd

from yq_analysis.common.metrics import annual_return, annual_volatility, sharpe


def _positive_day_stats(pnl):
    profits = pnl[pnl.gt(0)]
    losses = pnl[pnl.lt(0)]
    return {
        "win_rate": pnl.gt(0).mean(),
        "payoff_ratio": profits.mean() / -losses.mean() if not losses.empty else np.nan,
    }


def _return_metrics(returns, periods_per_year):
    valid = np.isfinite(returns).all()
    return {
        "annual_return": annual_return(returns, periods_per_year=periods_per_year) if valid else np.nan,
        "annual_volatility": annual_volatility(returns, periods_per_year=periods_per_year) if valid else np.nan,
        "sharpe": sharpe(returns, periods_per_year=periods_per_year) if valid else np.nan,
    }


def _portfolio_metrics(daily, periods_per_year):
    returns = daily.daily_return
    valid = np.isfinite(returns).all()
    nav = (1 + returns).cumprod()
    drawdown = (nav / nav.cummax().clip(lower=1) - 1).min() if valid else np.nan
    performance = _return_metrics(returns, periods_per_year)
    return {
        "sessions": len(daily),
        "net_pnl": daily.net_pnl.sum(),
        "gross_pnl": daily.gross_pnl.sum(),
        "fees": daily.fee.sum(),
        "slippage_with_spread": daily.slippage.sum(),
        "total_return": nav.iloc[-1] - 1 if valid else np.nan,
        **performance,
        "max_drawdown": drawdown,
        "calmar": performance["annual_return"] / -drawdown if drawdown < 0 else np.nan,
        **_positive_day_stats(daily.net_pnl),
        "fill_count": daily.fill_count.sum(),
        "avg_daily_turnover": daily.turnover.mean(),
    }


def _product_metrics(group, periods_per_year):
    pnl = group.net_pnl
    cumulative = pnl.cumsum()
    contribution = group.pnl_contribution
    return {
        "sessions": len(group),
        "net_pnl": pnl.sum(),
        "gross_pnl": group.gross_pnl.sum(),
        "fees": group.fee.sum(),
        "slippage_with_spread": group.slippage.sum(),
        **_return_metrics(group.daily_return, periods_per_year),
        "annual_pnl_contribution": contribution.mean() * periods_per_year,
        "contribution_sharpe": sharpe(contribution, periods_per_year=periods_per_year),
        "max_drawdown_pnl": (cumulative - cumulative.cummax().clip(lower=0)).min(),
        **_positive_day_stats(pnl),
        "fill_count": group.trade_count.sum(),
        "avg_daily_turnover": group.turnover_rate.mean(),
    }


def _portfolio_table(daily, periods_per_year, *, include_total, year_ranges=False):
    metrics = {"All": _portfolio_metrics(daily, periods_per_year)} if include_total else {}
    metrics.update({
        int(year): _portfolio_metrics(group, periods_per_year)
        for year, group in daily.groupby(daily.index // 10000)
    })
    if year_ranges:
        years = sorted(set(daily.index // 10000))
        for i, first in enumerate(years):
            for last in years[i + 1:]:
                selected = daily.loc[(daily.index // 10000 >= first) & (daily.index // 10000 <= last)]
                metrics[f'{first}-{last}'] = _portfolio_metrics(selected, periods_per_year)
    return pd.DataFrame.from_dict(metrics, orient="index").rename_axis("period")


def _product_table(products, holding, missing, periods_per_year, *, year=None):
    table = pd.DataFrame.from_dict({
        product: _product_metrics(group, periods_per_year)
        for product, group in products.groupby("product", sort=True)
    }, orient="index").rename_axis("product")
    if holding is None:
        table["avg_holding_minutes"] = np.nan
        return table
    if year is not None:
        dates = holding.index.get_level_values("trade_date")
        holding = holding.loc[dates // 10000 == year]
    unavailable = {product for close_year, product in missing if year is None or close_year == year}
    daily_duration = holding.lot_minutes / holding.closed_lots.where(holding.closed_lots.gt(0))
    duration = daily_duration.groupby(level="product").mean().reindex(table.index)
    table["avg_holding_minutes"] = duration.mask(duration.index.isin(unavailable))
    return table


def _pnl_curves(daily, products, *, keep_leading_gaps=False):
    pnl = products.pivot(index="trade_date", columns="product", values="net_pnl").reindex(daily.index)
    curves = pnl.fillna(0.0).cumsum()
    if keep_leading_gaps:
        curves = curves.where(pnl.notna().cummax())
    return curves


def scoped_portfolio_tables(daily, products, scopes, periods_per_year=240):
    """Rebuild each selected portfolio from daily PnL, with annual cash resets."""
    result = {"All": _portfolio_table(daily, periods_per_year, include_total=True, year_ranges=True)}
    cash = products.groupby("trade_date").initial_cash.first().reindex(daily.index)
    runs = products.groupby("trade_date").run_start.first().reindex(daily.index)
    for scope, members in scopes.items():
        selected = products[products['product'].isin(members)]
        totals = selected.groupby('trade_date').agg(
            net_pnl=('net_pnl', 'sum'), gross_pnl=('gross_pnl', 'sum'),
            fee=('fee', 'sum'), slippage=('slippage', 'sum'),
            fill_count=('trade_count', 'sum'), turnover=('turnover_notional', 'sum'),
        ).reindex(daily.index, fill_value=0.0)
        cumulative = totals.net_pnl.groupby(runs).cumsum()
        previous = cash + cumulative - totals.net_pnl
        valid = previous.gt(0) & (cash + cumulative).gt(0)
        totals['daily_return'] = (totals.net_pnl / previous).where(valid)
        totals['turnover'] = totals.turnover / previous.where(previous.gt(0))
        result[scope] = _portfolio_table(totals, periods_per_year, include_total=True, year_ranges=True)
    return result


def build_cta_report_views(daily, products, holding, missing, *, periods_per_year=240, product_scopes=None):
    """Build annual and inclusive year-range views from daily backtest records."""
    tables = {"All": _product_table(products, holding, missing, periods_per_year)}
    for year, group in products.groupby(products.trade_date // 10000):
        tables[int(year)] = _product_table(group, holding, missing, periods_per_year, year=year)
    years = sorted(set(daily.index // 10000))
    for i, first in enumerate(years):
        for last in years[i + 1:]:
            selected = products[products.trade_date.between(first * 10000 + 101, last * 10000 + 1231)]
            spans = holding
            if spans is not None:
                dates = spans.index.get_level_values('trade_date')
                spans = spans.loc[(dates >= first * 10000 + 101) & (dates <= last * 10000 + 1231)]
            unavailable = {(year, product) for year, product in missing if first <= year <= last}
            tables[f'{first}-{last}'] = _product_table(selected, spans, unavailable, periods_per_year)
    curves = _pnl_curves(daily, products, keep_leading_gaps=True)
    views = (_portfolio_table(daily, periods_per_year, include_total=True), tables, curves)
    if product_scopes is not None:
        active = {code: daily.index.get_indexer(group.trade_date.unique()).tolist()
                  for code, group in products.groupby('product')}
        return (*views, scoped_portfolio_tables(daily, products, product_scopes, periods_per_year), active)
    return views

def make_report(daily, products, holding, missing, *, periods_per_year=240, year=None):
    """Return portfolio and product tables and cumulative product PnL."""
    return (
        _portfolio_table(daily, periods_per_year, include_total=year is None),
        _product_table(products, holding, missing, periods_per_year, year=year),
        _pnl_curves(daily, products),
    )
