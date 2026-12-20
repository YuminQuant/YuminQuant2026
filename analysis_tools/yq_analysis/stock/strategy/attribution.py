"""Daily active return attribution. Inputs use decimal returns and symbol indices."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


# Match the top-level style exposures used by the stock enhancement risk model.
CNE6_STYLES = (
    "SIZE", "VALUE", "GROWTH", "MOMENTUM", "VOLATILITY",
    "LIQUIDITY", "QUALITY", "SENTIMENT", "DIVIDEND_YIELD",
)


def _weighted(weights, returns):
    return weights.dot(returns.reindex(weights.index).fillna(0))


@dataclass
class BarraFit:
    """A single cross-section shared across portfolios on the same day."""

    returns: pd.Series
    exposures: pd.DataFrame
    coefficients: pd.Series
    styles: list[str]

    def attribute(self, active: pd.Series) -> dict[str, float]:
        """Prior close portfolio minus benchmark weights, including off-index names."""
        exposure = self.exposures.T.dot(active.reindex(self.exposures.index).fillna(0))
        contributions = exposure * self.coefficients
        result = contributions.loc[self.styles].to_dict()
        result["ind"] = contributions.iloc[len(self.styles):].sum()
        result["spec"] = _weighted(active, self.returns) - contributions.sum()
        return result


def fit_cne6(returns: pd.Series, exposures: pd.DataFrame, industries: pd.Series) -> BarraFit:
    """Use all nine project styles, excluding descriptors and subfactors."""
    return fit_barra(returns, exposures.loc[:, list(CNE6_STYLES)], industries)


def fit_barra(returns: pd.Series, styles: pd.DataFrame, industries: pd.Series) -> BarraFit:
    """Fit daily adjusted returns on lagged user-selected styles and full industry dummies.

    Equal-weight OLS without intercept. Missing individual exposures use zero.
    Stocks outside the fit still contribute to the portfolio residual.
    """
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    index = returns.index.intersection(styles.index)
    if index.empty:
        raise ValueError("No overlap between returns and prior exposures")
    groups = industries.reindex(index).astype(object).fillna("NA")
    design = pd.concat([
        styles.loc[index].fillna(0).astype(float),
        pd.get_dummies(groups, prefix="industry", dtype=float),
    ], axis=1)
    coef = np.linalg.lstsq(design.to_numpy(), returns.loc[index].to_numpy(), rcond=None)[0]
    return BarraFit(returns, design, pd.Series(coef, index=design.columns), list(styles))


def attribute_sessions(
    active: pd.Series,
    returns: pd.Series,
    overnight: pd.Series,
    *,
    active_return: float,
    prior_equity: float,
    costs: float,
    close: pd.Series,
    fills: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Split daily net active return into carry, trading, expense and reconciliation.

    Both adjusted returns use yesterday's close as denominator. Overnight ends
    at today's open. Fills use symbol, signed_quantity and actual execution price
    (price), with buys positive. Close is unadjusted. Costs are positive currency
    amounts. Unpriced fills are left to reconciliation.
    """
    if not np.isfinite(prior_equity) or prior_equity <= 0:
        raise ValueError("Prior equity must be positive")
    carry = _weighted(active, returns)
    night = _weighted(active, overnight.reindex(returns.dropna().index))
    trade = 0.0
    if fills is not None and not fills.empty:
        move = fills["symbol"].map(close) - fills["price"]
        trade = (move * fills["signed_quantity"]).sum() / prior_equity
    cost = -costs / prior_equity
    return dict(night=night, day=carry-night, trade=trade, cost=cost,
                gap=active_return-carry-trade-cost)


def link_contributions(daily: pd.DataFrame, portfolio: pd.Series,
                       benchmark: pd.Series) -> pd.DataFrame:
    """Link an ordered interval of daily contributions to relative NAV minus one."""
    if not daily.index.equals(portfolio.index) or not daily.index.equals(benchmark.index):
        raise ValueError("Daily inputs must have identical dates")
    if daily.isna().any().any() or not np.allclose(
        daily.sum(axis=1), portfolio - benchmark, atol=1e-10, rtol=0
    ):
        raise ValueError("Daily contributions do not reconcile to active return")
    if (benchmark <= -1).any():
        raise ValueError("Benchmark NAV must stay positive")
    scale = (1 + portfolio).cumprod().shift(fill_value=1) / (1 + benchmark).cumprod()
    return daily.mul(scale, axis=0).cumsum()


def pure_alpha(daily: pd.DataFrame) -> pd.DataFrame:
    """Return daily model-specific contributions before and after trading.

    Input combines BarraFit.attribute and attribute_sessions. The signed
    expense contribution is already negative. Neither series includes the
    reconciliation gap. Unmodelled holdings remain in the specific residual.
    """
    gross = daily["spec"]
    return pd.DataFrame({
        "gross_alpha": gross,
        "net_alpha": gross + daily["trade"] + daily["cost"],
    })
