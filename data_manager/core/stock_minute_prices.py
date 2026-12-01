"""Self-contained checks for raw stock-minute OHLC prices."""

from dataclasses import dataclass

import numpy as np


OHLC = ("open", "high", "low", "close")
ORDER_OF_MAGNITUDE = 10.0


@dataclass
class MinutePriceCheck:
    invalid: np.ndarray
    isolated: np.ndarray
    mixed_scale: np.ndarray
    inverted: np.ndarray
    empty: np.ndarray

    @property
    def affected(self):
        return (self.invalid | self.isolated).any(axis=1) | self.mixed_scale | self.inverted


def _inverted(prices):
    open_price, high, low, close = prices.T
    return (high < np.maximum(open_price, close)) | (low > np.minimum(open_price, close)) | (high < low)


def inspect_minute_prices(prices, volume, amount):
    """Classify a matrix of minute OHLC rows in OHLC column order."""
    prices = np.asarray(prices, dtype=np.float64)
    invalid = ~np.isfinite(prices) | (prices <= 0)
    isolated = np.zeros_like(invalid)
    for field in range(len(OHLC)):
        first, second, third = (i for i in range(len(OHLC)) if i != field)
        lower = np.minimum(np.minimum(prices[:, first], prices[:, second]), prices[:, third])
        upper = np.maximum(np.maximum(prices[:, first], prices[:, second]), prices[:, third])
        coherent = (lower > 0) & np.isfinite(upper) & (upper / ORDER_OF_MAGNITUDE < lower)
        value = prices[:, field]
        isolated[:, field] = coherent & ~invalid[:, field] & (
            (value / ORDER_OF_MAGNITUDE >= upper) | (value <= lower / ORDER_OF_MAGNITUDE)
        )
    valid = ~invalid.any(axis=1)
    mixed_scale = (valid & ~isolated.any(axis=1)
                   & (prices.max(axis=1) / ORDER_OF_MAGNITUDE >= prices.min(axis=1)))
    empty = (prices == 0).all(axis=1) & (np.asarray(volume) == 0) & (np.asarray(amount) == 0)
    return MinutePriceCheck(invalid, isolated, mixed_scale, valid & _inverted(prices), empty)


def repair_minute_prices(prices, check):
    """Fill a lone bad high/low conservatively and mark unresolved prices missing."""
    prices = np.asarray(prices, dtype=np.float64)
    repaired = prices.copy()
    bad = check.invalid | check.isolated
    repaired[bad] = np.nan
    single = bad.sum(axis=1) == 1
    open_price, high, low, close = prices.T
    open_close_high = np.maximum(open_price, close)
    open_close_low = np.minimum(open_price, close)
    # Without a credible remaining low/high, a lone price cannot be estimated.
    high_rows = single & bad[:, 1] & (low <= open_close_low) & (open_close_high / ORDER_OF_MAGNITUDE < low)
    low_rows = single & bad[:, 2] & (high >= open_close_high) & (high / ORDER_OF_MAGNITUDE < open_close_low)
    repaired[high_rows, 1] = open_close_high[high_rows]
    repaired[low_rows, 2] = open_close_low[low_rows]
    unresolved = check.mixed_scale | _inverted(repaired) | (check.inverted & ~bad.any(axis=1))
    repaired[unresolved] = np.nan
    return repaired, high_rows | low_rows


def valid_refetched_minutes(prices, volume, amount):
    """Accept source rows whose prices and reported activity agree."""
    prices = np.asarray(prices, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    amount = np.asarray(amount, dtype=np.float64)
    check = inspect_minute_prices(prices, volume, amount)
    finite = np.isfinite(volume) & np.isfinite(amount)
    vwap = np.divide(amount, volume, out=np.zeros_like(amount), where=finite & (volume > 0))
    tick = 0.01
    activity_ok = (
        ((volume == 0) & (amount == 0))
        | ((volume > 0) & (amount > 0) & (vwap >= prices[:, 2] - tick) & (vwap <= prices[:, 1] + tick))
    )
    return ~check.affected & finite & activity_ok
