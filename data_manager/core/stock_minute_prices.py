"""Repairs for outlying stock-minute high and low prices."""

import numpy as np


def minute_price_repairs(open_price, high, low, close):
    """Return the rows and replacement values for each side of the bar."""
    close = np.asarray(close, dtype=np.float64)
    open_price = np.asarray(open_price, dtype=np.float64)
    valid_close = np.isfinite(close) & (close > 0)
    valid_open = np.isfinite(open_price) & (open_price > 0)
    opening = np.where(valid_open, open_price, close)
    high_rows = valid_close & (np.asarray(high, dtype=np.float64) > close * 1.3)
    low_rows = valid_close & (np.asarray(low, dtype=np.float64) < close * 0.7)
    return (
        (high_rows, np.maximum(close[high_rows], opening[high_rows])),
        (low_rows, np.minimum(close[low_rows], opening[low_rows])),
    )
