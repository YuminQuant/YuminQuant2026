"""Calculations shared by market-bar input providers."""
from __future__ import annotations

import pandas as pd


def derived_minute_free_float_turnover(bars, basic):
    """Interval turnover in percent. Bar volume is shares; daily free_share is ten thousand shares."""
    free_shares = pd.to_numeric(bars["ts_code"].map(basic.set_index("ts_code")["free_share"]), errors="coerce")
    volume = pd.to_numeric(bars["volume"], errors="coerce")
    return volume.where(volume >= 0) / (100.0 * free_shares.where(free_shares > 0))
