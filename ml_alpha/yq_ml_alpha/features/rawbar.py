from __future__ import annotations

from pathlib import Path

import numpy as np

from yq_ml_alpha.data.stores import read_daily
from yq_ml_alpha.features.bar_panel import BAR_FEATURES, DAILY_REQUIRED_COLUMNS, BarPanelProvider


class RawBarProvider(BarPanelProvider):
    """Adjusted daily prices normalized by current close; volume by current volume."""

    def __init__(self, root, columns, params=None):
        params = dict(params or {})
        params.update(source_frequency="daily", bar_size=1, time_series_scale="none", strict=True)
        super().__init__(root, columns, params)
        if self.output_features != BAR_FEATURES:
            raise ValueError("rawbar requires open, high, low, close, vwap, volume in that order")
        self.adj_root = Path(params.get("adj_root", self.root.parent / "adj_factor"))

    def _read_prepared_session(self, trade_date):
        source = read_daily(self.root, trade_date, DAILY_REQUIRED_COLUMNS)
        return self._prepare_daily_bar_columns(self._adjust_daily(trade_date, source))

    def _adjust_daily(self, trade_date, source):
        if source.empty:
            return source
        adjustment = read_daily(self.adj_root, trade_date, ["adj_factor"])
        if adjustment.empty:
            raise FileNotFoundError(f"rawbar missing adjustment factors: {trade_date} under {self.adj_root}")
        session = source.merge(adjustment[["ts_code", "adj_factor"]], on="ts_code", how="left", validate="one_to_one")
        factor = session["adj_factor"].astype("float64")
        valid = np.isfinite(factor) & (factor > 0)
        session = session.loc[valid].copy()
        for column in ["open", "high", "low", "close", "amount"]:
            # Adjusting amount also adjusts the VWAP computed from amount and volume.
            session[column] = session[column].astype("float64") * factor.loc[valid]
        return session.drop(columns="adj_factor")

    def _finalize_tensor_window(self, trade_date, symbols, tensor, tensor_key):
        close, volume = tensor[:, -1, 3], tensor[:, -1, 5]
        valid = np.isfinite(close) & (close > 0) & np.isfinite(volume) & (volume > 0)
        skipped = int((~valid).sum())
        if skipped:
            tensor, close, volume = tensor[valid], close[valid], volume[valid]
            symbols = [symbol for symbol, keep in zip(symbols, valid) if keep]
        else:
            close, volume = close.copy(), volume.copy()
        tensor[:, :, :5] /= close[:, None, None]
        tensor[:, :, 5] /= volume[:, None]
        window = super()._finalize_tensor_window(
            trade_date, symbols, tensor, tensor_key, already_scaled=True,
        )
        window.skipped_nonfinite += skipped
        return window
