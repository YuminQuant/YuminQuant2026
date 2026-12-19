"""Join the frozen R0 representation with rolling market inputs for report 15."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.bar_panel import BAR_FEATURES
from yq_ml_alpha.features.rawbar import RawBarProvider
from yq_ml_alpha.features.siglip_embeddings import VISUAL_COLUMNS, SiglipEmbeddingProvider


STYLE_COLUMNS = ["DIVIDEND_YIELD", "GROWTH", "LIQUIDITY", "MOMENTUM", "QUALITY",
                 "SENTIMENT", "SIZE", "VALUE", "VOLATILITY"]
VISUAL_AVAILABLE = "visual_available"


class SiglipFusionProvider(SiglipEmbeddingProvider):
    requires_full_cross_section = True

    def __init__(self, config):
        super().__init__(config)
        params = config.features.params
        self.raw = RawBarProvider(Path(config.data_root) / "chn_stock_data/daily/pv", list(BAR_FEATURES),
                                  {"lookback_sessions": params["lookback_sessions"]})
        self.barra_root = Path(config.data_root) / "barra/stock/daily/CNE6"
        self.feature_columns = [*VISUAL_COLUMNS, VISUAL_AVAILABLE, *self.raw.feature_columns, *STYLE_COLUMNS]

    def set_calendar_dates(self, dates):
        self.dates = dates
        self.positions = {date: i for i, date in enumerate(dates)}

    def load(self, trade_date):
        return shared_prediction_day(
            ("siglip_fusion", self.root, self.raw.root, self.barra_root, self.raw.lookback_sessions, trade_date),
            lambda: self._load_section(trade_date),
        ).copy(deep=False)

    def _load_section(self, trade_date):
        position = self.positions[trade_date]
        start = position + 1 - self.raw.lookback_sessions
        if start < 0:
            return pd.DataFrame(columns=["trade_date", "ts_code", *self.feature_columns])
        bars = self.raw.load_window(trade_date, self.dates[start:position + 1])
        visual = super().load(trade_date)
        styles = read_keyed_daily(self.barra_root, trade_date, STYLE_COLUMNS).set_index("ts_code")
        exposure = styles.reindex(index=bars.ts_code, columns=STYLE_COLUMNS).to_numpy(dtype=np.float32, na_value=np.nan)
        style = pd.DataFrame(exposure, columns=STYLE_COLUMNS, index=bars.index)
        centered = style - style.mean()
        bars = pd.concat([bars, centered.div(style.std().replace(0, np.nan)).fillna(0)], axis=1)
        visual[VISUAL_AVAILABLE] = np.float32(1)
        merged = bars.merge(visual, on=["trade_date", "ts_code"], how="left", validate="one_to_one")
        merged[VISUAL_AVAILABLE] = merged[VISUAL_AVAILABLE].fillna(0)
        return merged

    def close(self):
        self.raw._session_cache.clear()
        self.raw._tensor_blocks.clear()
