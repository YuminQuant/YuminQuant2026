"""Shared lazy market/style inputs and label-free date-wise prediction."""
from __future__ import annotations

from yq_ml_alpha.data.training_sections import materialize_sections
from yq_ml_alpha.features.market_style_sequence import normalize_market_style
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel


class MarketStyleAlphaModel(DailySequenceAlphaModel):
    def _source(self, bundle):
        source = super()._source(bundle)
        if not hasattr(source, "normalization"):
            raise ValueError(f"{type(self).__name__} requires matching observed market/style histories")
        return source

    def _inputs(self, bundle, date, frame):
        source = self._source(bundle)
        symbols = frame.ts_code.tolist()
        if sorted(symbols) != source.symbols(int(date)):
            raise ValueError("market/style normalization requires the complete eligible date cross-section")
        return normalize_market_style(source.get(int(date), symbols), mode=source.normalization, eps=self.params["eps"])

    def _training_inputs(self, bundle, sections):
        """Prepare the fixed, narrow market/style panels once per split."""
        return materialize_sections(((date, frame) for date, (frame, _, _) in sections.items()),
                                    lambda date, frame: self._inputs(bundle, date, frame))
