from __future__ import annotations

from yq_ml_alpha.models.market_attention import (
    gated_residual_readout_type, market_token_attention_type, normalize_market_attention,
)
from yq_ml_alpha.models.relative_bar_training import RelativeBarICModel


class CrossGRUAlphaModel(RelativeBarICModel):
    """Single-scale GRU with learned market tokens routing a complete stock cross-section."""

    def _normalize_params(self, raw):
        return normalize_market_attention(super()._normalize_params(raw))

    def _build_regressor(self, nn):
        params = self.params
        width = params["hidden_size"]

        class CrossGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.temporal = nn.GRU(params["input_size"], width, batch_first=True)
                self.cross_section = market_token_attention_type(nn)(width, params["attention_heads"], params["market_tokens"])
                self.readout = gated_residual_readout_type(nn)(width, params["ffn_multiplier"], params["base_factors"])

            def encode(self, inputs):
                return self.temporal(inputs)[1][-1]

            def forward_encoded(self, stocks):
                return self.readout(stocks, self.cross_section(stocks))

            def forward(self, inputs):
                return self.forward_encoded(self.encode(inputs))

        return CrossGRU()
