from __future__ import annotations

from yq_ml_alpha.models.market_attention import (
    gated_residual_readout_type, market_token_attention_type, normalize_market_attention,
)
from yq_ml_alpha.models.relative_bar_training import RelativeBarICModel


class CrossGRU2AlphaModel(RelativeBarICModel):
    """Two temporal patch scales followed by market-token stock attention."""

    def _normalize_params(self, raw):
        params = normalize_market_attention(super()._normalize_params(raw))
        fine, coarse = (int(value) for value in params["patch_sizes"])
        length = params["sequence_length"]
        if not 0 < fine < coarse <= length or length % fine or length % coarse:
            raise ValueError("patch_sizes must increase and both divide sequence_length")
        params["patch_sizes"] = [fine, coarse]
        return params

    def _build_regressor(self, nn):
        params = self.params
        width, heads = params["hidden_size"], params["attention_heads"]
        fine, coarse = params["patch_sizes"]

        class CrossGRU2(nn.Module):
            def __init__(self):
                super().__init__()
                self.fine_patch = nn.Conv1d(params["input_size"], width, fine, stride=fine)
                self.coarse_patch = nn.Conv1d(params["input_size"], width, coarse, stride=coarse)
                self.fine_gru = nn.GRU(width, width, batch_first=True)
                self.coarse_gru = nn.GRU(width, width, batch_first=True)
                self.temporal_attention = nn.MultiheadAttention(width, heads, batch_first=True)
                self.cross_section = market_token_attention_type(nn)(width, heads, params["market_tokens"])
                self.readout = gated_residual_readout_type(nn)(width, params["ffn_multiplier"], params["base_factors"])

            def encode(self, inputs):
                channels = inputs.transpose(1, 2)
                fine_tokens = self.fine_patch(channels).transpose(1, 2)
                coarse_tokens = self.coarse_patch(channels).transpose(1, 2)
                _, last = self.fine_gru(fine_tokens)
                coarse, _ = self.coarse_gru(coarse_tokens)
                query = last.transpose(0, 1)
                mixed = self.temporal_attention(query, coarse, coarse, need_weights=False)[0]
                return (query + mixed).squeeze(1)

            def forward_encoded(self, stocks):
                return self.readout(stocks, self.cross_section(stocks))

            def forward(self, inputs):
                return self.forward_encoded(self.encode(inputs))

        return CrossGRU2()
