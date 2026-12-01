from __future__ import annotations

from yq_ml_alpha.models.market_attention import gated_residual_readout_type
from yq_ml_alpha.models.relative_bar_training import RelativeBarICModel


class CsAGRUAlphaModel(RelativeBarICModel):
    """GRU with additive stock attention over one full date, also named GA-GRU in report 04."""

    def _build_regressor(self, nn):
        params = self.params
        width = params["hidden_size"]

        class CsAGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.temporal = nn.GRU(params["input_size"], width, batch_first=True)
                self.attention = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
                self.readout = gated_residual_readout_type(nn)(width, params["ffn_multiplier"], params["base_factors"])

            def encode(self, inputs):
                return self.temporal(inputs)[1][-1]

            def forward_encoded(self, stocks):
                weights = self.attention(stocks).squeeze(-1).softmax(dim=0)
                market = weights @ stocks
                return self.readout(stocks, market)

            def forward(self, inputs):
                return self.forward_encoded(self.encode(inputs))

        return CsAGRU()
