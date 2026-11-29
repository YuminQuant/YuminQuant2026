"""Northeast Securities eLSTM over the shared normalized rawbar panel."""
from __future__ import annotations

import math

from yq_ml_alpha.models.exponential_lstm import eLSTM
from yq_ml_alpha.models.rawbar_training import _RawBarAlphaModel, _normalize_panel, _register_panel_stats


class RawBarELSTMAlphaModel(_RawBarAlphaModel):
    architecture = "elstm"
    require_valid_loss = True
    chronological_training = True

    def _normalize_params(self, raw):
        params = super()._normalize_params(raw)
        for name in ("norm_eps", "eps", "min_delta"):
            params[name] = float(params[name])
            if not math.isfinite(params[name]) or params[name] < 0:
                raise ValueError(f"eLSTM {name} must be finite and nonnegative")
        if params["norm_eps"] == 0 or params["eps"] == 0:
            raise ValueError("eLSTM requires positive normalization epsilons")
        return params

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if train_data.empty or valid_data.empty or context.model_search:
            raise ValueError("eLSTM requires separate nonempty train/valid bundles and no model.search")
        if train_data.trade_date.max() >= valid_data.trade_date.min():
            raise ValueError("eLSTM training and validation must be chronological and disjoint")
        super()._fit(train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor)

    def _build_regressor(self, nn):
        import torch

        params = self.params
        panel_stats = getattr(self, "_panel_stats", None)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                _register_panel_stats(self, panel_stats)
                self.recurrent = eLSTM(nn, params["input_size"], params["hidden_size"],
                                       num_layers=params["num_layers"], eps=params["eps"])
                self.norm = nn.LayerNorm(params["hidden_size"], eps=params["norm_eps"])
                self.dropout = nn.Dropout(params["dropout"])
                self.head = nn.Linear(params["hidden_size"], 1)
                for module in self.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)

            def forward(self, values):
                _, last = self.recurrent(_normalize_panel(torch, self, values))
                return self.head(self.dropout(self.norm(last))).squeeze(-1)

        return Network()
