"""Hua Chuang PatchTST with temporal and variable attention on daily bars."""
from __future__ import annotations

from yq_ml_alpha.models.prepared_rawbar_training import PreparedRawBarAlphaModel


class RawBarPatchTSTAlphaModel(PreparedRawBarAlphaModel):
    architecture = "patchtst"

    def _normalize_params(self, raw):
        params = super()._normalize_params({"hidden_size": 32, "num_layers": 1, "dropout": 0.1, **raw})
        for key, default in (("patch_length", 4), ("patch_stride", 2), ("attention_heads", 2),
                             ("feedforward_size", 64), ("base_factors", 50)):
            params[key] = int(params.get(key, default))
        positive_keys = ("patch_length", "patch_stride", "attention_heads", "feedforward_size",
                         "base_factors", "num_layers", "hidden_size")
        if any(params[key] <= 0 for key in positive_keys):
            raise ValueError("PatchTST patch, attention, layer and output dimensions must be positive")
        if params["hidden_size"] % params["attention_heads"]:
            raise ValueError("PatchTST hidden_size must be divisible by attention_heads")
        span = params["sequence_length"] - params["patch_length"]
        if span < 0 or span % params["patch_stride"] or params["patch_stride"] > params["patch_length"]:
            raise ValueError("PatchTST patches must cover the sequence through the latest session")
        return params

    def _build_regressor(self, nn):
        import torch

        variables = self.params["input_size"]
        width = self.params["hidden_size"]
        patch = self.params["patch_length"]
        stride = self.params["patch_stride"]
        patch_count = (self.params["sequence_length"] - patch) // stride + 1
        token_count = patch_count + 1
        heads = self.params["attention_heads"]
        feedforward_size = self.params["feedforward_size"]
        dropout = self.params["dropout"]
        depth = self.params["num_layers"]
        factor_count = self.params["base_factors"]

        class EncoderBlock(nn.Module):
            def __init__(self, summary_only):
                super().__init__()
                self.summary_only = summary_only
                self.time_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
                self.variable_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
                self.time_norm = nn.LayerNorm(width)
                self.feature_norm = nn.LayerNorm(width)
                self.variable_norm = nn.LayerNorm(width)
                self.feedforward = nn.Sequential(
                    nn.Linear(width, feedforward_size), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(feedforward_size, width),
                )
                self.dropout = nn.Dropout(dropout)

            def forward(self, x):
                stocks = x.shape[0]
                by_variable = x.reshape(stocks * variables, token_count, width)
                # Only the final summary query is scored. Its keys and values include all observed patches.
                query = by_variable[:, :1] if self.summary_only else by_variable
                update, _ = self.time_attention(query, by_variable, by_variable, need_weights=False)
                x = self.time_norm(query + self.dropout(update))
                x = self.feature_norm(x + self.dropout(self.feedforward(x)))
                positions = query.shape[1]
                x = x.reshape(stocks, variables, positions, width)
                by_time = x.transpose(1, 2).reshape(stocks * positions, variables, width)
                update, _ = self.variable_attention(by_time, by_time, by_time, need_weights=False)
                x = self.variable_norm(by_time + self.dropout(update))
                return x.reshape(stocks, positions, variables, width).transpose(1, 2)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Linear(patch, width)
                self.summary = nn.Parameter(torch.zeros(1, 1, 1, width))
                self.positions = nn.Parameter(torch.empty(1, 1, token_count, width))
                nn.init.normal_(self.positions, std=0.02)
                self.encoder = nn.Sequential(*(EncoderBlock(layer == depth - 1) for layer in range(depth)))
                self.head = nn.Linear(variables * width, factor_count)

            def forward_factors(self, x):
                bars = x.transpose(1, 2)
                tokens = self.embedding(bars.unfold(-1, patch, stride))
                summary = self.summary.expand(x.shape[0], variables, -1, -1)
                hidden = self.encoder(torch.cat((summary, tokens), dim=2) + self.positions)
                return self.head(hidden[:, :, 0].reshape(x.shape[0], variables * width))

            def forward(self, x):
                return self.forward_factors(x).mean(dim=-1)

        return Model()
