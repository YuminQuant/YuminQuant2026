"""Hua Chuang ModernTCN with grouped temporal, feature and variable convolutions."""
from __future__ import annotations

from yq_ml_alpha.models.prepared_rawbar_training import PreparedRawBarAlphaModel


class RawBarModernTCNAlphaModel(PreparedRawBarAlphaModel):
    architecture = "moderntcn"

    def _normalize_params(self, raw):
        params = super()._normalize_params({"hidden_size": 16, "num_layers": 1, "dropout": 0.1, **raw})
        for key, default in (("patch_length", 4), ("patch_stride", 2), ("temporal_kernel", 7),
                             ("expansion", 2), ("base_factors", 50)):
            params[key] = int(params.get(key, default))
        positive_keys = ("patch_length", "patch_stride", "temporal_kernel", "expansion",
                         "base_factors", "num_layers", "hidden_size")
        if any(params[key] <= 0 for key in positive_keys):
            raise ValueError("ModernTCN patch, kernel, layer and output dimensions must be positive")
        if params["temporal_kernel"] % 2 != 1:
            raise ValueError("ModernTCN temporal_kernel must be odd")
        span = params["sequence_length"] - params["patch_length"]
        if span < 0 or span % params["patch_stride"] or params["patch_stride"] > params["patch_length"]:
            raise ValueError("ModernTCN patches must cover the sequence through the latest session")
        return params

    def _build_regressor(self, nn):

        variables = self.params["input_size"]
        width = self.params["hidden_size"]
        channels = variables * width
        patch = self.params["patch_length"]
        stride = self.params["patch_stride"]
        patch_count = (self.params["sequence_length"] - patch) // stride + 1
        kernel = self.params["temporal_kernel"]
        expansion = self.params["expansion"]
        dropout = self.params["dropout"]
        depth = self.params["num_layers"]
        factor_count = self.params["base_factors"]

        def pointwise_feedforward(groups):
            return nn.Sequential(
                nn.Conv1d(channels, channels * expansion, 1, groups=groups),
                nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(channels * expansion, channels, 1, groups=groups),
                nn.Dropout(dropout),
            )

        class ConvolutionBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.temporal = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
                self.norm = nn.BatchNorm1d(channels)
                self.feature_mixer = pointwise_feedforward(variables)
                self.variable_mixer = pointwise_feedforward(width)

            def forward(self, x):
                stocks = x.shape[0]
                hidden = self.feature_mixer(self.norm(self.temporal(x)))
                # Reorder channels so each pointwise group mixes the same embedding dimension across variables.
                by_feature = hidden.reshape(stocks, variables, width, patch_count).transpose(1, 2)
                hidden = self.variable_mixer(by_feature.reshape(stocks, channels, patch_count))
                by_variable = hidden.reshape(stocks, width, variables, patch_count).transpose(1, 2)
                return x + by_variable.reshape(stocks, channels, patch_count)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Conv1d(1, width, patch, stride=stride)
                self.blocks = nn.Sequential(*(ConvolutionBlock() for _ in range(depth)))
                self.temporal_summary = nn.Linear(width * patch_count, width)
                self.head = nn.Linear(channels, factor_count)

            def forward_factors(self, x):
                stocks = x.shape[0]
                bars = x.transpose(1, 2).reshape(stocks * variables, 1, x.shape[1])
                tokens = self.embedding(bars).reshape(stocks, channels, patch_count)
                hidden = self.blocks(tokens).reshape(stocks, variables, width * patch_count)
                return self.head(self.temporal_summary(hidden).flatten(1))

            def forward(self, x):
                return self.forward_factors(x).mean(dim=-1)

        return Model()
