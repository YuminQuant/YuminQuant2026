"""Hua Chuang patch-based TSMixer with three gated mixing axes."""
from __future__ import annotations

from yq_ml_alpha.models.prepared_rawbar_training import PreparedRawBarAlphaModel


class RawBarTSMixerAlphaModel(PreparedRawBarAlphaModel):
    architecture = "tsmixer"

    def _normalize_params(self, raw):
        params = super()._normalize_params({"hidden_size": 16, "num_layers": 1, "dropout": 0.1, **raw})
        for key, default in (("patch_length", 4), ("patch_stride", 2), ("expansion", 2), ("base_factors", 50)):
            params[key] = int(params.get(key, default))
        positive_keys = ("patch_length", "patch_stride", "expansion", "base_factors", "num_layers", "hidden_size")
        if any(params[key] <= 0 for key in positive_keys):
            raise ValueError("TSMixer patch, layer and output dimensions must be positive")
        span = params["sequence_length"] - params["patch_length"]
        if span < 0 or span % params["patch_stride"] or params["patch_stride"] > params["patch_length"]:
            raise ValueError("TSMixer patches must cover the sequence through the latest session")
        return params

    def _build_regressor(self, nn):
        import torch

        variables = self.params["input_size"]
        width = self.params["hidden_size"]
        patch = self.params["patch_length"]
        stride = self.params["patch_stride"]
        patch_count = (self.params["sequence_length"] - patch) // stride + 1
        expansion = self.params["expansion"]
        dropout = self.params["dropout"]
        depth = self.params["num_layers"]
        factor_count = self.params["base_factors"]

        class GatedMixer(nn.Module):
            def __init__(self, size):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Linear(size, size * expansion), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(size * expansion, size),
                )
                self.gate = nn.Linear(size, size)
                self.dropout = nn.Dropout(dropout)
                self.norm = nn.LayerNorm(size)

            def forward(self, x):
                update = self.network(x)
                return self.norm(x + self.dropout(update * self.gate(update).softmax(dim=-1)))

        class MixerBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.time_mixer = GatedMixer(patch_count)
                self.feature_mixer = GatedMixer(width)
                self.variable_mixer = GatedMixer(variables)

            def forward(self, x):
                x = self.time_mixer(x.transpose(2, 3)).transpose(2, 3)
                x = self.feature_mixer(x)
                return self.variable_mixer(x.transpose(1, 3)).transpose(1, 3)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Linear(patch, width)
                self.positions = nn.Parameter(torch.empty(1, 1, patch_count, width))
                nn.init.normal_(self.positions, std=0.02)
                self.blocks = nn.Sequential(*(MixerBlock() for _ in range(depth)))
                self.temporal_summary = nn.Linear(width * patch_count, width)
                self.head = nn.Linear(variables * width, factor_count)

            def forward_factors(self, x):
                bars = x.transpose(1, 2)
                tokens = self.embedding(bars.unfold(-1, patch, stride)) + self.positions
                hidden = self.blocks(tokens).transpose(2, 3).flatten(2)
                return self.head(self.temporal_summary(hidden).flatten(1))

            def forward(self, x):
                return self.forward_factors(x).mean(dim=-1)

        return Model()
