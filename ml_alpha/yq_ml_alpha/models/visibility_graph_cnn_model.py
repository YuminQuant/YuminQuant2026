"""Guangfa natural visibility graph CNN for forward return terciles."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.visibility_graph import COLUMNS, GRAPH_KEY, VisibilityGraphProvider, packed_width
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.return_classification import return_terciles, tercile_cross_entropy


class VisibilityGraphCNN(BarPanelAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.model.params.get("sequence_length") != config.features.params.get("lookback_sessions"):
            raise ValueError("visibility graph input and model lookbacks must agree")
        return VisibilityGraphProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        widths = [int(width) for width in params["channels"]]
        if params["sequence_length"] < 16 or params["input_size"] != len(COLUMNS):
            raise ValueError("visibility CNN requires at least 16 dates and six daily features")
        if len(widths) != 4 or min(widths) <= 0:
            raise ValueError("visibility CNN requires four positive convolution widths")
        params["channels"] = widths
        return params

    def _build_regressor(self, nn):
        import torch

        params = self.params
        length = params["sequence_length"]

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                widths = [len(COLUMNS), *params["channels"]]
                layers = []
                for inputs, outputs in zip(widths, widths[1:]):
                    layers.extend((nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)))
                self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
                self.head = nn.Linear(widths[-1], 3)
                for layer in self.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
                # Both directions read the same packed bit. The diagonal mask stays zero.
                left, right = torch.triu_indices(length, length, offset=1)
                edges = torch.arange(len(left))
                offsets = torch.zeros((length, length), dtype=torch.long)
                masks = torch.zeros((length, length), dtype=torch.uint8)
                offsets[left, right] = offsets[right, left] = edges // 8
                masks[left, right] = masks[right, left] = (1 << (edges % 8)).to(torch.uint8)
                self.register_buffer("byte_offsets", offsets.flatten(), persistent=False)
                self.register_buffer("bit_masks", masks.flatten(), persistent=False)

            def adjacency(self, packed):
                matrix = packed.index_select(2, self.byte_offsets)
                matrix.bitwise_and_(self.bit_masks).ne_(0)
                return matrix.view(len(packed), len(COLUMNS), length, length).to(self.head.weight.dtype)

            def logits(self, packed):
                return self.head(self.encoder(self.adjacency(packed)).flatten(1))

            def forward(self, packed):
                return self.logits(packed).softmax(dim=1)[:, 2]

        return Network()

    def _training_loss(self, torch, inputs, target):
        return tercile_cross_entropy(torch, self.model.logits(inputs), target)

    def _packed(self, bundle):
        tensor = (bundle.tensors or {}).get(GRAPH_KEY)
        length = len(bundle.feature_columns) // len(COLUMNS)
        if (tensor is None or tensor.dtype != np.uint8 or tensor.ndim != 3
                or tensor.shape != (len(bundle.frame), len(COLUMNS), length)):
            raise ValueError("visibility CNN requires packed uint8 graph inputs aligned to the section")
        return tensor

    def fit_bundle(self, train_bundle, valid_bundle, context):
        self._fit(train_bundle.frame, valid_bundle.frame, context,
                  train_tensor=self._packed(train_bundle), valid_tensor=self._packed(valid_bundle))

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if train_tensor is None or valid_tensor is None or valid_data.empty:
            raise ValueError("visibility CNN requires packed training and validation graphs")
        expected = (len(COLUMNS), packed_width(int(context.model_params["sequence_length"])))
        if train_tensor.shape[1:] != expected or valid_tensor.shape[1:] != expected:
            raise ValueError("visibility CNN packed input must match configured graph width")
        fit_bar_panel(
            self, return_terciles(train_data, context.label_column), return_terciles(valid_data, context.label_column),
            context, train_tensor=train_tensor, valid_tensor=valid_tensor, prepared_inputs=True,
            validation_loss=tercile_cross_entropy, validation_forward=lambda model: model.logits,
            loss_name="return_tercile_cross_entropy", train_loss_log_key="visibility_cross_entropy",
            missing_loss_error="visibility CNN requires usable validation cross-sections", require_valid_loss=True,
        )

    def predict(self, data, context):
        raise ValueError("visibility CNN prediction requires a packed graph dataset bundle")

    def predict_bundle(self, bundle, context):
        tensor = self._packed(bundle)
        if tensor.shape[2] != packed_width(self.params["sequence_length"]):
            raise ValueError("visibility CNN prediction graph width differs from the checkpoint")
        return self._predict_tensor(bundle.frame, tensor, context)

    def _prediction_tensor_batch(self, tensor, rows):
        return np.ascontiguousarray(tensor[rows])
