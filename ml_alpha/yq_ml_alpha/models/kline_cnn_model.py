"""Guangfa I20R20 image classifier with per-date neutralized top-tercile scores."""
from __future__ import annotations

from yq_ml_alpha.features.kline_coordinates import (
    CHART_DAYS, COORDINATES, IMAGE_SIZE, KlineCoordinateProvider, rasterize,
)
from yq_ml_alpha.features.neutralization import CiticSizeNeutralizer
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.return_classification import return_terciles, tercile_cross_entropy


class KlineCNN20d(BarPanelAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        return KlineCoordinateProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        if (params["sequence_length"], params["input_size"]) != (CHART_DAYS, len(COORDINATES)):
            raise ValueError("K-line CNN requires the I20 coordinate layout")
        channels = tuple(int(width) for width in params["channels"])
        if len(channels) != 4 or min(channels) <= 0:
            raise ValueError("K-line CNN requires four positive convolution widths")
        params["channels"] = list(channels)
        return params

    def _build_regressor(self, nn):
        import torch

        params = self.params

        class ImageCNN(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                widths = [3, *params["channels"]]
                for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
                    conv = nn.Conv2d(inputs, outputs, kernel_size=6 if i == 0 else 3)
                    layers.extend((conv, nn.BatchNorm2d(outputs), nn.LeakyReLU(), nn.MaxPool2d(2)))
                self.encoder = nn.Sequential(*layers)
                self.head = nn.Sequential(nn.Dropout(params["dropout"]), nn.Linear(widths[-1] * 10 * 10, 3))
                for layer in self.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
                self.register_buffer("rows", torch.arange(IMAGE_SIZE).view(1, IMAGE_SIZE, 1), persistent=False)
                self.register_buffer("phase", torch.arange(10).float() / 10, persistent=False)

            def logits(self, coordinates):
                image = rasterize(torch, coordinates, self.rows, self.phase)
                return self.head(self.encoder(image).flatten(1))

            def forward(self, coordinates):
                return self.logits(coordinates).softmax(dim=1)[:, 2]

        return ImageCNN()

    def _training_loss(self, torch, inputs, target):
        return tercile_cross_entropy(torch, self.model.logits(inputs), target)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if valid_data.empty:
            raise ValueError("K-line CNN requires an independent validation set")
        fit_bar_panel(
            self, return_terciles(train_data, context.label_column), return_terciles(valid_data, context.label_column), context,
            train_tensor=train_tensor, valid_tensor=valid_tensor, prepared_inputs=train_tensor is not None,
            validation_loss=tercile_cross_entropy, validation_forward=lambda model: model.logits,
            loss_name="return_tercile_cross_entropy", train_loss_log_key="kline_cross_entropy",
            missing_loss_error="K-line CNN requires usable validation cross-sections", require_valid_loss=True,
        )

    def _neutralize(self, frame, score, context):
        if score.empty:
            return score
        if not hasattr(self, "_output_neutralizer"):
            self._output_neutralizer = CiticSizeNeutralizer(
                context.data_root / self.params["industry_path"],
                context.data_root / self.params["barra_root"],
            )
        return self._output_neutralizer.apply(frame, score)

    def predict(self, data, context):
        return self._neutralize(data, super().predict(data, context), context)

    def predict_bundle(self, bundle, context):
        return self._neutralize(bundle.frame, super().predict_bundle(bundle, context), context)
