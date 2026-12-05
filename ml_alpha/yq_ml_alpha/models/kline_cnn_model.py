"""Guangfa I20R20 image classifier with per-date neutralized top-tercile scores."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.kline_coordinates import (
    CHART_DAYS, COORDINATES, IMAGE_SIZE, MACD_ZERO, VOLUME_BOTTOM, KlineCoordinateProvider,
)
from yq_ml_alpha.features.neutralization import CiticSizeNeutralizer
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel


def _terciles(frame, label):
    values = frame[label].replace([np.inf, -np.inf], np.nan)
    by_date = values.groupby(frame["trade_date"], sort=False)
    ranks = (by_date.rank(method="average") - 0.5) / by_date.transform("count")
    labels = np.floor(ranks * 3).where(values.notna())
    return frame.assign(**{label: labels.astype(np.float32)})


def _rasterize(torch, coordinates, rows, phase):
    # Each session has ten pixel columns. Use the center for the wick and
    # interpolate line coordinates between successive session centers.
    coords = coordinates.round().long()
    opening, high, low, close, ma5, ma10, volume, dif, dea, hist = coords.unbind(dim=-1)
    rising = close <= opening
    wick = (rows >= high[:, None]) & (rows <= low[:, None])
    top, bottom = torch.minimum(opening, close), torch.maximum(opening, close)
    body = (rows >= top[:, None]) & (rows <= bottom[:, None])
    volume_mask = (rows >= volume[:, None]) & (rows <= VOLUME_BOTTOM)
    hist_mask = (rows >= hist.clamp(max=MACD_ZERO)[:, None]) & (rows <= hist.clamp(min=MACD_ZERO)[:, None])
    hist_mask &= (hist != MACD_ZERO)[:, None]
    image = coordinates.new_zeros((len(coords), 3, IMAGE_SIZE, CHART_DAYS, IMAGE_SIZE // CHART_DAYS))
    for channel, direction, macd_sign in ((0, rising, hist < MACD_ZERO), (1, ~rising, hist > MACD_ZERO)):
        image[:, channel, :, :, 5] = wick & direction[:, None]
        image[:, channel, :, :, 3:8].masked_fill_((body & direction[:, None]).unsqueeze(-1), 1.0)
        image[:, channel, :, :, 3:8].masked_fill_((volume_mask & direction[:, None]).unsqueeze(-1), 1.0)
        image[:, channel, :, :, 3:8].masked_fill_((hist_mask & macd_sign[:, None]).unsqueeze(-1), 1.0)
    image = image.flatten(3)
    for line, channels in ((ma5, (0, 1)), (ma10, (1, 2)), (dif, (0, 2)), (dea, (0, 1, 2))):
        start = line[:, :-1, None]
        interpolated = start + (line[:, 1:, None] - start) * phase
        ys = torch.cat((interpolated.flatten(1), line[:, -1:]), dim=1).round().long()
        for channel in channels:
            image[:, channel, :, 5:5 + ys.shape[1]].scatter_(1, ys[:, None], 1.0)
    return image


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
                image = _rasterize(torch, coordinates, self.rows, self.phase)
                return self.head(self.encoder(image).flatten(1))

            def forward(self, coordinates):
                return self.logits(coordinates).softmax(dim=1)[:, 2]

        return ImageCNN()

    @staticmethod
    def _classification_loss(torch, logits, labels):
        # Ignore invalid return labels, including rows retained by a direct caller.
        target = labels.nan_to_num(nan=-100, posinf=-100, neginf=-100).long()
        losses = torch.nn.functional.cross_entropy(logits, target, reduction="sum", ignore_index=-100)
        return losses / (target != -100).sum().clamp_min(1)

    def _training_loss(self, torch, inputs, target):
        return self._classification_loss(torch, self.model.logits(inputs), target)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if valid_data.empty:
            raise ValueError("K-line CNN requires an independent validation set")
        fit_bar_panel(
            self, _terciles(train_data, context.label_column), _terciles(valid_data, context.label_column), context,
            train_tensor=train_tensor, valid_tensor=valid_tensor, prepared_inputs=train_tensor is not None,
            validation_loss=self._classification_loss, validation_forward=lambda model: model.logits,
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
