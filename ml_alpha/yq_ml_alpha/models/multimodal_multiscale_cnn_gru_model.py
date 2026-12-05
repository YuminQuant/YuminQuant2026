"""Four-branch Guangfa price/volume model with shared regression and classification heads."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yq_ml_alpha.features.kline_coordinates import CHART_DAYS, IMAGE_SIZE, rasterize
from yq_ml_alpha.features.multimodal_market import (
    BRANCH_WIDTHS,
    MultimodalMarketProvider,
)
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.return_classification import (
    return_terciles,
    tercile_cross_entropy,
)
from yq_ml_alpha.models.torch_support import (
    _device,
    _release_torch_memory,
    _torch_modules,
)


CLASS_TARGET = "__return_tercile"


class MultimodalMultiscaleCNNGRU(BarPanelAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        return MultimodalMarketProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        widths = [int(width) for width in params["cnn_channels"]]
        if (params["sequence_length"], params["input_size"]) != (
            CHART_DAYS,
            sum(BRANCH_WIDTHS),
        ):
            raise ValueError("multimodal CNN-GRU requires the four 20-step inputs")
        if len(widths) != 4 or min(widths) <= 0:
            raise ValueError("multimodal CNN-GRU requires four positive CNN widths")
        params["cnn_channels"] = widths
        for key in ("image_embedding", "fusion_width"):
            params[key] = int(params[key])
        for key in ("regression_weight", "classification_weight"):
            params[key] = float(params[key])
            if not np.isfinite(params[key]) or params[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        return params

    def _build_regressor(self, nn):
        import torch

        params = self.params
        hidden = params["hidden_size"]
        image_width = params["image_embedding"]
        fusion_width = params["fusion_width"]

        def cnn():
            widths = [3, *params["cnn_channels"]]
            layers = []
            for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
                layers.extend(
                    (
                        nn.Conv2d(inputs, outputs, 6 if i == 0 else 3),
                        nn.BatchNorm2d(outputs),
                        nn.LeakyReLU(),
                        nn.MaxPool2d(2),
                    )
                )
            return nn.Sequential(
                *layers,
                nn.Flatten(),
                nn.Dropout(params["dropout"]),
                nn.Linear(widths[-1] * 10 * 10, image_width),
                nn.LeakyReLU(),
            )

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.minute = nn.GRU(
                    BRANCH_WIDTHS[0],
                    hidden,
                    num_layers=params["num_layers"],
                    batch_first=True,
                )
                self.daily = nn.GRU(
                    BRANCH_WIDTHS[1],
                    hidden,
                    num_layers=params["num_layers"],
                    batch_first=True,
                )
                self.day_chart = cnn()
                self.week_chart = cnn()
                self.fusion = nn.Sequential(
                    nn.Linear(2 * hidden + 2 * image_width, fusion_width),
                    nn.LeakyReLU(),
                )
                self.regression = nn.Linear(fusion_width, 1)
                self.classification = nn.Linear(fusion_width, 3)
                self.register_buffer(
                    "rows",
                    torch.arange(IMAGE_SIZE).view(1, IMAGE_SIZE, 1),
                    persistent=False,
                )
                self.register_buffer(
                    "phase", torch.arange(10).float() / 10, persistent=False
                )
                for layer in self.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)

            def forward(self, values):
                minute, daily, day_chart, week_chart = values.split(
                    BRANCH_WIDTHS, dim=-1
                )
                minute_state = self.minute(minute)[1][-1]
                daily_state = self.daily(daily)[1][-1]
                image = self.day_chart(
                    rasterize(torch, day_chart, self.rows, self.phase)
                )
                weekly = self.week_chart(
                    rasterize(torch, week_chart, self.rows, self.phase)
                )
                hidden = self.fusion(
                    torch.cat((minute_state, daily_state, image, weekly), dim=1)
                )
                return torch.cat(
                    (self.regression(hidden), self.classification(hidden)), dim=1
                )

        return Network()

    def _loss(self, torch, scores, targets):
        reg, class_id = targets.unbind(dim=1)
        valid = torch.isfinite(reg)
        delta = scores[:, 0] - torch.where(valid, reg, scores[:, 0].detach())
        mse = delta.square().sum() / valid.sum().clamp_min(1)
        ce = tercile_cross_entropy(torch, scores[:, 1:], class_id)
        return (
            mse * self.params["regression_weight"]
            + ce * self.params["classification_weight"]
        )

    def _training_loss(self, torch, inputs, target):
        return self._loss(torch, self.model(inputs), target)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if (
            train_tensor is None
            or valid_tensor is None
            or train_data.empty
            or valid_data.empty
        ):
            raise ValueError(
                "multimodal CNN-GRU requires prepared four-branch training and validation inputs"
            )
        label = context.label_column
        raw = train_data[label].to_numpy(dtype=np.float64, na_value=np.nan)
        observed = raw[np.isfinite(raw)]
        if not len(observed):
            raise ValueError("multimodal regression requires finite training returns")
        mean = float(observed.mean())
        std = float(observed.std())
        scale = std if std > 0 else 1.0

        def targets(frame):
            values = frame[label].replace([np.inf, -np.inf], np.nan)
            classes = return_terciles(frame, label)[label]
            return frame.assign(
                **{label: (values - mean) / scale, CLASS_TARGET: classes}
            )

        fit_bar_panel(
            self,
            targets(train_data),
            targets(valid_data),
            context,
            train_tensor=train_tensor,
            valid_tensor=valid_tensor,
            prepared_inputs=True,
            validation_loss=self._loss,
            loss_name="return_mse_plus_tercile_cross_entropy",
            train_loss_log_key="multimodal_loss",
            target_columns=[label, CLASS_TARGET],
            require_valid_loss=True,
            missing_loss_error="multimodal CNN-GRU has no validation loss",
        )
        self.model_info.update(return_mean=mean, return_scale=scale)

    def predict(self, data, context):
        raise ValueError(
            "multimodal prediction requires a prepared four-branch dataset bundle"
        )

    def _predict_tensor(self, data, tensor, context):
        if self.model is None:
            raise RuntimeError("model is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        scores = np.empty((len(data), 2), dtype=np.float32)
        rows = data.index.to_numpy()
        batch_size = self.params["batch_size"]
        try:
            with torch.no_grad():
                for start in range(0, len(rows), batch_size):
                    batch = rows[start : start + batch_size]
                    x = torch.from_numpy(
                        self._prediction_tensor_batch(tensor, batch)
                    ).to(device)
                    values = self.model(x)
                    top = values[:, 1:].softmax(dim=1)[:, 2]
                    scores[start : start + len(batch)] = (
                        torch.stack((values[:, 0], top), dim=1).cpu().numpy()
                    )
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
        output = np.empty(len(data), dtype=np.float32)
        for positions in data.groupby("trade_date", sort=False).indices.values():
            heads = zscore_observed(scores[positions], fill_value=np.nan)
            output[positions] = heads.mean(axis=1)
        return pd.Series(output, index=data.index, dtype=np.float32)
