from __future__ import annotations

import numpy as np

from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.models.bar_training import DatewiseICBarAlphaModel
from yq_ml_alpha.models.bar_panel_model import _bar_tensor_batch, normalize_bar_params as _bar_params


class _RawBarAlphaModel(DatewiseICBarAlphaModel):
    """Shared training and normalization for daily rawbar networks."""

    architecture = ""

    def _normalize_params(self, raw):
        params = _bar_params({"sequence_length": 30, "hidden_size": 30, **raw})
        if params.get("architecture", self.architecture) != self.architecture:
            raise ValueError("rawbar checkpoint architecture mismatch")
        params["architecture"] = self.architecture
        params["panel_clip_sigma"] = float(params.get("panel_clip_sigma", 5.0))
        if params["input_size"] != 6 or not np.isfinite(params["panel_clip_sigma"]) or params["panel_clip_sigma"] <= 0:
            raise ValueError("rawbar requires six inputs and positive finite panel_clip_sigma")
        return params

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        params = self._normalize_params(context.model_params)
        self._panel_stats = _fit_panel_stats(train_data, context.feature_columns, params, train_tensor)
        self._panel_inputs_normalized = False
        try:
            if all(np.array_equal(frame.index, np.arange(len(frame))) for frame in (train_data, valid_data)):
                train_tensor = _prepare_panel(train_data, context.feature_columns, params, train_tensor,
                                              self._panel_stats)
                valid_tensor = _prepare_panel(valid_data, context.feature_columns, params, valid_tensor,
                                              self._panel_stats)
                self._panel_inputs_normalized = True
            super()._fit(train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor)
            self.model_info["architecture"] = self.architecture
            self.model_info["panel_normalization"] = "train_only_per_feature_across_stocks_and_lags"
        finally:
            if self.model is not None:
                self.model.panel_inputs_normalized = False
            del self._panel_inputs_normalized
            del self._panel_stats


def _prepare_panel(frame, columns, params, tensor, stats, *, date_groups=None):
    if frame.empty:
        return tensor
    lower, upper, mean, std = (np.asarray(value, dtype=np.float32) for value in stats)
    chunks = []
    batch_size = int(params["batch_size"])
    batches = (np.arange(start, min(start + batch_size, len(frame)))
               for start in range(0, len(frame), batch_size))
    if date_groups is not None:
        batches = (rows[start:start + batch_size] for rows in date_groups.values()
                   for start in range(0, len(rows), batch_size))
    for rows in batches:
        values = _bar_tensor_batch(frame, columns, rows, params, tensor)
        np.clip(values, lower, upper, out=values)
        values -= mean
        values /= std
        chunks.append(values)
    return ChunkedTensor(chunks)


def _fit_panel_stats(frame, columns, params, tensor):
    """Two streaming passes, train only; no transformed dataset copy or disk cache."""
    if frame.empty:
        raise ValueError("rawbar panel normalization requires training rows")
    rows = frame.index.to_numpy()
    chunk_size = int(params["batch_size"])
    if chunk_size <= 0:
        raise ValueError("batch_size must be positive")

    def moments(bounds=None):
        count, mean, m2 = 0, np.zeros(6), np.zeros(6)
        for start in range(0, len(rows), chunk_size):
            block = _bar_tensor_batch(frame, columns, rows[start:start + chunk_size], params, tensor).astype("float64").reshape(-1, 6)
            if bounds is not None:
                block = np.clip(block, bounds[0], bounds[1])
            n = len(block)
            block_mean = block.mean(axis=0)
            delta = block_mean - mean
            total = count + n
            m2 += ((block - block_mean) ** 2).sum(axis=0) + delta ** 2 * count * n / total
            mean += delta * n / total
            count = total
        return mean, np.sqrt(m2 / count)

    center, scale = moments()
    lower = center - params["panel_clip_sigma"] * scale
    upper = center + params["panel_clip_sigma"] * scale
    mean, std = moments((lower, upper))
    std = np.where(std > 1e-8, std, 1.0)
    return lower, upper, mean, std


def _register_panel_stats(model, stats=None):
    """Checkpoint the train-only rawbar normalization, independent of the encoder."""
    import torch

    defaults = (np.full(6, -np.inf), np.full(6, np.inf), np.zeros(6), np.ones(6))
    for name, values in zip(("panel_lower", "panel_upper", "panel_mean", "panel_std"),
                            defaults if stats is None else stats):
        model.register_buffer(name, torch.tensor(values, dtype=torch.float32))


def _normalize_panel(torch, model, x):
    if getattr(model, "panel_inputs_normalized", False):
        return x
    x = torch.minimum(torch.maximum(x, model.panel_lower), model.panel_upper)
    return (x - model.panel_mean) / model.panel_std


class RawBarRecurrentRegressor:
    def __new__(cls, nn, params, recurrent, readout, stats=None, attention=None):
        import torch

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                _register_panel_stats(self, stats)
                self.recurrent = recurrent(input_size=6, hidden_size=params["hidden_size"],
                                           num_layers=params["num_layers"], batch_first=True,
                                           dropout=params["dropout"] if params["num_layers"] > 1 else 0.0)
                if attention is not None:
                    self.attention = attention()
                self.head = nn.Linear(params["hidden_size"], 1)

            def encode(self, x):
                x = _normalize_panel(torch, self, x)
                output, state = self.recurrent(x)
                return readout(self, output, state)

            def forward(self, x):
                summary = self.encode(x)
                return self.head(summary).reshape(-1)

        return Model()
