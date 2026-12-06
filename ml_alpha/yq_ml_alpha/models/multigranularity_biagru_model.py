"""Independently fitted daily and 30-minute bidirectional attention GRUs."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.features.adjusted_multi_bar import AdjustedMultiBarProvider
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.torch_support import _device, _release_torch_memory, _torch_modules


BRANCHES = ("daily", "minute")


def _build_branch(nn, params):
    class BidirectionalAttentionGRU(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = params["hidden_size"]
            layers = params["num_layers"]
            attention_width = params["attention_width"]
            self.gru = nn.GRU(
                params["input_size"], hidden, num_layers=layers, batch_first=True,
                bidirectional=True, dropout=params["dropout"] if layers > 1 else 0.0,
            )
            self.attention = nn.Sequential(nn.Linear(2 * hidden, attention_width), nn.Tanh(),
                                           nn.Linear(attention_width, 1, bias=False))
            self.readout = nn.Linear(2 * hidden, 1)

        def forward(self, inputs):
            states, _ = self.gru(inputs)
            weights = self.attention(states).softmax(dim=1)
            return self.readout((weights * states).sum(dim=1)).squeeze(-1)

    return BidirectionalAttentionGRU()


def _mse(_torch, scores, target):
    return (scores - target).square().mean()


class _BranchTrainer(BarPanelAlphaModel):
    _normalize_params = staticmethod(normalize_bar_params)

    def _build_regressor(self, nn):
        return _build_branch(nn, self.params)

    def _training_loss(self, torch, inputs, target):
        return _mse(torch, self.model(inputs), target)


class MultigranularityBiAGRUModel(BarPanelAlphaModel):
    """Save both regressors in the annual checkpoint and export their mean."""

    @staticmethod
    def make_feature_provider(config):
        provider = AdjustedMultiBarProvider(config.features.params)
        for name, panel in provider.panels:
            if (panel.total_steps != int(config.model.params[f"{name}_sequence_length"])
                    or len(panel.output_features) != int(config.model.params["input_size"])):
                raise ValueError(f"Configured {name} input shape does not match its bar panel")
        return provider

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        params.pop("sequence_length")
        for key in ("daily_sequence_length", "minute_sequence_length", "attention_width"):
            params[key] = int(params[key])
            if params[key] < 1:
                raise ValueError(f"{key} must be positive")
        for key in ("hidden_size", "num_layers", "batch_size", "epochs", "patience"):
            if params[key] < 1:
                raise ValueError(f"{key} must be positive")
        return params

    def _build_regressor(self, nn):
        return nn.ModuleDict({name: _build_branch(nn, self.params) for name in BRANCHES})

    def _branch_tensor(self, bundle, name):
        tensor = (bundle.tensors or {}).get(name)
        shape = (len(bundle.frame), self.params[f"{name}_sequence_length"], self.params["input_size"])
        if tensor is None or tensor.shape != shape:
            raise ValueError(f"Multigranularity BiAGRU requires a {name} tensor with shape {shape}")
        return tensor

    def fit(self, train_data, valid_data, context):
        raise TypeError("Multigranularity BiAGRU requires daily and minute tensor bundles")

    def fit_bundle(self, train_bundle, valid_bundle, context):
        if valid_bundle is None or valid_bundle.frame.empty:
            raise ValueError("Multigranularity BiAGRU requires labeled validation data")
        _, nn = _torch_modules()
        self.params = self._normalize_params(context.model_params)
        models, info = {}, {}
        self.loss_history = []

        for name in BRANCHES:
            trainer = _BranchTrainer()
            branch_context = replace(
                context, feature_columns=train_bundle.tensor_columns[name],
                model_params={**self.params, "sequence_length": self.params[f"{name}_sequence_length"]},
            )

            def check_loss(epoch, loss, _model):
                if not np.isfinite(loss):
                    raise ValueError(f"{name} BiAGRU has nonfinite validation MSE at epoch {epoch}")

            fit_bar_panel(
                trainer, train_bundle.frame, valid_bundle.frame, branch_context,
                train_tensor=self._branch_tensor(train_bundle, name),
                valid_tensor=self._branch_tensor(valid_bundle, name),
                validation_loss=_mse, loss_name="mse", train_loss_log_key=f"biagru_{name}_train_mse",
                missing_loss_error=f"{name} BiAGRU requires validation MSE", require_valid_loss=True,
                prepared_inputs=True, pointwise_loss=True, validation_loss_on_device=True,
                epoch_observer=check_loss,
            )
            models[name] = trainer.model
            info[name] = trainer.model_info
            self.loss_history.extend({**row, "branch": name} for row in trainer.loss_history)
        self.model = nn.ModuleDict(models)
        self.model.eval()
        self.model_info = {"window_id": context.artifact_dir.name, "alpha_id": context.alpha_id,
                           "model_class": type(self).__name__, "branches": info}

    def predict(self, data, context):
        raise TypeError("Multigranularity BiAGRU requires daily and minute tensor bundles")

    def predict_bundle(self, bundle, context):
        if self.model is None:
            raise RuntimeError("model is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        scores = np.zeros(len(bundle.frame), dtype="float32")
        batch_size = self.params["batch_size"]
        try:
            with torch.no_grad():
                for name in BRANCHES:
                    tensor = self._branch_tensor(bundle, name)
                    offset = 0
                    for section in getattr(tensor, "chunks", (tensor,)):
                        for start in range(0, len(section), batch_size):
                            values = section[start:start + batch_size]
                            pred = self.model[name](torch.from_numpy(values).to(device))
                            scores[offset:offset + len(values)] += pred.cpu().numpy()
                            offset += len(values)
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
        return pd.Series(scores / len(BRANCHES), index=bundle.frame.index, dtype="float32")
