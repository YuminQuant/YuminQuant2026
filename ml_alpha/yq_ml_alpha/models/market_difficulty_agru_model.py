from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.features.market_difficulty import (
    STATES, MarketDifficultyProvider, market_difficulty_plan,
)
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.bar_panel_model import (
    BarPanelAlphaModel, _bar_tensor_batch, _date_groups, _negative_ic_loss,
    _require_bar_bundle_tensor, normalize_bar_params,
)
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.rawbar_training import RawBarRecurrentRegressor, _fit_panel_stats, _prepare_panel
from yq_ml_alpha.models.torch_support import _device, _release_torch_memory, _torch_modules


def _agru(nn, params, stats=None):
    import torch

    width = params["hidden_size"]

    def attention():
        return nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1, bias=False))

    def readout(network, output, _state):
        return (torch.softmax(network.attention(output), dim=1) * output).sum(dim=1)

    return RawBarRecurrentRegressor(nn, params, nn.GRU, readout, stats, attention=attention)


class _StateAGRU(BarPanelAlphaModel):
    _panel_inputs_normalized = True

    def __init__(self, state, stats):
        super().__init__()
        self.state = state
        self.stats = stats

    def _normalize_params(self, raw):
        return normalize_bar_params(raw)

    def _build_regressor(self, nn):
        return _agru(nn, self.params, self.stats)

    def _training_loss(self, torch, inputs, target):
        return _negative_ic_loss(torch, self.model(inputs), target)

    def fit_state(self, train, valid, context, train_tensor, valid_tensor):
        fit_bar_panel(
            self, train, valid, context, train_tensor=train_tensor, valid_tensor=valid_tensor,
            validation_loss=_negative_ic_loss, loss_name="negative_datewise_pearson_ic",
            train_loss_log_key=f"{self.state}_train_loss", prepared_inputs=True,
            require_valid_loss=True, missing_loss_error=f"{self.state} AGRU requires a finite validation IC",
        )
        self.model.panel_inputs_normalized = False


class MarketDifficultyAGRU(BarPanelAlphaModel):
    """Independent AGRUs trained on easy and difficult trading sessions."""

    @staticmethod
    def make_feature_provider(config):
        return MarketDifficultyProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params({
            "sample_stride": 5, "min_state_train_dates": 8, "min_state_valid_dates": 3,
            "allow_validation_backfill": True, **raw,
        })
        sigma = float(params["panel_clip_sigma"])
        if params["input_size"] != 6 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("market difficulty AGRU requires six inputs and a positive panel_clip_sigma")
        params["panel_clip_sigma"] = sigma
        return params

    def _build_regressor(self, nn):
        return nn.ModuleDict({state: _agru(nn, self.params) for state in STATES})

    def fit_bundle(self, train, valid, context):
        self._fit(train.frame, valid.frame, context, train_tensor=_require_bar_bundle_tensor(train),
                  valid_tensor=_require_bar_bundle_tensor(valid), plan=train.training_plan)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor, plan=None):
        if train_data.empty or valid_data.empty or context.data_root is None or context.model_search:
            raise ValueError("market difficulty AGRU requires training and validation dates and fixed parameters")
        self.params = self._normalize_params(context.model_params)
        params_context = replace(context, model_params=self.params)
        if plan is None:
            plan = market_difficulty_plan(
                context.data_root, sorted(train_data.trade_date.unique()), sorted(valid_data.trade_date.unique()),
                {**self.params, "sample_stride": 1},
            )
        split = plan.split
        frame = pd.concat((train_data, valid_data), ignore_index=True)
        tensor = None if train_tensor is None else ChunkedTensor(
            (*getattr(train_tensor, "chunks", (train_tensor,)), *getattr(valid_tensor, "chunks", (valid_tensor,)))
        )
        labels = frame[context.label_column].to_numpy(dtype=np.float64, na_value=np.nan)
        sections = {}
        for date, rows in _date_groups(frame).items():
            rows = rows[np.isfinite(labels[rows])]
            if len(rows) >= 2 and np.ptp(labels[rows]) > 0:
                sections[date] = rows
        _, nn = _torch_modules()
        self.model = nn.ModuleDict()
        self.loss_history = []
        self.model_info = {
            "difficulty_threshold": plan.threshold, "threshold_observations": plan.threshold_count, "states": {},
        }

        def usable(dates):
            return {date: sections[date] for date in dates if date in sections}

        def fit_state(state, training, validation):
            if not training or not validation:
                raise ValueError(f"{state} AGRU requires usable training and validation dates")
            keys = ["trade_date", context.label_column]
            columns = keys if tensor is not None else [*keys, *context.feature_columns]
            train = frame.loc[np.concatenate(list(training.values())), columns]
            valid = frame.loc[np.concatenate(list(validation.values())), columns]
            stats = _fit_panel_stats(train, context.feature_columns, self.params, tensor)
            normalized_train = _prepare_panel(train, context.feature_columns, self.params, tensor,
                                              stats, date_groups=training)
            normalized_valid = _prepare_panel(valid, context.feature_columns, self.params, tensor,
                                              stats, date_groups=validation)
            trainer = _StateAGRU(state, stats)
            trainer.fit_state(
                train[keys].reset_index(drop=True), valid[keys].reset_index(drop=True),
                params_context, normalized_train, normalized_valid,
            )
            self.loss_history.extend(dict(row, state=state) for row in trainer.loss_history)
            return trainer.model, trainer.model_info

        base = None
        for state, (train_dates, valid_dates) in zip(STATES, split.specialists):
            training, validation = usable(train_dates), usable(valid_dates)
            active = (len(training) >= self.params["min_state_train_dates"]
                      and len(validation) >= self.params["min_state_valid_dates"])
            info = dict(split.counts[state], train_usable=len(training), valid_usable=len(validation),
                        fallback_to_base=not active)
            print(f"market-difficulty state={state} {info}", flush=True)
            if active:
                network, metrics = fit_state(state, training, validation)
            else:
                if base is None:
                    base = fit_state("base", usable(split.base_train), usable(split.base_valid))
                network, metrics = base
            self.model[state] = network
            self.model_info["states"][state] = {**metrics, **info}

    def predict(self, data, context):
        return self._predict_tensor(data, None, context)

    def _predict_tensor(self, data, tensor, context):
        if self.model is None:
            raise RuntimeError("market difficulty AGRU is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        scores = np.empty((len(data), len(STATES)), dtype=np.float32)
        rows = data.index.to_numpy()
        batch_size = self.params["batch_size"]
        try:
            with torch.no_grad():
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    values = _bar_tensor_batch(data, context.feature_columns, batch, self.params, tensor)
                    x = torch.from_numpy(values).to(device)
                    predictions = torch.stack([self.model[state](x) for state in STATES], dim=1)
                    scores[start:start + len(batch)] = predictions.cpu().numpy()
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
        result = np.empty(len(data), dtype=np.float32)
        for indices in data.groupby("trade_date", sort=False).indices.values():
            result[indices] = zscore_observed(scores[indices], fill_value=np.nan).mean(axis=1)
        return pd.Series(result, index=data.index, dtype="float32")
