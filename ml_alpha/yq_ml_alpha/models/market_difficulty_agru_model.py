from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.bar_panel_model import (
    BarPanelAlphaModel, _bar_tensor_batch, _date_groups, _negative_ic_loss,
    normalize_bar_params,
)
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.rawbar_training import RawBarRecurrentRegressor, _fit_panel_stats, _prepare_panel
from yq_ml_alpha.models.torch_support import _device, _release_torch_memory, _torch_modules
from yq_ml_alpha.output import artifact_io


_STATES = ("easy", "difficult")


def _regime_split(data_root, train_dates, valid_dates):
    calendar = np.asarray(TradingCalendar.load(data_root).dates)
    start, end = np.searchsorted(calendar, [min(train_dates), max(train_dates)], side="left")
    if not start:
        raise ValueError("market difficulty requires a prior trading session")
    sampled = np.asarray([*train_dates, *valid_dates], dtype=np.int64)
    positions = np.searchsorted(calendar, sampled)
    if (positions >= len(calendar)).any() or not np.array_equal(calendar[positions], sampled):
        raise ValueError("market difficulty needs trading calendar dates")
    threshold_dates = calendar[start - 1:end]
    previous = calendar[positions - 1]
    needed = np.union1d(threshold_dates, previous)
    frames = []
    root = data_root / "derived" / "stock" / "market_difficulty" / "v1"
    for year in np.unique(needed // 10000):
        frame = artifact_io.read_projected_frame(root / f"{year}.parquet", ["trade_date", "difficulty"],
                                                  required=["trade_date", "difficulty"])
        frames.append(frame.set_index("trade_date", verify_integrity=True)["difficulty"])
    daily = pd.concat(frames, verify_integrity=True).reindex(needed)
    values = daily.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all():
        missing = needed[~np.isfinite(values)]
        raise ValueError(f"missing market difficulty on {len(missing)} required sessions: {missing[:8].tolist()}")
    threshold = float(daily.loc[threshold_dates].median())
    difficult = daily.loc[previous].to_numpy() > threshold
    return dict(zip(sampled, difficult)), threshold, len(threshold_dates)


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

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        sigma = float(params["panel_clip_sigma"])
        if params["input_size"] != 6 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("market difficulty AGRU requires six inputs and a positive panel_clip_sigma")
        params["panel_clip_sigma"] = sigma
        return params

    def _build_regressor(self, nn):
        return nn.ModuleDict({state: _agru(nn, self.params) for state in _STATES})

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if train_data.empty or valid_data.empty or context.data_root is None or context.model_search:
            raise ValueError("market difficulty AGRU requires training and validation dates and fixed parameters")
        self.params = self._normalize_params(context.model_params)
        params_context = replace(context, model_params=self.params)
        train_groups, valid_groups = _date_groups(train_data), _date_groups(valid_data)
        by_date, threshold, threshold_count = _regime_split(context.data_root, train_groups, valid_groups)
        _, nn = _torch_modules()
        self.model = nn.ModuleDict()
        self.loss_history = []
        self.model_info = {
            "difficulty_threshold": threshold, "threshold_observations": threshold_count, "states": {},
        }
        splits = []
        for difficult, state in enumerate(_STATES):
            groups = [{day: rows for day, rows in source.items() if by_date[day] == bool(difficult)}
                      for source in (train_groups, valid_groups)]
            if not all(any(len(rows) >= 2 for rows in sections.values()) for sections in groups):
                raise ValueError(f"{state} AGRU needs at least one usable train and validation section")
            splits.append((state, groups))

        for state, (training, validation) in splits:
            columns = ["trade_date", context.label_column]
            train_columns = columns if train_tensor is not None else [*columns, *context.feature_columns]
            valid_columns = columns if valid_tensor is not None else [*columns, *context.feature_columns]
            train = train_data.loc[np.concatenate(list(training.values())), train_columns]
            valid = valid_data.loc[np.concatenate(list(validation.values())), valid_columns]
            stats = _fit_panel_stats(train, context.feature_columns, self.params, train_tensor)
            normalized_train = _prepare_panel(
                train, context.feature_columns, self.params, train_tensor, stats, date_groups=training,
            )
            normalized_valid = _prepare_panel(
                valid, context.feature_columns, self.params, valid_tensor, stats, date_groups=validation,
            )
            trainer = _StateAGRU(state, stats)
            trainer.fit_state(
                train[columns].reset_index(drop=True), valid[columns].reset_index(drop=True),
                params_context, normalized_train, normalized_valid,
            )
            self.model[state] = trainer.model
            self.loss_history.extend(dict(row, state=state) for row in trainer.loss_history)
            self.model_info["states"][state] = trainer.model_info
            del normalized_train, normalized_valid, train, valid

    def predict(self, data, context):
        return self._predict_tensor(data, None, context)

    def _predict_tensor(self, data, tensor, context):
        if self.model is None:
            raise RuntimeError("market difficulty AGRU is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        scores = np.empty((len(data), len(_STATES)), dtype=np.float32)
        rows = data.index.to_numpy()
        batch_size = self.params["batch_size"]
        try:
            with torch.no_grad():
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    values = _bar_tensor_batch(data, context.feature_columns, batch, self.params, tensor)
                    x = torch.from_numpy(values).to(device)
                    predictions = torch.stack([self.model[state](x) for state in _STATES], dim=1)
                    scores[start:start + len(batch)] = predictions.cpu().numpy()
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
        result = np.empty(len(data), dtype=np.float32)
        for indices in data.groupby("trade_date", sort=False).indices.values():
            result[indices] = zscore_observed(scores[indices], fill_value=np.nan).mean(axis=1)
        return pd.Series(result, index=data.index, dtype="float32")
