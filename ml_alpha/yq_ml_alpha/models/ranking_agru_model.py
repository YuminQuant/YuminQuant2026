"""Guojin feature-attention GRU with date-wise regression and ranking objectives."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, _date_groups, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.cross_sectional_ranking import discounted_pair_loss, neural_ndcg_loss
from yq_ml_alpha.models.rawbar_training import (
    _fit_panel_stats, _normalize_panel, _prepare_panel, _register_panel_stats,
)
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _torch_modules


OBJECTIVES = ("mse", "dcg_hinge", "lambda_ndcg2", "neural_ndcg")
TARGET_COLUMNS = ["ranking_gain", "mse_target"]


def _core(nn, params):
    class FeatureAttentionGRU(nn.Module):
        def __init__(self):
            super().__init__()
            features = params["input_size"]
            hidden = params["hidden_size"]
            depth = params["num_layers"]
            self.attention = nn.Sequential(nn.Linear(features, params["attention_width"]), nn.Tanh(),
                                           nn.Linear(params["attention_width"], features))
            self.gru = nn.GRU(features, hidden, depth, batch_first=True,
                              dropout=params["dropout"] if depth > 1 else 0.0)
            self.readout = nn.Linear(hidden, 1)

        def forward(self, x):
            weight = self.attention(x).softmax(dim=-1)
            _, hidden = self.gru(x * weight)
            return self.readout(hidden[-1]).flatten()

    return FeatureAttentionGRU()


def _prepared_targets(frame, column):
    labels = frame[column].where(np.isfinite(frame[column]))
    dates = labels.groupby(frame.trade_date, sort=False)
    count = dates.transform("count")
    percentile = (dates.rank(method="average") - 1) / (count - 1).where(count > 1)
    mean = dates.transform("mean")
    scale = dates.transform("std", ddof=0)
    zscore = (labels - mean) / scale.where(scale > 0)
    return frame.assign(ranking_gain=np.exp2(percentile) - 1, mse_target=zscore)


class RankingAGRUModel(BarPanelAlphaModel):
    """Independent checkpoints for four objectives, with a single ensemble output."""

    def _normalize_params(self, raw):
        p = normalize_bar_params(raw)
        for key in ("attention_width", "rank_block_size", "ensemble_epochs"):
            p[key] = int(p[key])
            if p[key] < 1:
                raise ValueError(f"{key} must be positive")
        for key in ("panel_clip_sigma", "hinge_margin", "lambda_sigma", "neural_temperature", "neural_top_fraction"):
            p[key] = float(p[key])
            if not np.isfinite(p[key]) or p[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        p["objectives"] = tuple(p["objectives"])
        if not p["objectives"] or set(p["objectives"]) - set(OBJECTIVES) or len(set(p["objectives"])) != len(p["objectives"]):
            raise ValueError(f"Expected unique training objectives from {OBJECTIVES}")
        if p["input_size"] != 6 or p["neural_top_fraction"] > 1 or p["batch_size"] < 2:
            raise ValueError("Ranking AGRU expects six inputs, a top fraction at most one, and batches of at least two")
        return p

    def _build_regressor(self, nn):
        sizes = self.params.get("ensemble_sizes")
        if sizes is None:
            return _core(nn, self.params)
        import torch

        params = self.params

        class Ensemble(nn.Module):
            def __init__(self):
                super().__init__()
                _register_panel_stats(self)
                self.objectives = nn.ModuleList(
                    nn.ModuleList(_core(nn, params) for _ in range(count)) for count in sizes
                )

            def forward(self, x):
                x = _normalize_panel(torch, self, x)
                objective_scores = [torch.stack([model(x) for model in models]).mean(0) for models in self.objectives]
                return torch.stack(objective_scores).mean(0)

        return Ensemble()

    def _loss(self, torch, scores, target, objective):
        gain, actual = target.unbind(dim=-1)
        values = actual if objective == "mse" else gain
        valid = torch.isfinite(values)
        scores, values = scores[valid], values[valid]
        if len(scores) < 2:
            return None
        if objective == "mse":
            return (scores - values).square().mean()
        params = self.params
        if objective == "neural_ndcg":
            return neural_ndcg_loss(torch, scores, values, block_size=params["rank_block_size"],
                                    temperature=params["neural_temperature"],
                                    top_fraction=params["neural_top_fraction"])
        return discounted_pair_loss(torch, scores, values, objective=objective, block_size=params["rank_block_size"],
                                    margin=params["hinge_margin"], sigma=params["lambda_sigma"])

    def _training_loss(self, torch, inputs, target):
        chunks = inputs.split(self.params["batch_size"])
        scores = self.model(chunks[0]) if len(chunks) == 1 else torch.cat([self.model(chunk) for chunk in chunks])
        return self._loss(torch, scores, target, self._objective)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        torch, nn = _torch_modules()
        params = self._normalize_params(context.model_params)
        if train_data.empty or valid_data.empty:
            raise ValueError("Ranking AGRU requires both training and validation dates")
        if not all(np.array_equal(frame.index, np.arange(len(frame))) for frame in (train_data, valid_data)):
            raise ValueError("Ranking AGRU requires positional input rows")
        stats = _fit_panel_stats(train_data, context.feature_columns, params, train_tensor)

        def prepare(frame, tensor):
            groups = _date_groups(frame)
            if not np.array_equal(np.concatenate(list(groups.values())), frame.index):
                groups = None
            return _prepare_panel(frame, context.feature_columns, params, tensor, stats, date_groups=groups)

        training = prepare(train_data, train_tensor)
        validation = prepare(valid_data, valid_tensor)
        train_frame = _prepared_targets(train_data, context.label_column)
        valid_frame = _prepared_targets(valid_data, context.label_column)
        print(f"ranking-agru prepared train_dates={train_frame.trade_date.nunique()} "
              f"valid_dates={valid_frame.trade_date.nunique()} "
              f"memory_mib={(training.nbytes + validation.nbytes) / 2**20:.1f}", flush=True)
        states, histories, epochs, infos = [], [], {}, {}

        for objective in params["objectives"]:
            self._objective = objective
            snapshots = []

            def observe(epoch, loss, model):
                if not np.isfinite(loss):
                    raise ValueError(f"Non-finite validation {objective} loss at epoch {epoch}")
                if len(snapshots) < params["ensemble_epochs"] or loss < snapshots[-1][0]:
                    snapshots.append((loss, epoch, _cpu_state_dict(model)))
                    snapshots.sort(key=lambda row: (row[0], row[1]))
                    del snapshots[params["ensemble_epochs"]:]

            fit_bar_panel(
                self, train_frame, valid_frame, context, train_tensor=training, valid_tensor=validation,
                validation_loss=lambda t, score, target: self._loss(t, score, target, objective),
                loss_name=objective, train_loss_log_key=f"agru_{objective}_train_loss",
                missing_loss_error=f"Ranking AGRU requires valid {objective} cross-sections",
                train_full_date=True, require_valid_loss=True, prepared_inputs=True, target_columns=TARGET_COLUMNS,
                validation_loss_on_device=True, epoch_observer=observe,
            )
            states.append([state for _, _, state in snapshots])
            histories.extend({"objective": objective, **row} for row in self.loss_history)
            epochs[objective] = [epoch for _, epoch, _ in snapshots]
            infos[objective] = self.model_info

        self.params = {**params, "ensemble_sizes": [len(branch) for branch in states]}
        self.model = self._build_regressor(nn)
        for branch, snapshots in zip(self.model.objectives, states):
            for member, state in zip(branch, snapshots):
                member.load_state_dict(state)
        with torch.no_grad():
            for field, value in zip(("panel_lower", "panel_upper", "panel_mean", "panel_std"), stats):
                getattr(self.model, field).copy_(torch.as_tensor(value, dtype=torch.float32))
        self.model.eval()
        self.loss_history = histories
        self.model_info = {"window_id": context.artifact_dir.name, "alpha_id": context.alpha_id,
                           "model_class": type(self).__name__, "ensemble_epochs": epochs, "objectives": infos}
