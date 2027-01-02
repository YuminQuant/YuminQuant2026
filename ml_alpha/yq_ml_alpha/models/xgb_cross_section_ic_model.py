"""Train XGBoost on daily or pooled correlation, or pooled squared error."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.models.base import AlphaModel
from yq_ml_alpha.models.optuna_space import suggest_params
from yq_ml_alpha.output import artifact_io


def _date_layout(frame, label):
    dates = frame["trade_date"].to_numpy()
    if not len(dates) or np.any(dates[1:] < dates[:-1]):
        raise ValueError("Cross-sectional XGBoost requires nonempty, date-sorted data")
    boundaries = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    targets = frame[label].to_numpy(dtype="float64")
    if not np.isfinite(targets).all():
        raise ValueError("Cross-sectional XGBoost requires finite labels")
    return list(zip(boundaries[:-1], boundaries[1:])), targets


def _standardized_targets(slices, labels, ranked):
    from scipy.stats import rankdata

    values = np.zeros(len(labels), dtype="float32")
    active = []
    for start, stop in slices:
        target = labels[start:stop]
        target = rankdata(target, method="average") if ranked else target
        width = target.std()
        keep = width > 0
        if keep:
            values[start:stop] = (target - target.mean()) / width
        active.append(keep)
    if not any(active):
        raise ValueError("No cross-sections have varying labels")
    return values, np.asarray(active, dtype=bool)


class _SoftRankGrid:
    """Approximate Sigmoid ranks through a compact histogram with cubic interpolation."""

    def __init__(self, torch, device, n_dates, bins, extent, temperature):
        self.torch = torch
        self.bins = bins
        self.step = 2 * extent / (bins - 1)
        self.limit = extent - 2 * self.step
        points = torch.linspace(-extent, extent, bins, device=device)
        self.kernel = ((points[:, None] - points[None, :]) / temperature).sigmoid()
        self.offsets = torch.arange(-1, 3, device=device)
        self.shape = (n_dates, bins)

    def _deposit(self, indices, weights):
        flat = weights.new_zeros(self.shape[0] * self.bins)
        flat.scatter_add_(0, indices.reshape(-1), weights.reshape(-1))
        return flat.reshape(self.shape)

    def forward(self, scores, date_ids, counts):
        tanh = (scores / self.limit).tanh()
        coordinate = tanh * (self.limit / self.step) + (self.bins - 1) / 2
        center = coordinate.floor().long()
        t = coordinate - center
        left = 1 - t
        weights = self.torch.stack((left**3, 4 - 6*t*t + 3*t**3,
                                    1 + 3*t + 3*t*t - 3*t**3, t**3), dim=1) / 6
        derivatives = self.torch.stack((-3*left**2, -12*t + 9*t*t,
                                        3 + 6*t - 9*t*t, 3*t*t), dim=1) / 6
        derivatives *= ((1 - tanh.square()) / self.step)[:, None]
        indices = date_ids[:, None] * self.bins + center[:, None] + self.offsets
        smoothed = self._deposit(indices, weights) @ self.kernel.T
        sampled = smoothed.reshape(-1)[indices]
        ranks = (weights * sampled).sum(dim=1) / counts
        return ranks, (indices, weights, derivatives, sampled)

    def backward(self, grad, counts, tape):
        indices, weights, derivatives, sampled = tape
        scaled = grad / counts
        from_histogram = self._deposit(indices, scaled[:, None] * weights) @ self.kernel
        both = scaled[:, None] * sampled + from_histogram.reshape(-1)[indices]
        return (derivatives * both).sum(dim=1)


class _DailyPearsonObjective:
    def __init__(self, slices, targets, active, params, device):
        import torch

        self.torch = torch
        self.device = device
        self.counts = torch.tensor([stop - start for start, stop in slices], device=device)
        self.date_ids = torch.repeat_interleave(
            torch.arange(len(slices), device=device), self.counts, output_size=len(targets),
        )
        self.count_per_stock = self.counts[self.date_ids]
        self.targets = torch.as_tensor(targets, device=device)
        active_weights = torch.as_tensor(active, dtype=torch.float32, device=device)
        self.day_weight = active_weights * (len(targets) / int(active.sum()))
        self.scale = self.day_weight[self.date_ids] / self.count_per_stock
        self.eps = params["score_epsilon"]
        self.gradient_scale = params["gradient_scale"]
        self.hessian = (self.scale * params["curvature"]).cpu().numpy()
        self.grid = None
        if params["correlation"] == "rank_ic":
            self.grid = _SoftRankGrid(torch, device, len(slices), params["rank_bins"],
                                      params["rank_extent"], params["rank_temperature"])

    def _sum(self, vector):
        return vector.new_zeros(len(self.counts)).scatter_add_(0, self.date_ids, vector)

    def __call__(self, prediction, _matrix):
        scores = self.torch.as_tensor(prediction, dtype=self.torch.float32, device=self.device)
        if self.grid is not None:
            scores, tape = self.grid.forward(scores, self.date_ids, self.count_per_stock)
        centered = scores - (self._sum(scores) / self.counts)[self.date_ids]
        std = (self._sum(centered.square()) / self.counts + self.eps**2).sqrt()
        ic = self._sum(centered * self.targets) / self.counts / std
        row_std = std[self.date_ids]
        grad = (ic[self.date_ids] * centered / row_std.square() - self.targets / row_std) * self.scale
        if self.grid is not None:
            grad = self.grid.backward(grad, self.count_per_stock, tape)
        return (grad * self.gradient_scale).cpu().numpy(), self.hessian


def _mean_correlation(prediction, slices, target, active, ranked):
    from scipy.stats import rankdata

    scores = []
    for (start, stop), keep in zip(slices, active):
        if not keep:
            continue
        x = prediction[start:stop].astype("float64", copy=False)
        x = rankdata(x, method="average") if ranked else x
        x = x - x.mean()
        scale = x.std()
        scores.append(float(np.mean(x * target[start:stop]) / scale) if scale > 0 else 0.0)
    return float(np.mean(scores))


class _PooledPearsonObjective:
    """Negative Pearson IC across every row, with positive diagonal curvature."""

    def __init__(self, labels, params, device):
        import torch

        self.torch = torch
        target, _ = _standardized_targets([(0, len(labels))], labels, False)
        self.target = torch.as_tensor(target, device=device)
        self.device = device
        self.eps = params["score_epsilon"]
        self.scale = params["gradient_scale"]
        self.hessian = np.full(len(labels), params["curvature"], dtype="float32")

    def __call__(self, prediction, _matrix):
        scores = self.torch.as_tensor(prediction, dtype=self.torch.float32, device=self.device)
        centered = scores - scores.mean()
        std = (centered.square().mean() + self.eps**2).sqrt()
        ic = (centered * self.target).mean() / std
        grad = ic * centered / std.square() - self.target / std
        return (grad * self.scale).cpu().numpy(), self.hessian


def _pooled_correlation(prediction, labels):
    x = np.asarray(prediction, dtype="float64")
    y = np.asarray(labels, dtype="float64")
    x = x - x.mean()
    y = y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / scale) if scale > 0 else 0.0


def _pooled_matrix(xgb, frames, columns, params, *, ref=None):
    """Build a quantile matrix from feature batches, retaining GPU pages in host RAM."""
    import cupy as cp

    if params["device"] == "cpu":
        raise ValueError("Pooled IC external-memory training requires a CUDA device")

    class Iterator(xgb.DataIter):
        def __init__(self):
            super().__init__(on_host=True)
            self.reset()

        def reset(self):
            self.frame = 0
            self.row = 0

        def next(self, input_data):
            while self.frame < len(frames):
                frame, labels = frames[self.frame]
                if self.row >= len(frame):
                    self.frame += 1
                    self.row = 0
                    continue
                stop = min(self.row + 32768, len(frame))
                if isinstance(frame, np.ndarray):
                    values = frame[self.row:stop]
                else:
                    values = frame.iloc[self.row:stop][columns].to_numpy(dtype="float32", copy=False)
                values = np.ascontiguousarray(values)
                inputs = cp.asarray(values)
                target = cp.asarray(labels[self.row:stop], dtype=cp.float32)
                input_data(data=inputs, label=target)
                self.row = stop
                return True
            return False

    return xgb.ExtMemQuantileDMatrix(
        Iterator(), ref=ref, nthread=params["nthread"], max_bin=params["max_bin"],
        cache_host_ratio=1.0, max_quantile_batches=16,
    )


def _resolve_device(xgb, requested):
    if requested == "cpu":
        return requested
    cuda_available = False
    if xgb.build_info().get("USE_CUDA"):
        try:
            import torch
        except ImportError:
            pass
        else:
            cuda_available = torch.cuda.is_available()
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if not cuda_available:
        raise RuntimeError("CUDA requested for XGBoost but unavailable to PyTorch or XGBoost")
    return requested


class XGBoostCrossSectionICModel(AlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True
    minute_blocks = True

    def fit_bundle(self, train, valid, context):
        for bundle in (train, valid):
            if (bundle.feature_columns != context.feature_columns or
                    bundle.tensors["features"].shape != (len(bundle.frame), len(context.feature_columns))):
                raise ValueError("Minute feature blocks do not match the training layout")
        self._fit(train.frame, valid.frame, context, train.tensors["features"], valid.tensors["features"])

    def fit(self, train_data, valid_data, context):
        self._fit(train_data, valid_data, context)

    def _fit(self, train_data, valid_data, context, train_blocks=None, valid_blocks=None):
        import optuna
        import xgboost as xgb

        params = dict(context.model_params)
        device = _resolve_device(xgb, params.get("device", "auto"))
        params["device"] = device
        mse = params.get("loss") == "mse"
        mode = params.pop("loss" if mse else "correlation")
        if mse:
            params["objective"] = "reg:squarederror"
        if not mse and mode not in {"ic", "rank_ic", "pooled_ic"}:
            raise ValueError("correlation must be ic, rank_ic or pooled_ic")
        pooled = mse or mode == "pooled_ic"
        ranked = mode == "rank_ic"
        keys = ("score_epsilon", "gradient_scale", "curvature", "rank_bins", "rank_extent", "rank_temperature")
        objective_params = {"correlation": mode, **{key: params.pop(key) for key in keys if key in params}}
        train_dates, label = _date_layout(train_data, context.label_column)
        valid_dates, y_valid = _date_layout(valid_data, context.label_column)
        nthread = params["nthread"]
        if pooled:
            import cupy as cp

            cp.cuda.set_allocator(cp.cuda.MemoryAsyncPool().malloc)
            if not mse and y_valid.std() == 0:
                raise ValueError("Pooled IC validation requires varying labels")
            objective = None if mse else _PooledPearsonObjective(label, objective_params, device)
            def inputs(frame, targets, blocks):
                if blocks is None:
                    return [(frame, targets)]
                return [(chunk, targets[start:end]) for chunk, start, end in
                        zip(blocks.chunks, blocks.starts, blocks.ends, strict=True)]

            train_inputs = inputs(train_data, label, train_blocks)
            valid_inputs = inputs(valid_data, y_valid, valid_blocks)
            d_fit = _pooled_matrix(xgb, train_inputs, context.feature_columns, params)
            d_valid = _pooled_matrix(xgb, valid_inputs, context.feature_columns, params, ref=d_fit)
        else:
            target, active = _standardized_targets(train_dates, label, ranked)
            valid_target, valid_active = _standardized_targets(valid_dates, y_valid, ranked)
            objective = _DailyPearsonObjective(train_dates, target, active, objective_params, device)
            d_fit = xgb.QuantileDMatrix(train_data[context.feature_columns].to_numpy(dtype="float32", copy=False),
                                        label=label, nthread=nthread, max_bin=params["max_bin"])
            d_valid = xgb.QuantileDMatrix(valid_data[context.feature_columns].to_numpy(dtype="float32", copy=False),
                                          ref=d_fit, nthread=nthread, max_bin=params["max_bin"])
        search = context.model_search
        study = optuna.create_study(direction="minimize" if mse else "maximize",
                                    sampler=optuna.samplers.TPESampler(seed=params["seed"]))
        initial = json.loads(os.environ.get("YQ_XGB_IC_INITIAL_PARAMS", "{}"))
        if context.artifact_dir.name in initial:
            study.enqueue_trial(initial[context.artifact_dir.name])

        best_score, best_model = -np.inf, None
        anchor, stale = -np.inf, 0
        history = []
        patience, delta = int(search["early_stopping_patience"]), float(search["min_absolute_improvement"])

        def evaluate(trial):
            nonlocal best_score, best_model
            candidate = suggest_params(trial, search["space"], {})
            rounds = candidate.pop("n_estimators")
            model = xgb.train({**params, **candidate}, d_fit, num_boost_round=rounds,
                              obj=objective, verbose_eval=False)
            values = model.predict(d_valid, output_margin=True)
            if not np.isfinite(values).all():
                raise ValueError("Cross-sectional XGBoost produced nonfinite validation predictions")
            score = (float(np.mean((values - y_valid) ** 2, dtype=np.float64)) if mse else
                     _pooled_correlation(values, y_valid) if pooled else
                     _mean_correlation(values, valid_dates, valid_target, valid_active, ranked))
            quality = -score if mse else score
            if quality > best_score:
                best_score, best_model = quality, model
            history.append({"trial": trial.number, "valid_score": score, "n_estimators": rounds, **candidate})
            return score

        def stop(study, trial):
            nonlocal anchor, stale
            if trial.value is None:
                return
            quality = -trial.value if mse else trial.value
            if quality > anchor and quality - anchor >= delta:
                anchor, stale = quality, 0
            else:
                stale += 1
            if stale >= patience:
                study.stop()

        study.optimize(evaluate, n_trials=int(search["n_trials"]), callbacks=[stop])
        if pooled and search.get("refit_on_validation", False):
            del objective, d_valid, d_fit, best_model
            candidate = dict(study.best_params)
            rounds = candidate.pop("n_estimators")
            objective = None if mse else _PooledPearsonObjective(np.concatenate([label, y_valid]), objective_params, device)
            d_final = _pooled_matrix(xgb, train_inputs + valid_inputs,
                                     context.feature_columns, params)
            best_model = xgb.train({**params, **candidate}, d_final, num_boost_round=rounds,
                                   obj=objective, verbose_eval=False)
        self.model = best_model
        self.feature_columns = list(context.feature_columns)
        self.best_params_ = study.best_params
        self.best_value_ = study.best_value
        self.mode = mode
        self.history = history

    def predict(self, data, context):
        import xgboost as xgb

        if context.feature_columns != self.feature_columns:
            raise ValueError("Prediction factors differ from the fitted columns")
        values = np.ascontiguousarray(data[self.feature_columns].to_numpy(dtype="float32", copy=False))
        device = _resolve_device(xgb, context.model_params.get("device", "auto"))
        self.model.set_param({"device": device})
        if device == "cpu":
            score = self.model.inplace_predict(values, predict_type="margin")
        else:
            matrix = xgb.DMatrix(values, nthread=context.model_params.get("nthread", -1))
            score = self.model.predict(matrix, output_margin=True)
        return pd.Series(score, index=data.index, dtype="float32")

    def write_diagnostics(self, context):
        summary = context.artifact_dir / "model_info.json"
        history = context.artifact_dir / "loss_history.parquet"
        artifact_io.write_text(summary, json.dumps(dict(metric=self.mode, best_value=self.best_value_,
                                                          best_params=self.best_params_, trials=len(self.history))))
        artifact_io.write_parquet(pd.DataFrame(self.history), history, index=False)
        return [summary, history]
