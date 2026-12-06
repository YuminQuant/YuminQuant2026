"""Report 15: out-of-sample visual readouts feeding LightGBM or a temporal GRU."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.features.neutralization import apply_rust_neutralization, industry_return_percentile
from yq_ml_alpha.features.siglip_embeddings import VISUAL_COLUMNS
from yq_ml_alpha.features.siglip_fusion_inputs import STYLE_COLUMNS, VISUAL_AVAILABLE, SiglipFusionProvider
from yq_ml_alpha.models.base import AlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _set_seed
from yq_ml_alpha.models.training_losses import unit_centered


def _date_rows(frame):
    return frame.groupby("trade_date", sort=True).indices


def _embed(frame):
    return frame.loc[:, list(VISUAL_COLUMNS)].to_numpy(dtype=np.float32, copy=False)


def _day_centered(frame, values, available):
    result = np.zeros_like(values)
    for rows in _date_rows(frame).values():
        rows = rows[available[rows]]
        if len(rows):
            current = values[rows]
            result[rows] = current - current.mean(axis=0)
    return result


def _ridge_weights(gram, target, alpha):
    from scipy.linalg import solve

    system = gram.astype(np.float64, copy=True)
    system.flat[::len(system) + 1] += alpha
    return solve(system, target, assume_a="pos", check_finite=False).astype(np.float32)


class _VisualReadouts:
    def fit(self, frame, target, params):
        from sklearn.cluster import KMeans
        from sklearn.linear_model import Ridge

        values = _embed(frame)
        available = frame[VISUAL_AVAILABLE].to_numpy() > 0
        keep = available & np.isfinite(target)
        if keep.sum() < params["visual_groups"]:
            raise ValueError("SigLIP fusion needs enough dated visual training examples")
        x, y = values[keep], target[keep]
        alpha = params["visual_ridge_alpha"]
        self.x_mean = x.mean(axis=0)
        self.y_mean = float(y.mean())
        x -= self.x_mean
        covariance = x.T @ x
        target_product = x.T @ (y - self.y_mean)
        self.main = _ridge_weights(covariance, target_product, alpha)
        if params["visual_features"] == "score":
            self.groups = []
            return
        centered = _day_centered(frame, values, available)
        self.residual = Ridge(alpha=alpha, solver="cholesky").fit(centered[keep], y)
        scale = np.sqrt(covariance.diagonal().clip(min=np.finfo(np.float32).eps))
        similarity = covariance / scale[:, None] / scale
        partitions = KMeans(n_clusters=params["visual_groups"], n_init=1, random_state=params["seed"])
        groups = partitions.fit_predict(similarity)
        self.groups = []
        for group in range(params["visual_groups"]):
            columns = np.flatnonzero(groups == group)
            if not len(columns):
                raise ValueError("SigLIP feature clustering returned an empty group")
            weights = _ridge_weights(covariance[np.ix_(columns, columns)], target_product[columns], alpha)
            self.groups.append((columns, weights))

    def transform(self, frame):
        values = _embed(frame)
        available = frame[VISUAL_AVAILABLE].to_numpy() > 0
        out = np.zeros((len(frame), 1 if not self.groups else len(self.groups) + 4), dtype=np.float32)
        if not available.any():
            return out
        centered_at_train_mean = values[available] - self.x_mean
        out[available, 0] = centered_at_train_mean @ self.main + self.y_mean
        if self.groups:
            out[:, 1] = available
            centered = _day_centered(frame, values, available)
            out[available, 2] = self.residual.predict(centered[available])
            for col, (indices, weights) in enumerate(self.groups, 3):
                out[available, col] = centered_at_train_mean[:, indices] @ weights + self.y_mean
            out[:, -1] = np.linalg.norm(centered, axis=1)
        return out


class _FusionGRU(nn.Module):
    def __init__(self, width, extra, params):
        super().__init__()
        layers = params["gru_layers"]
        self.gru = nn.GRU(width, params["hidden_size"], layers, batch_first=True,
                          dropout=params["dropout"] if layers > 1 else 0.0)
        self.readout = nn.Linear(params["hidden_size"] + extra, 1)

    def forward(self, sequence, extra):
        _, state = self.gru(sequence)
        return self.readout(torch.cat((state[-1], extra), dim=1)).flatten()


class SiglipFusionModel(AlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True

    @staticmethod
    def make_feature_provider(config):
        return SiglipFusionProvider(config)

    def _features(self, frame):
        width = self.params["lookback_sessions"]
        raw = frame[self.bar_columns].to_numpy(np.float32, copy=False).reshape(-1, width, 6)
        visual = self.readouts.transform(frame)
        styles = frame[STYLE_COLUMNS].to_numpy(np.float32, copy=False)
        extra = np.column_stack((styles, visual))
        if self.params["head"] == "gru":
            values = np.empty_like(raw)
            values[..., :5] = np.log(np.maximum(raw[..., :5], np.finfo(np.float32).tiny))
            values[..., 5] = np.log1p(np.maximum(raw[..., 5], 0))
            return values, extra
        close, volume = raw[..., 3], raw[..., 5]
        features = []
        for length in self.params["technical_windows"]:
            history = close[:, -length:]
            high = raw[:, -length:, 1].max(axis=1)
            low = raw[:, -length:, 2].min(axis=1)
            features.extend((close[:, -1] / history[:, 0] - 1, close[:, -1] / history.mean(1) - 1,
                             np.diff(np.log(history), axis=1).std(1), high / low - 1,
                             np.log1p(volume[:, -length:].mean(1))))
        return np.column_stack((*features, extra)), extra

    def fit(self, train_data, valid_data, context):
        params = self.params = dict(context.model_params)
        auxiliary = {*VISUAL_COLUMNS, VISUAL_AVAILABLE, *STYLE_COLUMNS}
        self.bar_columns = [name for name in context.feature_columns
                            if name not in auxiliary]
        calendar = TradingCalendar.load(context.data_root)
        start = pd.to_datetime(str(int(train_data.trade_date.min())), format="%Y%m%d")
        student_start = int((start + pd.DateOffset(months=params["visual_training_months"])).strftime("%Y%m%d"))
        candidates = sorted(set(train_data.trade_date[train_data.trade_date >= student_start]))
        lookahead = context.label_lookahead_days
        if not candidates or lookahead is None:
            raise ValueError("SigLIP fusion requires dated student samples and a label maturity offset")
        cutoff = calendar.offset(int(candidates[0]), -lookahead)
        if cutoff is None:
            raise ValueError("SigLIP fusion has no mature teacher labels")
        teacher = train_data.loc[train_data.trade_date <= cutoff]
        earlier = industry_return_percentile(teacher, teacher[context.label_column], context.data_root)
        self.readouts = _VisualReadouts()
        self.readouts.fit(teacher, earlier.to_numpy(), params)
        student = train_data.loc[train_data.trade_date >= candidates[0]]
        features, extras = self._features(student)
        valid_features, valid_extras = self._features(valid_data)
        if params["head"] == "lightgbm":
            from lightgbm import LGBMRegressor, early_stopping

            def labels(frame):
                target = apply_rust_neutralization(frame, frame[context.label_column], "sw_l1")
                grouped = target.groupby(frame.trade_date)
                return ((target - grouped.transform("mean")) /
                        grouped.transform("std").replace(0, np.nan)).to_numpy()

            y, vy = labels(student), labels(valid_data)
            keep, valid = np.isfinite(y), np.isfinite(vy)
            if not keep.any() or not valid.any():
                raise ValueError("SigLIP LightGBM requires valid industry-neutral train and validation labels")
            self.model = LGBMRegressor(objective="regression", random_state=params["seed"], **params["lightgbm"])
            self.model.fit(features[keep], y[keep], eval_set=[(valid_features[valid], vy[valid])],
                           callbacks=[early_stopping(params["patience"])])
        else:
            label = context.label_column
            self._fit_gru(features, extras, student[label].to_numpy(np.float32), _date_rows(student),
                          valid_features, valid_extras, valid_data[label].to_numpy(np.float32), _date_rows(valid_data))

    def _fit_gru(self, x, extra, y, groups, vx, vextra, vy, valid_groups):
        params = self.params
        _set_seed(torch, params["seed"])
        rng = np.random.default_rng(params["seed"])
        device = _device(torch, params["device"])
        self.model = _FusionGRU(x.shape[-1], extra.shape[1], params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])

        def run(values, additional, target, sections, training):
            self.model.train(training)
            order = rng.permutation(len(sections)) if training else range(len(sections))
            sections = list(sections.values())
            total, count = torch.zeros((), device=device), 0
            with torch.set_grad_enabled(training):
                for i in order:
                    rows = sections[i]
                    rows = rows[np.isfinite(target[rows])]
                    labels = target[rows]
                    if len(rows) < 2 or np.max(labels) == np.min(labels):
                        continue
                    truth = torch.from_numpy((labels - labels.mean()) / labels.std()).to(device)
                    outputs = self._predict_gru(values[rows], additional[rows], device)
                    loss = 1 - (unit_centered(outputs) * unit_centered(truth)).sum()
                    loss = loss + params["mse_weight"] * (outputs - truth).square().mean()
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    total += loss.detach()
                    count += 1
            if not count:
                raise ValueError("SigLIP GRU has no usable training or validation cross sections")
            return float(total.cpu()) / count

        best, state, stale = np.inf, None, 0
        for epoch in range(1, params["epochs"] + 1):
            loss = run(x, extra, y, groups, True)
            valid = run(vx, vextra, vy, valid_groups, False)
            if not np.isfinite([loss, valid]).all():
                raise ValueError(f"Nonfinite SigLIP GRU loss at epoch {epoch}")
            print(f"siglip-fusion epoch={epoch} train_loss={loss:.6f} valid_loss={valid:.6f}", flush=True)
            if valid < best:
                best, state, stale = valid, _cpu_state_dict(self.model), 0
            else:
                stale += 1
                if stale >= params["patience"]:
                    break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()

    def _predict_gru(self, features, extras, device):
        x = torch.from_numpy(np.ascontiguousarray(features)).to(device)
        extra = torch.from_numpy(np.ascontiguousarray(extras)).to(device)
        size = self.params["batch_size"]
        return torch.cat([self.model(part, e) for part, e in zip(x.split(size), extra.split(size))])

    def predict(self, data, context):
        if data.empty:
            return pd.Series(index=data.index, dtype=np.float32)
        features, extra = self._features(data)
        if self.params["head"] == "lightgbm":
            score = self.model.predict(features)
        else:
            device = _device(torch, self.params["device"])
            self.model.to(device).eval()
            with torch.inference_mode():
                score = self._predict_gru(features, extra, device).cpu().numpy()
        return pd.Series(score, index=data.index, dtype=np.float32)
