"""DBZQ recurrent reinforcement learning for daily factor weights."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    for key in ("hidden_size", "trajectory_steps", "step_sessions", "rank_bins", "epochs", "patience"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"RRL {key} must be a positive integer")
    if params["trajectory_steps"] < 2 or params["rank_bins"] < 2:
        raise ValueError("RRL requires at least two trajectory steps and rank bins")
    for key in ("terminal_weight", "icir_weight", "equal_weight_penalty", "min_delta"):
        if not np.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"RRL {key} must be finite and nonnegative")
    for key in ("lr", "grad_clip", "eps", "rank_scale"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"RRL {key} must be finite and positive")
    params["sequence_length"] = 1
    return params


def _network(nn, columns, params):
    class RecurrentWeights(nn.Module):
        def __init__(self):
            super().__init__()
            self.state = nn.GRU(6 * columns, params["hidden_size"], batch_first=True)
            self.policy = nn.Linear(params["hidden_size"], columns)

        def forward(self, trajectory):
            return self.policy(self.state(trajectory)[0]).softmax(dim=-1)

    return RecurrentWeights()


def _soft_rank(torch, scores, bins, scale, eps):
    """Linearly deposit mass into adjacent bins and interpolate the histogram mid-CDF."""
    centered = scores - scores.mean()
    standardized = centered / centered.detach().square().mean().add(eps).sqrt()
    position = (standardized / scale).tanh().add(1) * (bins - 1) / 2
    lower = position.detach().long().clamp(0, bins - 2)
    upper = lower + 1
    fraction = position - lower
    mass = torch.zeros(bins, device=scores.device, dtype=scores.dtype)
    mass = mass.scatter_add(0, lower, 1 - fraction).scatter_add(0, upper, fraction)
    cdf = mass.cumsum(0) - mass / 2
    return torch.lerp(cdf[lower], cdf[upper], fraction) / scores.numel()


def _corr(x, y, eps):
    x, y = x - x.mean(), y - y.mean()
    return (x * y).sum() / (x.square().sum().add(eps) * y.square().sum().add(eps)).sqrt()


def _combine(values, observed, weights, eps):
    return (values @ weights) / (observed @ weights).clamp_min(eps)


def _trajectory(source, date, params):
    end = source.positions[date]
    start = end - (params["trajectory_steps"] - 1) * params["step_sessions"]
    if start < 0:
        raise ValueError(f"RRL cannot build trajectory history for {date}")
    return source.dates[start:end + 1:params["step_sessions"]]


def _sections(torch, source, bundle, device):
    from scipy.stats import rankdata

    sections = {}
    for date, frame in bundle.frame.groupby("trade_date", sort=True):
        date = int(date)
        values = source.day(date).reindex(frame.ts_code).to_numpy(dtype=np.float32, copy=True)
        target = frame[bundle.label_column].to_numpy(dtype=np.float32, na_value=np.nan)
        observed = np.isfinite(values)
        keep = np.isfinite(target) & observed.any(axis=1)
        if keep.sum() < source.minimum:
            continue
        values, observed = values[keep], observed[keep]
        values[~observed] = 0
        target = rankdata(target[keep]).astype(np.float32)
        if target.max() == target.min():
            continue
        sections[date] = tuple(torch.as_tensor(a, device=device) for a in
                               (values, observed.astype(np.float32), target))
    return sections


def _score(section, weights, eps):
    values, observed, target = section
    return _combine(values, observed, weights, eps), target


class RRLAlphaModel(DailySequenceAlphaModel):
    prediction_checkpoint_schema = True

    def _prepare(self, source, dates, device, torch):
        paths = [_trajectory(source, date, self.params) for date in dates]
        source.prepare_states(day for path in paths for day in path)
        return torch.as_tensor(np.stack([source.trajectory(path) for path in paths]), device=device)

    def _evaluate(self, torch, sections, states):
        from scipy.stats import rankdata

        self.model.eval()
        params = self.params
        with torch.no_grad():
            weights = self.model(states)[:, -1]
            correlations = []
            for section, daily in zip(sections.values(), weights):
                score, target = _score(section, daily, params["eps"])
                ranks = torch.as_tensor(rankdata(score.cpu().numpy()), dtype=score.dtype, device=score.device)
                correlations.append(_corr(ranks, target, params["eps"]))
            ic = torch.stack(correlations).cpu().numpy()
            icir = float(ic.mean() / np.sqrt(ic.var() + params["eps"]))
            penalty = float((weights - 1 / self.input_dim).square().mean())
            objective = params["terminal_weight"] * ic.mean() + params["icir_weight"] * icir - params["equal_weight_penalty"] * penalty
        return float(objective), float(ic.mean()), icir, weights.mean(0).cpu().tolist()

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source = self._source(train)
        valid_source = self._source(valid)
        if context.model_search or not self.feature_columns:
            raise ValueError("RRL requires fixed parameters and a nonempty factor list")
        device = _device(torch, params["device"])
        training = _sections(torch, source, train, device)
        validation = _sections(torch, valid_source, valid, device)
        paths = {date: _trajectory(source, date, params) for date in training}
        paths = {date: steps for date, steps in paths.items() if all(day in training for day in steps)}
        if not paths or not validation or max(training) >= min(validation):
            raise ValueError("RRL requires full training trajectories and later validation sections")
        _set_seed(torch, params["seed"])
        self.model = _network(nn, self.input_dim, params).to(device)
        train_states = self._prepare(source, list(paths), device, torch)
        valid_states = self._prepare(valid_source, list(validation), device, torch)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        diagnostics = _diagnostics(context)
        best, stale, best_epoch = -np.inf, 0, 0
        self.loss_history = []
        print(f"rrl window={context.artifact_dir.name} episodes={len(paths)} valid_dates={len(validation)} "
              f"factors={self.input_dim}", flush=True)
        ordered_paths = list(paths.values())
        for epoch in range(1, params["epochs"] + 1):
            started = perf_counter()
            self.model.train()
            total_loss = torch.zeros((), device=device)
            for i in np.random.default_rng(params["seed"] + epoch).permutation(len(ordered_paths)):
                weights = self.model(train_states[i:i + 1])[0]
                rewards = []
                for date, step in zip(ordered_paths[i], weights):
                    score, target = _score(training[date], step, params["eps"])
                    rank = _soft_rank(torch, score, params["rank_bins"], params["rank_scale"], params["eps"])
                    rewards.append(_corr(rank, target, params["eps"]))
                rewards = torch.stack(rewards)
                icir = rewards.mean() / rewards.var(unbiased=False).add(params["eps"]).sqrt()
                deviation = (weights - 1 / self.input_dim).square().mean()
                loss = (params["equal_weight_penalty"] * deviation
                        - params["terminal_weight"] * rewards[-1] - params["icir_weight"] * icir)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), params["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                total_loss += loss.detach()
            score, ic, icir, mean_weights = self._evaluate(torch, validation, valid_states)
            if score > best + params["min_delta"]:
                best, stale, best_epoch = score, 0, epoch
                state = _cpu_state_dict(self.model)
                best_weights = mean_weights
            else:
                stale += 1
            loss = float(total_loss) / len(paths)
            elapsed = perf_counter() - started
            self.loss_history.append(dict(epoch=epoch, train_loss=loss, valid_objective=score,
                                          valid_rank_ic=ic, valid_icir=icir, elapsed_s=elapsed, stale_epochs=stale))
            if diagnostics["print_epoch"]:
                print(f"rrl epoch={epoch} loss={loss:.6g} valid_objective={score:.6g} "
                      f"valid_rank_ic={ic:.6g} valid_icir={icir:.6g} stale={stale} elapsed_s={elapsed:.2f}", flush=True)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.cpu().eval()
        self.model_info = dict(best_epoch=best_epoch, best_valid_objective=best,
            training_episodes=len(paths), validation_dates=len(validation),
            mean_validation_weights=dict(zip(self.feature_columns, best_weights)), params=params)

    def predict_bundle(self, bundle, context):
        torch, _ = _torch_modules()
        source = self._source(bundle)
        groups = bundle.frame.groupby("trade_date", sort=True).indices
        result = np.full(len(bundle.frame), np.nan, dtype=np.float32)
        if not groups:
            return pd.Series(result, index=bundle.frame.index)
        device = next(self.model.parameters()).device
        params = self.params
        with torch.no_grad():
            weights = self.model(self._prepare(source, list(groups), device, torch))[:, -1].cpu().numpy()
        for (date, indices), daily in zip(groups.items(), weights):
            symbols = bundle.frame.ts_code.iloc[indices]
            values = source.day(int(date)).reindex(symbols).to_numpy(dtype=np.float32, copy=True)
            observed = np.isfinite(values)
            values[~observed] = 0
            mass = observed @ daily
            result[indices] = np.divide(values @ daily, mass, out=np.full(len(indices), np.nan, dtype=np.float32),
                                        where=mass > 0)
        return pd.Series(result, index=bundle.frame.index)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(version=1, params=self.params, feature_columns=self.feature_columns,
            state_dict=_cpu_state_dict(self.model), model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        _, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("version") != 1:
            raise ValueError("unsupported RRL checkpoint")
        model = cls()
        model.params = _params(saved["params"])
        model.feature_columns = saved["feature_columns"]
        model.input_dim = len(model.feature_columns)
        model.model = _network(nn, model.input_dim, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
