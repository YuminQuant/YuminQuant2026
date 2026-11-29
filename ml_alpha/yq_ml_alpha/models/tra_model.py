"""DFQ-TRA tra2: independent GP and CNE6 routers with date-mature feedback."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.tra_sequence import rank_target
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    for key in ("sequence_length", "hidden_size", "num_layers", "num_heads", "feedforward_size",
                "num_states", "router_hidden_size", "history_days", "history_stride",
                "sinkhorn_iterations", "epochs", "patience", "average_epochs", "batch_size"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"TRA {key} must be a positive integer")
    if params["hidden_size"] % params["num_heads"] or params["num_states"] < 2:
        raise ValueError("TRA needs divisible attention heads and at least two predictors")
    for key in ("lr", "tau", "sinkhorn_temperature", "grad_clip", "eps"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"TRA {key} must be finite and positive")
    for key in ("correlation_weight", "transport_weight", "min_delta"):
        if not np.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"TRA {key} must be finite and nonnegative")
    if not 0 <= params["dropout"] < 1 or not 0 < params["transport_decay"] <= 1:
        raise ValueError("invalid TRA dropout or transport decay")
    if type(params["gradient_checkpointing"]) is not bool:
        raise ValueError("TRA gradient_checkpointing must be boolean")
    return params


def _branch(torch, nn, size, params):
    from torch.nn import functional
    from torch.utils.checkpoint import checkpoint

    class TemporalRouter(nn.Module):
        def __init__(self):
            super().__init__()
            width, states = params["hidden_size"], params["num_states"]
            router_width = params["router_hidden_size"]
            self.project = nn.Linear(size, width)
            self.input_dropout = nn.Dropout(params["dropout"])
            self.position_dropout = nn.Dropout(params["dropout"])
            step = torch.arange(params["sequence_length"], dtype=torch.float32)[:, None]
            scale = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-np.log(10000.0) / width))
            position = torch.zeros(params["sequence_length"], width)
            position[:, 0::2] = torch.sin(step * scale)
            position[:, 1::2] = torch.cos(step * scale[:width // 2])
            self.register_buffer("position", position, persistent=False)
            layer = nn.TransformerEncoderLayer(width, params["num_heads"], params["feedforward_size"],
                                               params["dropout"], batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=params["num_layers"])
            self.experts = nn.Linear(width, states)
            self.error_encoder = nn.LSTM(states + 1, router_width, batch_first=True)
            self.router = nn.Linear(width + router_width, states)

        def encode(self, host, device):
            def encode_block(block):
                values = self.project(self.input_dropout(block.to(device)))
                encoded = self.transformer(self.position_dropout(values + self.position))
                return encoded[:, -1]

            recompute = self.training and params["gradient_checkpointing"]
            return torch.cat([
                checkpoint(encode_block, block, use_reentrant=False) if recompute else encode_block(block)
                for block in host.split(params["batch_size"])
            ])

        def route(self, encoded, history):
            state = self.error_encoder(history)[1][0][-1]
            logits = self.router(torch.cat((encoded, state), dim=1))
            scaled = logits / params["tau"]
            # Equivalent to soft Gumbel-softmax with temperature tau.
            if self.training:
                noise = -torch.empty_like(logits).exponential_().log()
                scaled = scaled + noise / params["tau"]
            log_prob = functional.log_softmax(scaled, dim=1)
            expert_scores = self.experts(encoded)
            return (log_prob.exp() * expert_scores).sum(dim=1), expert_scores, log_prob

    return TemporalRouter()


def _sinkhorn(torch, cost, temperature, iterations):
    """Uniform column masses and unit row masses via log-domain scaling."""
    with torch.no_grad():
        log_weights = -cost.detach() / temperature
        column_mass = np.log(cost.shape[0] / cost.shape[1])
        for _ in range(iterations):
            log_weights = log_weights - log_weights.logsumexp(0, keepdim=True) + column_mass
            log_weights = log_weights - log_weights.logsumexp(1, keepdim=True)
        return log_weights.exp()


def _correlation(experts, eps):
    centered = experts - experts.mean(dim=0)
    unit = centered / centered.norm(dim=0).clamp_min(eps)
    corr = unit.T @ unit
    return (corr - corr.diag().diag()).square().sum() / (corr.shape[0] * (corr.shape[0] - 1))


def _history_days(source, asof, params):
    latest = source.positions[asof] - source.horizon
    offsets = range(0, params["history_days"], params["history_stride"])
    return [source.dates[latest - offset] if latest >= offset else None for offset in reversed(offsets)]


@dataclass(frozen=True)
class _Section:
    date: int
    symbols: list[str]
    observed: np.ndarray
    target: np.ndarray


def _sections(frame, label):
    result = []
    for date, rows in frame.groupby("trade_date", sort=True):
        raw = rows[label].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = np.flatnonzero(np.isfinite(raw))
        if len(valid) >= 2:
            result.append(_Section(int(date), rows.ts_code.tolist(), valid, rank_target(raw)[valid]))
    return result


class _ErrorHistory:
    """Keep only recent errors for the active branch; never persist observations."""

    def __init__(self, torch, source, branch_source, network, params, device):
        self.torch = torch
        self.source, self.branch_source = source, branch_source
        self.network, self.params, self.device = network, params, device
        self.errors = {}

    def _score(self, date, asof):
        symbols = self.source.symbols(date)
        if not symbols:
            return pd.Index([]), None
        target = self.source.mature_target(date, asof, symbols)
        observed = np.flatnonzero(np.isfinite(target))
        if not len(observed):
            return pd.Index([]), None
        torch = self.torch
        selected = [symbols[i] for i in observed]
        restore_training = self.network.training
        try:
            self.network.eval()
            with torch.no_grad():
                host = torch.from_numpy(self.branch_source.get(date, selected))
                experts = self.network.experts(self.network.encode(host, self.device)).cpu().numpy()
        finally:
            self.network.train(restore_training)
        errors = np.square(experts - target[observed, None])
        if not np.isfinite(errors).all():
            raise ValueError(f"nonfinite TRA historical prediction errors on {date}")
        return pd.Index(selected), errors

    def inputs(self, asof, symbols):
        dates = _history_days(self.source, asof, self.params)
        size = self.params["num_states"]
        values = np.zeros((len(symbols), len(dates), size + 1), dtype=np.float32)
        first = self.source.positions[asof] - self.source.horizon - self.params["history_days"] + 1
        for date in list(self.errors):
            if self.source.positions[date] < first:
                del self.errors[date]
        for i, date in enumerate(dates):
            if date is None:
                continue
            if date not in self.errors:
                self.errors[date] = self._score(date, asof)
            keys, errors = self.errors[date]
            if errors is not None:
                positions = keys.get_indexer(symbols)
                keep = positions >= 0
                values[keep, i, :size] = errors[positions[keep]]
                values[keep, i, size] = 1
        return self.torch.from_numpy(values).to(self.device)


class TRAAlphaModel(DailySequenceAlphaModel):
    def _networks(self, torch, nn):
        return nn.ModuleDict({
            "gp": _branch(torch, nn, len(self.feature_columns), self.params),
            "risk": _branch(torch, nn, len(self.risk_columns), self.params),
        })

    def _prepare_risk(self, source, dates):
        anchors = {day for date in dates for day in _history_days(source, date, self.params)
                   if day is not None and (window := source.window_dates(day)) and window[0] >= source.first_date}
        source.prepare_risk(anchors | set(dates))

    def _outputs(self, torch, branch, cache, date, symbols, device):
        feedback = cache.inputs(date, symbols)
        host = torch.from_numpy(cache.branch_source.get(date, symbols))
        hidden = branch.encode(host, device)
        return branch.route(hidden, feedback)

    def _evaluate(self, torch, source, branch_source, network, sections, device):
        network.eval()
        cache = _ErrorHistory(torch, source, branch_source, network, self.params, device)
        values = []
        with torch.no_grad():
            for section in sections:
                target = section.target
                if target.std() <= self.params["eps"]:
                    continue
                scores = self._outputs(torch, network, cache, section.date, section.symbols, device)[0]
                scores = scores.cpu().numpy()[section.observed]
                if not np.isfinite(scores).all():
                    raise ValueError(f"nonfinite TRA validation scores on {section.date}")
                values.append(float(np.corrcoef(scores, target)[0, 1]) if scores.std() > self.params["eps"] else 0.0)
        if not values:
            raise ValueError("TRA requires usable validation cross-sections")
        return float(np.mean(values))

    def _fit_branch(self, torch, name, train_source, valid_source, training, validation, device, context):
        params = self.params
        network = self.model[name].to(device)
        training_values = train_source if name == "gp" else train_source.risk
        validation_values = valid_source if name == "gp" else valid_source.risk
        if name == "risk":
            self._prepare_risk(train_source, [section.date for section in training])
            self._prepare_risk(valid_source, [section.date for section in validation])
        optimizer = torch.optim.Adam(network.parameters(), lr=params["lr"])
        diagnostics = _diagnostics(context)
        best, state, best_epoch, stale, step = -np.inf, None, 0, 0, 0
        recent = deque(maxlen=params["average_epochs"])
        for epoch in range(1, params["epochs"] + 1):
            started = perf_counter()
            network.train()
            totals = torch.zeros(4, device=device)
            cache = _ErrorHistory(torch, train_source, training_values, network, params, device)
            for section in training:
                optimizer.zero_grad(set_to_none=True)
                score, experts, log_prob = self._outputs(torch, network, cache, section.date, section.symbols, device)
                keep = torch.as_tensor(section.observed, device=device)
                target = torch.as_tensor(section.target, device=device)
                errors = (experts[keep] - target[:, None]).square()
                mse = (score[keep] - target).square().mean()
                corr = _correlation(experts, params["eps"])
                assignments = _sinkhorn(torch, errors, params["sinkhorn_temperature"], params["sinkhorn_iterations"])
                transport = -(assignments * log_prob[keep]).sum(dim=1).mean()
                weight = params["transport_weight"] * params["transport_decay"] ** step
                loss = mse + params["correlation_weight"] * corr + weight * transport
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), params["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                step += 1
                totals += torch.stack((loss, mse, corr, transport)).detach()
            live = _cpu_state_dict(network)
            recent.append(live)
            averaged = {key: sum(weights[key] for weights in recent) / len(recent) for key in live}
            network.load_state_dict(averaged)
            metric = self._evaluate(torch, valid_source, validation_values, network, validation, device)
            network.load_state_dict(live)
            improved = metric > best + params["min_delta"]
            if improved:
                best, state, best_epoch, stale = metric, averaged, epoch, 0
            else:
                stale += 1
            loss, mse, corr, transport = (totals / len(training)).tolist()
            elapsed = perf_counter() - started
            self.loss_history.append(dict(window_id=context.artifact_dir.name, branch=name, epoch=epoch,
                train_dates=len(training), train_loss=loss, train_mse=mse, correlation_loss=corr,
                transport_loss=transport, valid_ic=metric, best_ic=best, is_best=improved,
                stale_epochs=stale, elapsed_seconds=elapsed))
            if diagnostics["print_epoch"]:
                print(f"tra branch={name} epoch={epoch} dates={len(training)} loss={loss:.6g} "
                      f"mse={mse:.6g} correlation={corr:.6g} transport={transport:.6g} "
                      f"valid_ic={metric:.6g} stale={stale} elapsed_s={elapsed:.2f}", flush=True)
            if stale >= params["patience"]:
                break
        network.load_state_dict(state)
        network.to("cpu").eval()
        return {"best_epoch": best_epoch, "best_valid_ic": best}

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source, valid_source = self._source(train), self._source(valid)
        self.risk_columns = list(source.risk.columns)
        if (context.model_search or not self.input_dim or train.frame.empty or valid.frame.empty
                or list(valid_source.risk.columns) != self.risk_columns
                or train.label_column != context.label_column or valid.label_column != context.label_column
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError("TRA requires chronological splits and matching feature and label schemas")
        training, validation = (_sections(bundle.frame, context.label_column) for bundle in (train, valid))
        if not training or not validation:
            raise ValueError("TRA requires labeled cross-sections in both splits")
        _set_seed(torch, self.params["seed"])
        device = _device(torch, self.params["device"])
        self.model = self._networks(torch, nn)
        self.loss_history = []
        best = {name: self._fit_branch(torch, name, source, valid_source, training, validation, device, context)
                for name in ("gp", "risk")}
        self.model_info = dict(params=self.params, gp_columns=self.feature_columns,
            risk_columns=self.risk_columns, branches=best, train_dates=len(training), valid_dates=len(validation),
            history_label_maturity_sessions=source.horizon, prediction="equal_mean_gp_and_risk")

    def predict_bundle(self, bundle, context):
        torch, _ = _torch_modules()
        if self.model is None or self.feature_columns != list(context.feature_columns):
            raise ValueError("TRA requires a fitted checkpoint and identical GP feature columns")
        source = self._source(bundle)
        if list(source.risk.columns) != self.risk_columns:
            raise ValueError("TRA prediction Barra feature order changed")
        groups = bundle.frame.groupby("trade_date", sort=True).indices
        result = np.zeros(len(bundle.frame), dtype=np.float32)
        if not groups:
            return pd.Series(result, index=bundle.frame.index)
        self._prepare_risk(source, list(groups))
        device = _device(torch, self.params["device"])
        with torch.no_grad():
            for name, values in (("gp", source), ("risk", source.risk)):
                branch = self.model[name].to(device).eval()
                cache = _ErrorHistory(torch, source, values, branch, self.params, device)
                try:
                    for date, indices in groups.items():
                        symbols = bundle.frame.ts_code.iloc[indices].tolist()
                        scores = self._outputs(torch, branch, cache, int(date), symbols, device)[0].cpu().numpy()
                        if not np.isfinite(scores).all():
                            raise ValueError(f"nonfinite TRA {name} scores on {date}")
                        result[indices] += 0.5 * scores
                finally:
                    branch.to("cpu")
        return pd.Series(result, index=bundle.frame.index)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="tra2", version=1, params=self.params,
            feature_columns=self.feature_columns, risk_columns=self.risk_columns,
            state_dict=_cpu_state_dict(self.model), model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "tra2" or saved.get("version") != 1:
            raise ValueError("unsupported TRA checkpoint")
        instance = cls()
        instance.params = _params(saved["params"])
        instance.feature_columns = saved["feature_columns"]
        instance.risk_columns = saved["risk_columns"]
        instance.input_dim = len(instance.feature_columns)
        instance.model = instance._networks(torch, nn)
        instance.model.load_state_dict(saved["state_dict"])
        instance.model.eval()
        instance.model_info, instance.loss_history = saved["model_info"], saved["loss_history"]
        return instance
