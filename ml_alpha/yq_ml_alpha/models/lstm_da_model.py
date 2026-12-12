"""DoubleAdapt with a daily-bar LSTM and date-wise differentiable RankIC."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.data.online_windows import SettledOnlineCalendar
from yq_ml_alpha.features.rawbar_last_value import LastValueDailyBarProvider
from yq_ml_alpha.models.torch_support import TorchAlphaModel, _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.pipelines.online_prediction import OnlineBarSections, prepare_online_bar_prediction, replay_online


def _network(torch, nn, params):
    from torch.nn.functional import normalize

    length, width, hidden = params["sequence_length"], params["input_size"], params["hidden_size"]
    heads, key_width = params["adapter_heads"], params["label_key_width"]

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.LSTM(width, hidden, batch_first=True),
                                         nn.LSTM(hidden, hidden, batch_first=True)])
            self.dropout = nn.Dropout(params["dropout"])
            self.output = nn.Linear(hidden, 1)

        def forward(self, x):
            x = self.dropout(self.layers[0](x)[0])
            _, (state, _) = self.layers[1](x)
            return self.output(state[-1]).squeeze(1)

    class DataAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_keys = nn.Parameter(torch.empty(heads, width))
            self.feature_maps = nn.Parameter(torch.zeros(heads, width, width))
            self.feature_bias = nn.Parameter(torch.zeros(heads, width))
            self.label_project = nn.Linear(length * width, key_width)
            self.label_keys = nn.Parameter(torch.empty(heads, key_width))
            self.label_log_scale = nn.Parameter(torch.zeros(heads))
            self.label_bias = nn.Parameter(torch.zeros(heads))
            nn.init.xavier_uniform_(self.feature_keys)
            nn.init.xavier_uniform_(self.label_keys)

        def gates(self, values, keys):
            similarity = normalize(values, dim=-1) @ normalize(keys, dim=-1).T
            return (similarity / params["adapter_temperature"]).softmax(dim=-1)

        def forward(self, x):
            gates = self.gates(x, self.feature_keys)
            weights = (gates @ self.feature_maps.flatten(1)).unflatten(-1, (width, width))
            features = x + (x.unsqueeze(-2) @ weights).squeeze(-2) + gates @ self.feature_bias
            label_gates = self.gates(self.label_project(x.flatten(1)), self.label_keys)
            return features, label_gates, self.label_log_scale.exp(), self.label_bias

    class DoubleAdapt(nn.Module):
        def __init__(self):
            super().__init__()
            self.forecaster = Forecaster()
            self.adapter = DataAdapter()
            self.log_step = nn.Parameter(torch.tensor(math.log(params["inner_lr"])))

    return DoubleAdapt()


def _soft_rank(values, temperature):
    # Put scores and adapted returns on a common scale before pairwise comparisons.
    centered = values - values.mean()
    z = centered * (centered.square().mean() + 1e-12).rsqrt()
    # The diagonal contributes 0.5. Return fractional midranks, including ties.
    return (((z[:, None] - z[None, :]) / temperature).sigmoid().sum(1) + 0.5) / len(z)


def _negative_rank_ic(prediction, target_rank, temperature):
    def unit(x):
        centered = x - x.mean()
        return centered * (centered.square().sum() + 1e-12).rsqrt()

    return -unit(_soft_rank(prediction, temperature)).dot(unit(target_rank))


@dataclass
class _Target:
    rows: object
    returns: object
    ranks: object


@dataclass
class _IssuedTask:
    initial: dict
    fast: dict
    adapter: dict
    log_step: object
    rng: object


class _Learner:
    """Differentiate through the inner step, including delayed online feedback."""

    def __init__(self, network, torch, params, *, online):
        from torch.func import functional_call

        self.network, self.torch, self.params = network, torch, params
        self.temperature = params["rank_temperature"]
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("rank_temperature must be finite and positive")
        self.call = functional_call
        self.device = _device(torch, params["device"])
        network.to(self.device).train(not online)
        # The query uses cuDNN's training kernels. Dropout is separate and
        # stays disabled online, including during delayed feedback.
        for layer in network.forecaster.layers:
            layer.train()
        self.online = online
        self.optimizer = torch.optim.Adam(network.parameters(), lr=params["online_lr" if online else "outer_lr"])

    def _support_losses(self, initial, adapter, chunks, labels):
        torch = self.torch
        rows, y = labels.rows.to(self.device), labels.returns.to(self.device)
        predictions, scales, shifts = [], [], []
        # The cuDNN LSTM backward does not support the second derivative.
        with torch.backends.cudnn.flags(enabled=False):
            for host in chunks:
                x = host.to(self.device)
                adapted, gates, scale, bias = self.call(self.network.adapter, adapter, (x,))
                predictions.append(self.call(self.network.forecaster, initial, (adapted,)))
                scales.append(gates @ scale)
                shifts.append(gates @ bias)
        prediction = torch.cat(predictions)[rows]
        target = y * torch.cat(scales)[rows] + torch.cat(shifts)[rows]
        # Hard ranks here would cut off the meta-gradient to the label adapter.
        ranks = _soft_rank(target, self.temperature)
        return _negative_rank_ic(prediction, ranks, self.temperature), (target - y).square().mean()

    def issue(self, support):
        torch = self.torch

        def snapshot(value):
            return value.detach().clone().requires_grad_() if self.online else value

        initial = {k: snapshot(v) for k, v in self.network.forecaster.named_parameters()}
        adapter = {k: snapshot(v) for k, v in self.network.adapter.named_parameters()}
        log_step = snapshot(self.network.log_step)
        gradients = [torch.zeros_like(value) for value in initial.values()]
        rng = None
        if support:
            if not self.online and self.params["dropout"]:
                rng = (torch.cuda.get_rng_state(self.device) if self.device.type == "cuda"
                       else torch.get_rng_state())
            for chunks, labels in support:
                loss, _ = self._support_losses(initial, adapter, chunks, labels)
                pieces = torch.autograd.grad(loss / len(support), tuple(initial.values()))
                for total, piece in zip(gradients, pieces):
                    total.add_(piece)
        step = log_step.detach().exp()
        fast = {key: (value.detach() - step * grad).requires_grad_()
                for (key, value), grad in zip(initial.items(), gradients)}
        return _IssuedTask(initial, fast, adapter, log_step, rng)

    def _predict(self, state, x):
        values, gates, scale, bias = self.call(self.network.adapter, state.adapter, (x,))
        transformed = self.call(self.network.forecaster, state.fast, (values,))
        return transformed * (gates @ scale.reciprocal()) - gates @ (bias / scale)

    def _backward_support(self, state, support):
        # VJP of theta' = theta - step * grad(L_support). Replay one date
        # at a time, so a pending query never retains an LSTM activation graph.
        torch = self.torch
        for key, value in state.initial.items():
            # Autograd accumulates in place. Keep the query vector fixed for every chunk.
            value.grad = state.fast[key].grad.clone()
        if not support:
            return
        cuda = self.device.type == "cuda"
        with torch.random.fork_rng(devices=[self.device] if cuda else [], enabled=state.rng is not None):
            if state.rng is not None:
                if cuda:
                    torch.cuda.set_rng_state(state.rng, self.device)
                else:
                    torch.set_rng_state(state.rng)
            for chunks, labels in support:
                loss, regularizer = self._support_losses(state.initial, state.adapter, chunks, labels)
                derivatives = torch.autograd.grad(loss, tuple(state.initial.values()), create_graph=True)
                directional = sum((g * v.grad).sum() for g, v in zip(derivatives, state.fast.values()))
                objective = self.params["label_regularization"] * regularizer - state.log_step.exp() * directional
                (objective / len(support)).backward()

    def update(self, state, support, query):
        torch = self.torch
        if not query:
            return None
        self.optimizer.zero_grad(set_to_none=True)
        mean_query_loss = torch.zeros((), device=self.device)
        for chunks, labels in query:
            scores = torch.cat([self._predict(state, host.to(self.device)) for host in chunks])
            prediction = scores[labels.rows.to(self.device)]
            loss = _negative_rank_ic(prediction, labels.ranks.to(self.device), self.temperature) / len(query)
            loss.backward()
            mean_query_loss += loss.detach()
        self._backward_support(state, support)
        if self.online:
            for key, parameter in self.network.forecaster.named_parameters():
                parameter.grad = state.initial[key].grad
            for key, parameter in self.network.adapter.named_parameters():
                parameter.grad = state.adapter[key].grad
            self.network.log_step.grad = state.log_step.grad
        self.optimizer.step()
        return float(mean_query_loss)

    def score(self, state, chunks):
        with self.torch.no_grad():
            scores = self.torch.cat([
                self._predict(state, host.to(self.device)).cpu() for host in chunks
            ]).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite DoubleAdapt prediction")
        return scores


class LSTMDoubleAdaptAlphaModel(TorchAlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True

    @staticmethod
    def make_feature_provider(config):
        if config.features.params["sequence_length"] != config.model.params["sequence_length"]:
            raise ValueError("DoubleAdapt requires matching model and bar-history lengths")
        return LastValueDailyBarProvider(config)

    @classmethod
    def prepare_prediction(cls, config, calendar, dates):
        return prepare_online_bar_prediction(cls, config, calendar, dates)

    def online_learner(self):
        torch, _ = _torch_modules()
        return _Learner(self.model, torch, self.params, online=True)

    @staticmethod
    def prepare_target(values):
        from scipy.stats import rankdata

        torch, _ = _torch_modules()
        rows = np.flatnonzero(np.isfinite(values))
        y = values[rows]
        if len(y) < 2 or np.ptp(y) == 0:
            return None
        ranks = (rankdata(y, method="average") / len(y)).astype(np.float32)
        return _Target(torch.from_numpy(rows), torch.from_numpy(y), torch.from_numpy(ranks))

    def fit_bundle(self, train, valid, context):
        from scipy.stats import rankdata

        torch, nn = _torch_modules()
        params = self.params = dict(context.model_params)
        sections = OnlineBarSections(params["batch_size"], context.label_column, self.prepare_target)
        sections.add(train)
        sections.add(valid)
        train_dates, valid_dates = (sorted(map(int, split.frame.trade_date.unique())) for split in (train, valid))
        if not train_dates or not valid_dates or context.label_lookahead_days is None or context.model_search:
            raise ValueError("DoubleAdapt requires dated train/validation splits and an explicit label horizon")
        calendar = TradingCalendar.load(context.data_root)
        schedule = SettledOnlineCalendar(calendar, context.label_lookahead_days)
        sampled_train, sampled_valid = set(train_dates), set(valid_dates)
        length = params["task_sessions"]
        episodes = [
            (sections.labeled(block.support, block.cutoff, schedule),
             sections.labeled([date for date in block.query if date in sampled_train],
                              train.information_cutoff, schedule))
            for block in schedule.blocks(train_dates[0], train_dates[-1], sessions=length,
                                         sampled_dates=sampled_train)
            if schedule.support_bounds(block.origin, length)[0] >= schedule.positions[train_dates[0]]
        ]
        episodes = [(support, query) for support, query in episodes if support and query]
        if not episodes:
            raise ValueError("DoubleAdapt has no complete offline adaptation tasks")
        validation = list(schedule.blocks(valid_dates[0], valid_dates[-1], sessions=length,
                                           sampled_dates=sampled_train | sampled_valid))
        validation_targets = {}
        for date in valid_dates:
            labels = sections.targets[date]
            if labels is not None:
                validation_targets[date] = labels.rows.numpy(), labels.ranks.numpy()
        _set_seed(torch, params["seed"])
        self.model = _network(torch, nn, params)
        learner = _Learner(self.model, torch, params, online=False)
        diagnostics = _diagnostics(context)
        best_rank_ic, best_epoch, stale, state = -np.inf, 0, 0, None
        self.loss_history = []
        for epoch in range(1, params["epochs"] + 1):
            train_loss = np.mean([learner.update(learner.issue(support), support, query)
                                  for support, query in episodes])
            online = _Learner(deepcopy(self.model), torch, params, online=True)
            correlations = []
            for date, prediction in replay_online(validation, schedule, sections, online, validation_targets):
                keep, target_rank = validation_targets[date]
                if np.ptp(prediction[keep]) > 0:
                    correlations.append(np.corrcoef(rankdata(prediction[keep]), target_rank)[0, 1])
            del online
            rank_ic = float(np.mean(correlations)) if correlations else np.nan
            if not np.isfinite([train_loss, rank_ic]).all():
                raise ValueError(f"nonfinite DoubleAdapt training or validation metric at epoch {epoch}")
            improved = rank_ic > best_rank_ic
            if improved:
                best_rank_ic, best_epoch, stale, state = rank_ic, epoch, 0, _cpu_state_dict(self.model)
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                                          inner_lr=float(self.model.log_step.detach().exp()),
                                          train_query_neg_rank_ic=float(train_loss), valid_rank_ic=rank_ic,
                                          is_best=improved, stale_epochs=stale))
            if diagnostics["enabled"] and diagnostics["print_epoch"]:
                print(f"lstm-da epoch={epoch} train_query_neg_rank_ic={train_loss:.6g} "
                      f"valid_rank_ic={rank_ic:.6g} patience={stale}/{params['patience']}", flush=True)
            if params["patience"] > 0 and stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.model_info = dict(best_epoch=best_epoch, best_valid_rank_ic=best_rank_ic,
                               offline_tasks=len(episodes), epochs_run=len(self.loss_history))

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(params=self.params, weights=_cpu_state_dict(self.model)), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        model = cls()
        model.params = saved["params"]
        model.model = _network(torch, nn, model.params)
        model.model.load_state_dict(saved["weights"])
        model.model.eval()
        return model
