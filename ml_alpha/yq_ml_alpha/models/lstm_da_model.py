"""DoubleAdapt with a daily-bar LSTM forecaster."""
from __future__ import annotations

from copy import deepcopy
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

    return DoubleAdapt()


class _Learner:
    """One-step first-order adaptation and delayed updates against issued states."""

    def __init__(self, network, torch, params, *, online):
        from torch.func import functional_call

        self.network, self.torch, self.params = network, torch, params
        self.call = functional_call
        self.device = _device(torch, params["device"])
        network.to(self.device).train(not online)
        # cuDNN needs its training kernels for gradient steps. Online dropout
        # remains disabled because it is a separate module.
        for layer in network.forecaster.layers:
            layer.train()
        self.online = online
        self.optimizer = torch.optim.Adam(network.parameters(), lr=params["online_lr" if online else "outer_lr"])

    def _loss(self, prediction, target):
        valid = self.torch.isfinite(target)
        return (self.torch.where(valid, prediction, 0) - self.torch.where(valid, target, 0)).square().sum()

    def _adapted_label(self, target, gates, scale, bias):
        target = self.torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        return target * (gates @ scale) + gates @ bias

    def issue(self, support):
        torch = self.torch
        forecast = dict(self.network.forecaster.named_parameters())
        adapter = dict(self.network.adapter.named_parameters())
        gradients = [torch.zeros_like(value) for value in forecast.values()]
        chunks, count = support
        if count:
            for host, labels in chunks:
                x, y = host.to(self.device), labels.to(self.device)
                with torch.no_grad():
                    adapted, gates, scale, bias = self.network.adapter(x)
                    target = self._adapted_label(y, gates, scale, bias).masked_fill(~torch.isfinite(y), torch.nan)
                loss = self._loss(self.call(self.network.forecaster, forecast, (adapted,)), target)
                pieces = torch.autograd.grad(loss / count, tuple(forecast.values()))
                for total, piece in zip(gradients, pieces):
                    total.add_(piece)
        fast = {key: (value.detach() - self.params["inner_lr"] * grad).requires_grad_()
                for (key, value), grad in zip(forecast.items(), gradients)}
        # Later feedback must differentiate the parameters that issued the scores.
        if self.online:
            adapter = {key: value.detach().clone().requires_grad_() for key, value in adapter.items()}
        return fast, adapter

    def _predict(self, state, x):
        fast, adapter = state
        values, gates, scale, bias = self.call(self.network.adapter, adapter, (x,))
        transformed = self.call(self.network.forecaster, fast, (values,))
        return transformed * (gates @ scale.reciprocal()) - gates @ (bias / scale)

    def update(self, state, support, query):
        torch = self.torch
        chunks, count = query
        if not count:
            return None
        self.optimizer.zero_grad(set_to_none=True)
        fast, adapter = state
        mean_query_loss = torch.zeros((), device=self.device)
        for host, labels in chunks:
            loss = self._loss(self._predict(state, host.to(self.device)), labels.to(self.device)) / count
            loss.backward()
            mean_query_loss += loss.detach()
        chunks, count = support
        if count:
            for host, labels in chunks:
                x, y = host.to(self.device), labels.to(self.device)
                _, gates, scale, bias = self.call(self.network.adapter, adapter, (x,))
                regularizer = self._loss(self._adapted_label(y, gates, scale, bias), y)
                (regularizer * (self.params["label_regularization"] / count)).backward()
        # First-order approximation transfers query gradients from task weights
        # to the learned initialization, without retaining a support graph.
        for key, parameter in self.network.forecaster.named_parameters():
            parameter.grad = fast[key].grad
        if self.online:
            for key, parameter in self.network.adapter.named_parameters():
                parameter.grad = adapter[key].grad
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

    def fit_bundle(self, train, valid, context):
        from scipy.stats import rankdata

        torch, nn = _torch_modules()
        params = self.params = dict(context.model_params)
        sections = OnlineBarSections(params["batch_size"], context.label_column)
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
        episodes = [(support, query) for support, query in episodes if support[1] and query[1]]
        if not episodes:
            raise ValueError("DoubleAdapt has no complete offline adaptation tasks")
        validation = list(schedule.blocks(valid_dates[0], valid_dates[-1], sessions=length,
                                           sampled_dates=sampled_train | sampled_valid))
        validation_targets = {}
        for date in valid_dates:
            labels, _ = sections.targets[date]
            target = torch.cat(labels).numpy()
            keep = np.isfinite(target)
            if keep.sum() >= 2 and np.ptp(target[keep]) > 0:
                validation_targets[date] = keep, rankdata(target[keep])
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
                                          train_query_mse=float(train_loss), valid_rank_ic=rank_ic,
                                          is_best=improved, stale_epochs=stale))
            if diagnostics["enabled"] and diagnostics["print_epoch"]:
                print(f"lstm-da epoch={epoch} train_query_mse={train_loss:.6g} "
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
