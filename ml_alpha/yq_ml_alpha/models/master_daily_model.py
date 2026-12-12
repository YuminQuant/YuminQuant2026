"""MASTER with learned daily risk, market gates and label-settled DoubleAdapt."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.data.dataset import DatasetBuilder
from yq_ml_alpha.data.online_windows import SettledOnlineCalendar
from yq_ml_alpha.features.master_daily import BARS, FACTORS, MasterDailyProvider
from yq_ml_alpha.models.torch_support import (
    TorchAlphaModel, _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules,
)
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.artifacts import validate_manifest, window_artifact_path
from yq_ml_alpha.pipelines.online_prediction import replay_online
from yq_ml_alpha.pipelines.runtime import _label_horizon, build_windows


def _networks(torch, nn, p):
    import torch.nn.functional as fn

    width = len(BARS) + len(FACTORS) + p["risk_count"]
    hidden, heads = p["hidden_size"], p["attention_heads"]
    risk_width = p["risk_hidden_size"]

    class DeepRisk(nn.Module):
        """Implicit stock attention plus a parallel unmodified per-stock history."""

        def __init__(self):
            super().__init__()
            size = p["risk_inputs"]
            self.graph = nn.Linear(size, size * 3)
            self.temporal = nn.GRU(size, risk_width, batch_first=True)
            self.spatial = nn.GRU(size, risk_width, batch_first=True)
            self.heads = nn.ModuleList(nn.Linear(risk_width, p["risk_count"] // 2) for _ in range(2))

        def aggregate(self, day):
            q, k, v = self.graph(day).chunk(3, dim=-1)
            return day + fn.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]

        def forward(self, raw, graph):
            def encode(x, gru, linear):
                return linear(gru(x)[1][-1])
            result = torch.cat([encode(raw, self.temporal, self.heads[0]),
                                encode(graph, self.spatial, self.heads[1])], dim=1)
            return (result - result.mean(dim=0)) / result.std(dim=0, unbiased=False).clamp_min(1e-6)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.mix = nn.Linear(hidden, hidden)
            self.dropout = nn.Dropout(p["dropout"])
            self.ffn = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, p["feedforward_size"]),
                                     nn.ReLU(), nn.Dropout(p["dropout"]),
                                     nn.Linear(p["feedforward_size"], hidden), nn.Dropout(p["dropout"]))

        def forward(self, x):
            q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, heads, hidden // heads)).unbind(2)
            attn = fn.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + self.dropout(self.mix(attn.transpose(1, 2).flatten(2)))
            return x + self.ffn(x)

    class Master(nn.Module):
        def __init__(self):
            super().__init__()
            self.indices = nn.Linear(p["index_width"], width)
            self.risk = nn.Linear(p["risk_count"] * len(p["risk_windows"]) * 3, width)
            self.merge = nn.Linear(2 * width, width)
            self.encode = nn.Linear(width, hidden)
            phase = torch.arange(p["sequence_length"])[:, None] * (
                10000 ** (-torch.arange(0, hidden, 2, dtype=torch.float32) / hidden))
            self.register_buffer("position", torch.stack([phase.sin(), phase.cos()], -1).flatten(1))
            self.temporal = Attention()
            self.cross = Attention()
            self.query = nn.Linear(hidden, hidden, bias=False)
            self.output = nn.Linear(hidden, 1)

        def forward(self, x, market, state):
            def gate(logits):
                return width * (logits / p["gate_temperature"]).softmax(dim=-1)
            weights = self.merge(torch.cat((gate(self.indices(market)), gate(self.risk(state)))))
            x = self.encode(x * weights) + self.position
            # Each attention call sees the full key population for every time step.
            z = self.cross(self.temporal(x).transpose(0, 1)).transpose(0, 1)
            scores = (z * self.query(z[:, -1:])).sum(dim=-1).softmax(dim=1)
            return self.output((scores.unsqueeze(-1) * z).sum(dim=1)).squeeze(-1).sigmoid()

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            n = p["adapter_heads"]
            self.keys = nn.Parameter(torch.empty(n, width))
            self.maps = nn.Parameter(torch.zeros(width, n * width))
            self.bias = nn.Parameter(torch.zeros(n, width))
            self.label_keys = nn.Parameter(torch.empty(n, width))
            self.log_scale = nn.Parameter(torch.zeros(n))
            self.shift = nn.Parameter(torch.zeros(n))
            nn.init.xavier_uniform_(self.keys)
            nn.init.xavier_uniform_(self.label_keys)

        def forward(self, x):
            def gates(v, k):
                return ((fn.normalize(v, dim=-1) @ fn.normalize(k, dim=-1).T)
                        / p["adapter_temperature"]).softmax(dim=-1)
            def transform(chunk):
                linear = (chunk @ self.maps).unflatten(-1, (p["adapter_heads"], width))
                return chunk + (gates(chunk, self.keys).unsqueeze(-1) * (linear + self.bias)).sum(dim=-2)
            label = gates(x.mean(1), self.label_keys)
            features = torch.cat([transform(chunk) for chunk in x.split(p["batch_size"])])
            return features, label @ self.log_scale.exp(), label @ self.shift

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = Adapter()
            self.master = Master()
            self.log_step = nn.Parameter(torch.tensor(float(np.log(p["inner_lr"]))))

    return DeepRisk(), Model()


def _risk_loss(torch, z, target, p):
    """Penalize VIF while maximizing the R² across forward-return horizons."""
    identity = torch.eye(z.shape[1], device=z.device)
    penalty = p["risk_ridge"] * identity
    y = target - target.mean(0)
    gram = z.T @ z / len(z)
    inverse = torch.linalg.solve(gram + penalty, identity)
    residual = y - z @ (inverse @ (z.T @ y / len(z)))
    error = residual.square().sum(0) / y.square().sum(0).clamp_min(1e-8)
    return error.mean() + p["risk_vif_weight"] * inverse.diagonal().mean()


def _risk_batches(torch, history, dates, params, cutoff):
    """Use only training dates whose forward closing prices have already matured."""
    batches = []
    horizons = params["risk_horizons"]
    for date in dates:
        pos = history.positions[date]
        if pos + max(horizons) >= len(history.dates):
            continue
        days = [history.dates[pos + h] for h in horizons]
        if days[-1] > cutoff or any(d not in history.raw for d in days):
            continue
        index, values, _ = history.raw[date]
        target = np.empty((len(index), len(days)), dtype=np.float32)
        for i, future in enumerate(days):
            symbols, later, _ = history.raw[future]
            rows = symbols.get_indexer(index)
            target[:, i] = np.where(rows >= 0, later[rows, 3] / values[:, 3] - 1, np.nan)
        keep = np.flatnonzero(np.isfinite(target).all(1))
        if len(keep) > params["risk_count"]:
            batches.append((date, torch.from_numpy(keep), torch.from_numpy(target[keep])))
    return batches


class _RiskWindows:
    """Align past sessions to the current population once; each graph uses its own day's full universe."""

    def __init__(self, torch, source, params, device):
        self.torch, self.length, self.device = torch, params["risk_window"], device
        self.raw = {d: torch.from_numpy(x).to(device) for d, x in source.risk.items()}
        self.graph = {}
        self.source = source
        self.alignments = {}
        self.train_windows = {}

    def inputs(self, day, network, *, frozen):
        if day not in self.alignments:
            pos = self.source.positions[day]
            dates = self.source.dates[pos + 1 - self.length:pos + 1]
            index = self.source.raw[day][0]
            rows = np.stack([self.source.raw[d][0].get_indexer(index) for d in dates])
            self.alignments[day] = dates, self.torch.as_tensor(rows, device=self.device)
        dates, rows = self.alignments[day]
        grouped = []
        for date in dates:
            if date not in self.graph:
                value = network.aggregate(self.raw[date])
                if frozen:
                    self.graph[date] = value
            else:
                value = self.graph[date]
            grouped.append(value)
        def align(matrices):
            x = self.torch.stack([matrix[index] for matrix, index in zip(matrices, rows)], dim=1)
            return x.masked_fill(rows.T.unsqueeze(-1) < 0, 0)
        if day in self.train_windows:
            raw = self.train_windows[day]
        else:
            raw = align([self.raw[d] for d in dates])
            if not frozen:
                self.train_windows[day] = raw
        return raw, align(grouped)


def _fit_risk(torch, risk, windows, train_dates, params, cutoff):
    samples = _risk_batches(torch, windows.source, train_dates, params, cutoff)
    if not samples:
        raise ValueError("MASTER has no settled training exposures")
    samples = [(d, rows.to(windows.device), y.to(windows.device)) for d, rows, y in samples]
    risk.to(windows.device).train()
    optimizer = torch.optim.Adam(risk.parameters(), lr=params["risk_lr"])
    losses = []
    for epoch in range(params["risk_epochs"]):
        total = 0
        for date, keep, target in samples:
            optimizer.zero_grad(set_to_none=True)
            z = risk(*windows.inputs(date, risk, frozen=False))
            loss = _risk_loss(torch, z[keep], target, params)
            loss.backward()
            optimizer.step()
            total += loss.detach()
        losses.append(float(total / len(samples)))
        if not np.isfinite(losses[-1]):
            raise ValueError("nonfinite MASTER risk fit")
        print(f"master risk epoch={epoch + 1} loss={losses[-1]:.6g}", flush=True)
    windows.train_windows.clear()
    return losses


def _risk_features(torch, windows, risk, targets, params):
    history = windows.source
    risk.to(windows.device).eval()
    lookup = {}
    exposure = {}
    states = {}
    with torch.no_grad():
        for day in sorted(targets):
            end = history.positions[day] + 1
            dates = history.dates[end - max(history.length, max(params["risk_windows"])):end]
            for d in dates:
                if d in exposure:
                    continue
                z = risk(*windows.inputs(d, risk, frozen=True)).cpu().numpy()
                exposure[d] = z
                r = history.returns[d]
                keep = np.flatnonzero(np.isfinite(r))
                count = max(1, int(np.ceil(params["risk_top_share"] * len(keep))))
                winners = keep[np.argsort(-r[keep], kind="stable")[:count]]
                lookup[d] = z[winners].mean(axis=0)
            recent = np.stack([lookup[d] for d in dates])
            items = []
            for n in params["risk_windows"]:
                avg = recent[-n:].mean(0)
                amp = np.divide(avg, recent[-1], out=np.zeros_like(avg), where=np.abs(recent[-1]) > 1e-6)
                items.extend((avg, recent[-n:].std(0), amp))
            states[day] = np.concatenate(items)
    return exposure, states


class _Sections:
    """Immutable full-market sequences shared by successive support and query tasks."""

    def __init__(self, torch, bundles, risk, windows, params):
        self.torch = torch
        self.targets = {}
        self.frames, self.sections = {}, {}
        self.label = bundles[0].label_column
        dates = sorted({int(d) for b in bundles for d in b.frame.trade_date.unique()})
        exposure, states = _risk_features(torch, windows, risk, dates, params)
        source = windows.source
        for bundle in bundles:
            for date, frame in bundle.frame.groupby("trade_date", sort=True):
                date = int(date)
                plan = source.prepare_window(date, frame.ts_code)
                stock = source.get_prepared(plan, slice(None))
                risk_series = np.stack([exposure[d][rows] for d, rows in plan], axis=1)
                self.frames[date] = frame[["trade_date", "ts_code"]].copy()
                self.sections[date] = (torch.from_numpy(np.concatenate((stock, risk_series), axis=2)),
                                       torch.from_numpy(source.market[date]), torch.from_numpy(states[date]))
                if self.label in frame:
                    self._label(date, frame[self.label])

    def _label(self, date, values):
        ranked = values.rank(pct=True).to_numpy(np.float32, na_value=np.nan)
        self.targets[date] = self.torch.from_numpy(ranked), int(np.isfinite(ranked).sum())

    def labeled(self, dates, cutoff, schedule, dataset=None):
        schedule.require_settled(dates, cutoff)
        missing = [d for d in dates if d in self.sections and d not in self.targets]
        if missing:
            for d, table in dataset._prefetch_sequence_labels(missing, dataset._read_labels).items():
                if isinstance(table, Exception):
                    raise table
                self._label(d, table.set_index("ts_code")[self.label].reindex(self.frames[d].ts_code))
        return [(self.sections[d], *self.targets[d]) for d in dates if d in self.targets and self.targets[d][1]]


class _MetaLearner:
    """DoubleAdapt with replayable issued parameters and central-difference Hessian-vector products."""

    def __init__(self, torch, model, p, *, online):
        from torch.func import functional_call

        self.call = functional_call
        self.torch, self.params, self.online = torch, p, online
        self.device = _device(torch, p["device"])
        self.model = model.to(self.device).train(not online)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=p["online_lr" if online else "outer_lr"])

    def _loss(self, y_hat, y):
        valid = self.torch.isfinite(y)
        difference = (y_hat - y.nan_to_num()).masked_fill(~valid, 0)
        return ((self.params["gamma"] * (y_hat - 0.5)).sigmoid() * difference.square()).sum()

    def _support(self, master, adapter, x, market, state, y):
        transformed, scale, bias = self.call(self.model.adapter, adapter, (x,))
        target = (y.nan_to_num() * scale + bias).masked_fill(~self.torch.isfinite(y), self.torch.nan)
        score = self.call(self.model.master, master, (transformed, market, state))
        shift = (target - y).nan_to_num()
        return self._loss(score, target), shift.square().sum()

    def issue(self, support):
        torch = self.torch
        def snapshot(value):
            return value.detach().clone().requires_grad_() if self.online else value
        initial = {k: snapshot(v) for k, v in self.model.master.named_parameters()}
        adapter = {k: snapshot(v) for k, v in self.model.adapter.named_parameters()}
        log_step = snapshot(self.model.log_step)
        gradients = [torch.zeros_like(value) for value in initial.values()]
        total = sum(n for _, _, n in support)
        rng = None
        if not self.online and self.params["dropout"]:
            rng = (torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else torch.get_rng_state())
        for section, label, _ in support:
            inputs = [v.to(self.device) for v in (*section, label)]
            loss, _ = self._support(initial, adapter, *inputs)
            grad = torch.autograd.grad(loss / total, tuple(initial.values()))
            for acc, g in zip(gradients, grad):
                acc.add_(g)
        fast = {k: (v.detach() - log_step.detach().exp() * g).requires_grad_()
                for (k, v), g in zip(initial.items(), gradients)}
        return fast, adapter, initial, log_step, rng

    def _predict(self, weights, section):
        x, market, state = (v.to(self.device) for v in section)
        features, scale, bias = self.call(self.model.adapter, weights[1], (x,))
        output = self.call(self.model.master, weights[0], (features, market, state))
        return (output - bias) / scale

    def _backward_support(self, weights, support):
        torch = self.torch
        fast, adapter, initial, log_step, rng = weights
        for key, v in initial.items():
            v.grad = fast[key].grad.clone()
        if not support:
            return
        # Flash attention has no double backward. Differentiate the centered
        # directional loss instead; no stock-by-stock attention matrix is retained.
        norm = sum(v.grad.square().sum() for v in fast.values()).sqrt()
        step = self.params["hvp_radius"] / norm.clamp_min(1e-8)
        plus = {k: v + step * fast[k].grad for k, v in initial.items()}
        minus = {k: v - step * fast[k].grad for k, v in initial.items()}
        total = sum(n for _, _, n in support)
        cuda = self.device.type == "cuda"
        def restore(seed):
            if cuda:
                torch.cuda.set_rng_state(seed, self.device)
            else:
                torch.set_rng_state(seed)
        with torch.random.fork_rng(devices=[self.device] if cuda else [], enabled=rng is not None):
            if rng is not None:
                restore(rng)
            for section, label, _ in support:
                inputs = [v.to(self.device) for v in (*section, label)]
                if rng is not None:
                    seed = torch.cuda.get_rng_state(self.device) if cuda else torch.get_rng_state()
                right, regularizer = self._support(plus, adapter, *inputs)
                if rng is not None:
                    restore(seed)
                left, _ = self._support(minus, adapter, *inputs)
                directional = (right - left) / (2 * step)
                objective = self.params["label_regularization"] * regularizer - log_step.exp() * directional
                (objective / total).backward()

    def update(self, weights, support, query):
        if not query:
            return None
        self.optimizer.zero_grad(set_to_none=True)
        total = sum(n for _, _, n in query)
        error = 0
        for section, label, _ in query:
            loss = self._loss(self._predict(weights, section), label.to(self.device)) / total
            loss.backward()
            error += loss.detach()
        self._backward_support(weights, support)
        if self.online:
            for key, parameter in self.model.master.named_parameters():
                parameter.grad = weights[2][key].grad
            for key, parameter in self.model.adapter.named_parameters():
                parameter.grad = weights[1][key].grad
            self.model.log_step.grad = weights[3].grad
        self.optimizer.step()
        return float(error)

    def score(self, state, section):
        with self.torch.no_grad():
            output = self._predict(state, section).cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError("nonfinite MASTER prediction")
        return output


class MasterDailyModel(TorchAlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True

    @staticmethod
    def make_feature_provider(config):
        return MasterDailyProvider(config)

    def fit_bundle(self, train, valid, context):
        from scipy.stats import rankdata

        torch, nn = _torch_modules()
        p = self.params = dict(context.model_params)
        _set_seed(torch, p["seed"])
        history = train.tensor_source
        p.update(risk_inputs=len(BARS) + len(history.barra), index_width=history.market_width,
                 sequence_length=history.length)
        train_dates, valid_dates = [sorted(int(d) for d in split.frame.trade_date.unique())
                                    for split in (train, valid)]
        if not train_dates or not valid_dates or not train.information_cutoff or not context.label_lookahead_days:
            raise ValueError("MASTER requires train and validation dates with explicit settlement bounds")
        self.risk, self.model = _networks(torch, nn, p)
        windows = _RiskWindows(torch, history, p, _device(torch, p["device"]))
        before_validation = history.dates[history.positions[valid_dates[0]] - 1]
        risk_losses = _fit_risk(torch, self.risk, windows, train_dates, p,
                                min(before_validation, train.information_cutoff))
        sections = _Sections(torch, (train, valid), self.risk, windows, p)
        del windows
        self.risk.cpu()
        calendar = TradingCalendar.load(context.data_root)
        schedule = SettledOnlineCalendar(calendar, context.label_lookahead_days)
        dates = set(train_dates)
        length = p["task_sessions"]
        episodes = []
        for block in schedule.blocks(train_dates[0], train_dates[-1], sessions=length, sampled_dates=dates):
            support = sections.labeled(block.support, block.cutoff, schedule)
            query = sections.labeled([d for d in block.query if d in dates], train.information_cutoff, schedule)
            if support and query:
                episodes.append((support, query))
        if not episodes:
            raise ValueError("MASTER requires at least one label-settled support/query task")
        validation = list(schedule.blocks(valid_dates[0], valid_dates[-1], sessions=length,
                                          sampled_dates=dates.union(valid_dates)))
        learner = _MetaLearner(torch, self.model, p, online=False)
        best, stale, state = -np.inf, 0, None
        diagnostics = _diagnostics(context)
        self.loss_history = []
        for epoch in range(1, p["epochs"] + 1):
            loss = np.mean([learner.update(learner.issue(s), s, q) for s, q in episodes])
            online = _MetaLearner(torch, deepcopy(self.model), p, online=True)
            correlations = []
            for date, scores in replay_online(validation, schedule, sections, online, valid_dates):
                target = sections.targets[date][0].numpy()
                keep = np.isfinite(target)
                if keep.sum() > 1 and np.ptp(scores[keep]) and np.ptp(target[keep]):
                    correlations.append(np.corrcoef(rankdata(scores[keep]), target[keep])[0, 1])
            del online
            metric = float(np.mean(correlations)) if correlations else np.nan
            if not np.isfinite([metric, loss]).all():
                raise ValueError(f"nonfinite MASTER objective at epoch {epoch}")
            improved = metric > best
            if improved:
                best, best_epoch, state, stale = metric, epoch, _cpu_state_dict(self.model), 0
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                                          train_weighted_mse=float(loss), valid_rank_ic=metric,
                                          is_best=improved, stale_epochs=stale))
            if diagnostics["enabled"] and diagnostics["print_epoch"]:
                print(f"master epoch={epoch} weighted_mse={loss:.6g} valid_rank_ic={metric:.6g} "
                      f"patience={stale}/{p['patience']}", flush=True)
            if p["patience"] > 0 and stale >= p["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.cpu().eval()
        self.model_info = dict(best_epoch=best_epoch, best_valid_rank_ic=best, risk_losses=risk_losses,
                               offline_tasks=len(episodes), epochs_run=len(self.loss_history))

    @classmethod
    def prepare_prediction(cls, config, calendar, dates):
        torch, _ = _torch_modules()
        schedule = SettledOnlineCalendar(calendar, _label_horizon(config))
        by_date = {}
        for window in build_windows(config, calendar):
            targets = set(dates).intersection(window.predict_dates)
            if not targets:
                continue
            # Replay from activation even when only part of a year was requested.
            with closing(DatasetBuilder(config, calendar=calendar)) as dataset:
                path = window_artifact_path(config.model.artifact_dir, window.window_id)
                validate_manifest(path, config, window, dataset)
                model = cls.load(path)
                p = model.params
                start, end = window.activation_date, max(targets)
                left, _ = schedule.support_bounds(start, p["task_sessions"])
                sampled = {schedule.dates[i] for i in range(left, schedule.positions[end] + 1)
                           if (i - schedule.positions[start]) % p["sample_stride"] == 0}
                blocks = list(schedule.blocks(start, end, sessions=p["task_sessions"], sampled_dates=sampled))
                needed = targets.union(*(b.support for b in blocks),
                                       *(old.query for b in blocks for old in b.feedback))
                with closing(dataset.load(sorted(needed), False)) as bundle:
                    windows = _RiskWindows(torch, bundle.tensor_source, p, _device(torch, p["device"]))
                    sections = _Sections(torch, (bundle,), model.risk, windows, p)
                    del windows
                    online = _MetaLearner(torch, model.model, p, online=True)
                    for d, score in replay_online(blocks, schedule, sections, online, targets, dataset=dataset):
                        by_date[d] = sections.frames[d].assign(score=score)
                    del model, sections, online

        def select(subset):
            result = [by_date[d] for d in subset if d in by_date]
            return pd.concat(result, ignore_index=True) if result else pd.DataFrame(columns=["trade_date", "ts_code", "score"])
        return select

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(params=self.params, risk=_cpu_state_dict(self.risk),
                                    master=_cpu_state_dict(self.model)), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        instance = cls()
        instance.params = saved["params"]
        instance.risk, instance.model = _networks(torch, nn, instance.params)
        instance.risk.load_state_dict(saved["risk"])
        instance.model.load_state_dict(saved["master"])
        instance.risk.eval()
        instance.model.eval()
        return instance
