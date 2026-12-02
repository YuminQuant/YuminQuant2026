"""Money-flow and fundamental ASTGNNs, an XGBoost teacher, and an industry GAT student."""
from __future__ import annotations

from bisect import bisect_left
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.ai_hi_style import read_citic_membership
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.fundamental_lfq import FundamentalLfqProvider
from yq_ml_alpha.features.moneyflow import MoneyFlowHistory
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.models.xgb_training import make_matrix
from yq_ml_alpha.output import artifact_io


class _Inputs(MoneyFlowHistory):
    def __init__(self, config):
        params = config.model.params
        super().__init__(config.features.root, params["sequence_length"])
        lfq_config = replace(
            config,
            features=replace(config.features, root=config.data_root / config.features.params["lfq_root"]),
            model=replace(config.model, params={"sequence_length": params["lfq_sequence_length"]}),
        )
        self.fundamentals = FundamentalLfqProvider(lfq_config)
        self.lfq = self.fundamentals.sequence
        self.time_major_batch = self.lfq.time_major_batch = True
        self.industry_path = config.data_root / config.features.params["industry_path"]
        self.industry = None
        self._eligible = {}

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.fundamentals.set_calendar_dates(dates)

    @contextmanager
    def prefetch_targets(self, dates):
        active = [date for date in dates if self.window_dates(date)]
        prefetch_lfq = (self.lfq.prefetch_sources(active)
                        if artifact_io.backend(self.lfq.root) is not None and active == sorted(active)
                        else nullcontext())
        with super().prefetch_targets(dates), prefetch_lfq:
            yield

    def eligible(self, date):
        if date not in self._eligible:
            if not self.window_dates(date):
                return pd.Index([], dtype=object)
            symbols = pd.Index(self.symbols(date))
            with closing(self.lfq._days([date])) as days:
                _, current = next(days)
            self._eligible[date] = symbols[symbols.isin(current.index)]
        return self._eligible[date]

    def current_fundamentals(self, date, symbols):
        positions = self.lfq.day(date).index.get_indexer(symbols)
        if (positions < 0).any():
            raise ValueError(f"missing point-in-time fundamentals for an eligible stock on {date}")
        return self.lfq.daily_values(date)[positions]

    def industry_groups(self, date, symbols):
        if self.industry is None:
            self.industry = read_citic_membership(self.industry_path)
        codes = self.industry.indices(symbols, date)
        known = np.flatnonzero(codes >= 0)
        unknown = np.flatnonzero(codes < 0)
        order = known[np.argsort(codes[known], kind="stable")]
        sizes = np.unique(codes[order], return_counts=True)[1].tolist()
        order = np.concatenate((order, unknown))
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        return order, inverse, sizes

    def close(self):
        super().close()
        self.lfq.close()
        self._eligible.clear()


class _Provider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(_Inputs(config))

    def load(self, trade_date):
        symbols = self.sequence.eligible(trade_date)
        return pd.DataFrame({"trade_date": trade_date, "ts_code": symbols})

    def dataset_identity(self):
        return {"moneyflow_columns": self.feature_columns,
                "fundamentals": self.sequence.fundamentals.dataset_identity(),
                "industry": "citic_level_one_as_of_session"}


def _month_after(date, months):
    return int((pd.Timestamp(str(date)) + pd.DateOffset(months=months)).strftime("%Y%m%d"))


def _stages(train_dates, valid_dates, calendar, start, params, lookahead):
    branch_valid = _month_after(start, params["astgnn_months"] - params["astgnn_valid_months"])
    teacher_start = _month_after(start, params["astgnn_months"])
    soft_start = _month_after(start, params["astgnn_months"] + params["teacher_months"])
    if not valid_dates or soft_start >= valid_dates[0]:
        raise ValueError("MoneyFlow LFQ GAT requires a separate student validation period")

    def split(lower, upper):
        return [date for date in train_dates if lower <= date < upper]

    def settled(dates, next_phase):
        limit = bisect_left(calendar, next_phase)
        return [date for date in dates if bisect_left(calendar, date) + lookahead < limit]

    hard = split(teacher_start, soft_start)
    return {
        "branch_train": settled(split(start, branch_valid), branch_valid),
        "branch_valid": settled(split(branch_valid, teacher_start), teacher_start),
        "teacher": settled(hard, soft_start),
        "student_hard": hard,
        "student_soft": split(soft_start, valid_dates[0]),
        "student_valid": valid_dates,
    }


def _params(raw):
    params = dict(raw)
    positive_ints = ("sequence_length", "lfq_sequence_length", "astgnn_months", "astgnn_valid_months",
                     "teacher_months", "base_factors", "hidden_size", "gru_layers", "lstm_layers",
                     "temporal_heads", "graph_heads", "graph_width", "batch_size", "graph_chunk_size",
                     "epochs", "patience")
    if any(type(params[key]) is not int or params[key] < 1 for key in positive_ints):
        raise ValueError("MoneyFlow LFQ GAT sizes, stage lengths and epoch limits must be positive integers")
    if (params["astgnn_valid_months"] >= params["astgnn_months"]
            or params["hidden_size"] % params["temporal_heads"]
            or not 0 <= params["dropout"] < 1 or not 0 <= params["distill_weight"] <= 1):
        raise ValueError("invalid MoneyFlow LFQ GAT split, attention width, dropout or distillation weight")
    for key in ("lr", "grad_clip", "smooth_l1_beta", "eps", "gat_negative_slope"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not np.isfinite(params["component_orthogonal_weight"]) or params["component_orthogonal_weight"] < 0:
        raise ValueError("component_orthogonal_weight must be finite and nonnegative")
    teacher = params["teacher"]
    if any(type(teacher[key]) is not int or teacher[key] < 1 for key in ("n_estimators", "nthread")):
        raise ValueError("XGBoost tree count and thread count must be positive integers")
    return params


def _branch_network(torch, nn, width, params):
    from torch.utils.checkpoint import checkpoint

    class ASTGNN(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = params["hidden_size"]
            layers = params["gru_layers"]
            self.encoder = nn.GRU(width, hidden, layers, batch_first=True,
                                  dropout=params["dropout"] if layers > 1 else 0.0)
            self.graph_key = nn.Linear(hidden, hidden, bias=False)
            self.graph_value = nn.Linear(hidden, hidden, bias=False)
            self.output = nn.Linear(hidden, params["base_factors"])
            self.norm = nn.BatchNorm1d(params["base_factors"])

        def encode(self, host, token):
            return self.encoder(host.to(token.device))[1][-1] + token * 0

        def factors(self, encoded):
            key = self.graph_key(encoded)
            value = self.graph_value(encoded)

            def aggregate(query, keys, values):
                return (query @ keys.T).relu().softmax(dim=1) @ values

            messages = []
            for query in key.split(params["graph_chunk_size"]):
                if self.training and params["gradient_checkpointing"]:
                    message = checkpoint(aggregate, query, key, value, use_reentrant=False)
                else:
                    message = aggregate(query, key, value)
                messages.append(message)
            return self.norm(self.output(value + torch.cat(messages)))

    return ASTGNN()


def _student_network(torch, nn, flow_width, lfq_width, params):
    from torch.utils.checkpoint import checkpoint

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = params["hidden_size"]
            heads, width = params["graph_heads"], params["graph_width"]
            layers = params["lstm_layers"]
            self.lstm = nn.LSTM(flow_width, hidden, layers, batch_first=True,
                                dropout=params["dropout"] if layers > 1 else 0.0)
            self.attention = nn.MultiheadAttention(hidden, params["temporal_heads"],
                                                   dropout=params["dropout"], batch_first=True)
            self.temporal_norm = nn.LayerNorm(hidden)
            self.graph_projection = nn.Linear(hidden + lfq_width, heads * width, bias=False)
            self.attend_source = nn.Parameter(torch.empty(heads, width))
            self.attend_target = nn.Parameter(torch.empty(heads, width))
            nn.init.xavier_uniform_(self.attend_source)
            nn.init.xavier_uniform_(self.attend_target)
            self.score = nn.Sequential(nn.Linear(heads * width, hidden), nn.ReLU(),
                                       nn.Dropout(params["dropout"]), nn.Linear(hidden, 1))

        def encode(self, flow):
            sequence, _ = self.lstm(flow)
            last = sequence[:, -1:]
            attended, _ = self.attention(last, sequence, sequence, need_weights=False)
            return self.temporal_norm((last + attended).squeeze(1))

        def forward(self, flow, fundamentals, groups):
            order, inverse, sizes = groups
            device = self.attend_source.device
            encoded = torch.cat([self.encode(block.to(device)) for block in flow.split(params["batch_size"])])
            joined = torch.cat((encoded, fundamentals.to(device)), dim=1)
            known = sum(sizes)
            nodes = self.graph_projection(joined.index_select(0, order.to(device)))
            nodes = nodes.view(len(nodes), params["graph_heads"], params["graph_width"])
            source = (nodes * self.attend_source).sum(-1).T
            target = (nodes * self.attend_target).sum(-1).T

            def aggregate(query, keys, values):
                logits = torch.nn.functional.leaky_relu(
                    query.unsqueeze(-1) + keys.unsqueeze(-2), params["gat_negative_slope"])
                return (logits.softmax(-1) @ values).transpose(0, 1)

            messages = []
            start = 0
            for size in sizes:
                stop = start + size
                keys, values = target[:, start:stop], nodes[start:stop].transpose(0, 1)
                for query in source[:, start:stop].split(params["graph_chunk_size"], dim=1):
                    if self.training and params["gradient_checkpointing"]:
                        message = checkpoint(aggregate, query, keys, values, use_reentrant=False)
                    else:
                        message = aggregate(query, keys, values)
                    messages.append(message)
                start = stop
            # Each stock with no known industry has only its self-loop.
            messages.append(nodes[known:])
            merged = torch.cat(messages).flatten(1).index_select(0, inverse.to(device))
            return self.score(torch.nn.functional.elu(merged)).squeeze(-1)

    return Student()


@dataclass
class _Section:
    date: int
    tensor: object
    observed: object
    target: object
    fundamentals: object = None
    groups: tuple | None = None
    soft_rows: object = None
    soft: object = None


def _target(torch, values, eps):
    rows = np.flatnonzero(np.isfinite(values))
    if len(rows) < 2:
        return None
    selected = values[rows].astype(np.float64)
    scale = selected.std()
    if scale <= eps:
        return None
    standardized = (selected - selected.mean()) / scale
    return torch.from_numpy(rows), torch.from_numpy(standardized.astype(np.float32))


def _branch_forward(torch, model, section, source, params, device):
    from torch.utils.checkpoint import checkpoint

    if source is None:
        blocks = section.tensor.split(params["batch_size"])
    else:
        count = len(section.tensor[0][1])
        blocks = (torch.from_numpy(block) for block in source.window_batches(
            section.tensor, count, params["batch_size"]))
    token = torch.zeros((), device=device, requires_grad=model.training)
    hidden = []
    for block in blocks:
        if model.training and params["gradient_checkpointing"]:
            hidden.append(checkpoint(model.encode, block, token, use_reentrant=True))
        else:
            hidden.append(model.encode(block, token))
    return model.factors(torch.cat(hidden))


class MoneyflowLfqGatAlphaModel(DailySequenceAlphaModel):
    """Fit both ASTGNNs, a GPU XGBoost teacher, and the final student in one window."""

    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "moneyflow_lfq_gat" or config.label.id != "future_vwap_return_10d":
            raise ValueError("MoneyFlow LFQ GAT requires moneyflow_lfq_gat features and the 10-day VWAP label")
        return _Provider(config)

    @staticmethod
    def adjust_training_window(config, calendar, window):
        from yq_ml_alpha.pipelines.runtime import _label_horizon

        horizon = _label_horizon(config)
        if horizon != 11:
            raise ValueError("MoneyFlow LFQ GAT requires the 11-session VWAP maturity boundary")
        phases = _stages(window.train_dates, window.valid_dates, calendar.dates,
                         window.training_start_date, config.model.params, horizon)
        if any(not dates for dates in phases.values()):
            raise ValueError(f"{window.window_id}: empty MoneyFlow LFQ GAT stage")
        # Do not load labels in the gap between branch training and the teacher.
        dates = sorted({date for key, dates in phases.items() if key != "student_valid" for date in dates})
        return replace(window, train_dates=dates)

    def _branch_sections(self, torch, source, dates, frames, label, *, lfq):
        history = source.lfq if lfq else source
        sections = []
        dates = [date for date in dates if date in frames and history.window_dates(date)]
        with history.prefetch_targets(dates):
            for date in dates:
                frame = frames[date]
                stocks = pd.Index(frame.ts_code)
                if lfq:
                    frame = frame.loc[stocks.isin(history.symbols(date))]
                    stocks = pd.Index(frame.ts_code)
                target = _target(torch, frame[label].to_numpy(dtype=np.float32, na_value=np.nan), self.params["eps"])
                if target is None:
                    continue
                plan = history.prepare_window(date, stocks)
                values = plan if lfq else torch.from_numpy(history.get_prepared(plan, slice(None)))
                sections.append(_Section(date, values, *target))
        return sections

    def _student_sections(self, torch, source, dates, frames, label, soft_scores):
        sections = []
        for date in dates:
            if date not in frames:
                continue
            frame = frames[date]
            stocks = pd.Index(frame.ts_code)
            target = _target(torch, frame[label].to_numpy(dtype=np.float32, na_value=np.nan), self.params["eps"])
            if target is None:
                continue
            flow, fundamentals, groups = self._student_inputs(torch, source, date, stocks)
            section = _Section(date, flow, *target, fundamentals, groups)
            if date in soft_scores:
                scores = soft_scores[date].reindex(stocks).to_numpy(dtype=np.float32)
                soft = _target(torch, scores, self.params["eps"])
                if soft is not None:
                    section.soft_rows, section.soft = soft
            sections.append(section)
        return sections

    @staticmethod
    def _student_inputs(torch, source, date, stocks):
        order, inverse, sizes = source.industry_groups(date, stocks)
        return (torch.from_numpy(source.get(date, stocks)),
                torch.from_numpy(source.current_fundamentals(date, stocks)),
                (torch.from_numpy(order), torch.from_numpy(inverse), sizes))

    def _fit_network(self, torch, network, train, valid, device, context, stage, loss_fn):
        if not train or not valid:
            raise ValueError(f"MoneyFlow LFQ GAT {stage} has no usable labeled training or validation sections")
        started = perf_counter()
        optimizer = torch.optim.Adam(network.parameters(), lr=self.params["lr"])
        print_epoch = _diagnostics(context)["print_epoch"]
        best, state, best_epoch, stale = np.inf, None, 0, 0

        def run_epoch(sections, training):
            network.train(training)
            total = torch.zeros((), device=device)
            with torch.set_grad_enabled(training):
                for section in sections:
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(section, training)
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(network.parameters(), self.params["grad_clip"],
                                                       error_if_nonfinite=True)
                        optimizer.step()
                    total += loss.detach()
            return float(total / len(sections))

        for epoch in range(1, self.params["epochs"] + 1):
            order = np.random.default_rng(self.params["seed"] + epoch).permutation(len(train))
            train_loss = run_epoch([train[index] for index in order], True)
            valid_loss = run_epoch(valid, False)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f"nonfinite MoneyFlow LFQ GAT loss in {stage} at epoch {epoch}")
            improved = valid_loss < best
            if improved:
                best, state, best_epoch, stale = valid_loss, _cpu_state_dict(network), epoch, 0
            else:
                stale += 1
            elapsed = perf_counter() - started
            self.loss_history.append(dict(window_id=context.artifact_dir.name, stage=stage, epoch=epoch,
                train_loss=train_loss, valid_loss=valid_loss, is_best=improved, stale_epochs=stale,
                elapsed_seconds=elapsed))
            if print_epoch:
                print(f"moneyflow-lfq-gat stage={stage} epoch={epoch} train_loss={train_loss:.6g} "
                      f"valid_mse={valid_loss:.6g} stale={stale}/{self.params['patience']} "
                      f"elapsed_s={elapsed:.1f}", flush=True)
            if stale >= self.params["patience"]:
                break
        network.load_state_dict(state)
        network.eval()
        return {"train_dates": len(train), "valid_dates": len(valid),
                "best_epoch": best_epoch, "best_valid_mse": best}

    def _fit_branch(self, torch, nn, source, frames, stages, device, context, *, lfq):
        history = source.lfq if lfq else source
        model = _branch_network(torch, nn, len(history.columns), self.params).to(device)
        train, valid = (self._branch_sections(torch, source, stages[key], frames, context.label_column, lfq=lfq)
                        for key in ("branch_train", "branch_valid"))

        def loss(section, training):
            factors = _branch_forward(torch, model, section, history if lfq else None, self.params, device)
            scores = factors.mean(dim=1).index_select(0, section.observed.to(device))
            mse = torch.nn.functional.mse_loss(scores, section.target.to(device))
            if training:
                unit = torch.nn.functional.normalize(factors - factors.mean(0), dim=0, eps=self.params["eps"])
                corr = unit.T @ unit
                off_diagonal = corr - torch.diag_embed(corr.diagonal())
                mse = mse + self.params["component_orthogonal_weight"] * off_diagonal.square().mean()
            return mse

        stage = "astgnn_lfq" if lfq else "astgnn_moneyflow"
        info = self._fit_network(torch, model, train, valid, device, context, stage, loss)
        return model, info

    def _teacher_features(self, torch, source, dates, frames, branches, device):
        dates = [date for date in dates if date in frames and source.lfq.window_dates(date)]
        with torch.no_grad(), source.lfq.prefetch_targets(dates):
            for date in dates:
                frame = frames[date]
                frame = frame.loc[frame.ts_code.isin(source.lfq.symbols(date))]
                if frame.empty:
                    continue
                stocks = pd.Index(frame.ts_code)
                flow = torch.from_numpy(source.get(date, stocks))
                lfq = source.lfq.prepare_window(date, stocks)
                first = _branch_forward(torch, branches[0], _Section(date, flow, None, None),
                                        None, self.params, device)
                second = _branch_forward(torch, branches[1], _Section(date, lfq, None, None),
                                         source.lfq, self.params, device)
                yield date, frame, torch.cat((first, second), dim=1).cpu().numpy()

    def _soft_scores(self, torch, xgb, source, frames, stages, branches, device, label):
        xgb_params = dict(self.params["teacher"])
        rounds = xgb_params.pop("n_estimators")
        threads = xgb_params["nthread"]
        features, labels = [], []
        teacher_dates = 0
        for _, frame, values in self._teacher_features(torch, source, stages["teacher"], frames, branches, device):
            target = frame[label].to_numpy(dtype=np.float32, na_value=np.nan)
            observed = np.isfinite(target)
            if observed.any():
                features.append(values[observed])
                labels.append(target[observed])
                teacher_dates += 1
        if not features:
            raise ValueError("MoneyFlow LFQ GAT XGBoost teacher has no usable labeled sections")
        n_rows = sum(map(len, labels))
        matrix = make_matrix(xgb, np.concatenate(features), np.concatenate(labels), n_jobs=threads)
        features.clear()
        labels.clear()
        teacher = xgb.train(xgb_params, matrix, num_boost_round=rounds)
        del matrix
        if xgb_params["device"].startswith("cuda"):
            effective_device = json.loads(teacher.save_config())["learner"]["generic_param"]["device"]
            if not effective_device.startswith("cuda"):
                raise RuntimeError(f"MoneyFlow LFQ GAT teacher fell back to {effective_device}")
        soft_index = []
        with closing(self._teacher_features(torch, source, stages["student_soft"], frames, branches, device)) as batches:
            for date, frame, values in batches:
                features.append(values)
                soft_index.append((date, pd.Index(frame.ts_code)))
        if not features:
            raise ValueError("MoneyFlow LFQ GAT teacher produced no forward soft labels")
        scores = teacher.predict(make_matrix(xgb, np.concatenate(features), n_jobs=threads))
        boundaries = np.cumsum([len(stocks) for _, stocks in soft_index[:-1]])
        soft_scores = {
            date: pd.Series(values, index=stocks)
            for (date, stocks), values in zip(soft_index, np.split(scores, boundaries))
        }
        return soft_scores, {"dates": teacher_dates, "rows": n_rows, "trees": rounds,
                             "soft_dates": len(soft_scores)}

    def fit_bundle(self, train, valid, context):
        import xgboost as xgb

        torch, nn = _torch_modules()
        self.params = params = _params(context.model_params)
        if params["teacher"]["device"].startswith("cuda"):
            if not torch.cuda.is_available() or not xgb.build_info().get("USE_CUDA"):
                raise RuntimeError("MoneyFlow LFQ GAT requires a visible GPU and CUDA-enabled XGBoost")
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source = self._source(train)
        if (context.model_search or train.training_start_date is None
                or source is not self._source(valid)):
            raise ValueError("MoneyFlow LFQ GAT requires a fixed chronological calendar window")
        frame_by_date = {int(date): frame for date, frame in train.frame.groupby("trade_date", sort=True)}
        valid_by_date = {int(date): frame for date, frame in valid.frame.groupby("trade_date", sort=True)}
        stages = _stages(list(frame_by_date), list(valid_by_date), source.dates, train.training_start_date,
                         params, 11)
        self.loss_history = []
        self.model_info = {
            "window_id": context.artifact_dir.name,
            "stages": {key: {"first": dates[0], "last": dates[-1], "dates": len(dates)}
                       for key, dates in stages.items() if dates},
        }
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        branches = []
        for name, lfq in (("astgnn_moneyflow", False), ("astgnn_lfq", True)):
            branch, info = self._fit_branch(torch, nn, source, frame_by_date, stages, device, context, lfq=lfq)
            branches.append(branch)
            self.model_info[name] = info
        soft, self.model_info["teacher"] = self._soft_scores(
            torch, xgb, source, frame_by_date, stages, branches, device, context.label_column)
        del branches, branch

        training = self._student_sections(torch, source, stages["student_hard"] + stages["student_soft"],
                                          frame_by_date, context.label_column, soft)
        validation = self._student_sections(torch, source, stages["student_valid"],
                                            valid_by_date, context.label_column, {})
        self.model_info["student_soft_dates"] = sum(section.soft is not None for section in training)
        if not self.model_info["student_soft_dates"]:
            raise ValueError("MoneyFlow LFQ GAT has no usable soft labels for student training")
        self.params["lfq_width"] = len(source.lfq.columns)
        self.model = _student_network(torch, nn, self.input_dim, params["lfq_width"], params).to(device)

        def loss(section, training):
            prediction = self.model(section.tensor, section.fundamentals, section.groups)
            hard = torch.nn.functional.mse_loss(prediction.index_select(0, section.observed.to(device)),
                                                section.target.to(device))
            if not training or section.soft is None:
                return hard
            soft_loss = torch.nn.functional.smooth_l1_loss(
                prediction.index_select(0, section.soft_rows.to(device)), section.soft.to(device),
                beta=params["smooth_l1_beta"])
            weight = params["distill_weight"]
            return (1 - weight) * hard + weight * soft_loss

        self.model_info["student"] = self._fit_network(
            torch, self.model, training, validation, device, context, "student", loss)
        self.model.to("cpu").eval()

    def _scores(self, torch, bundle, date, frame, device, *, training):
        return self.model(*self._student_inputs(torch, self._source(bundle), int(date), pd.Index(frame.ts_code)))

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="moneyflow_lfq_gat", version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "moneyflow_lfq_gat" or saved.get("version") != 1:
            raise ValueError("unsupported MoneyFlow LFQ GAT checkpoint")
        model = cls()
        model.params = saved["params"]
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.model = _student_network(torch, nn, model.input_dim, model.params["lfq_width"], model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
