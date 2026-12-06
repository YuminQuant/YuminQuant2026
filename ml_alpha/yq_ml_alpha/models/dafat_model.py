"""Dynamic positional encoding, multiscale fusion, and sparse temporal attention."""
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.data.training_sections import labeled_sections, materialize_sections
from yq_ml_alpha.features.dafat_daily import COLUMNS, DafatDailyProvider
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    dimensions = ("sequence_length", "week_sessions", "quarters", "width", "heads", "layers",
                  "market_width", "feedforward", "local_radius", "batch_size", "epochs", "patience")
    if any(type(params[key]) is not int or params[key] <= 0 for key in dimensions):
        raise ValueError("DAFAT model dimensions and training counts must be positive integers")
    if (params["width"] % params["heads"] or params["sequence_length"] % params["week_sessions"]
            or params["local_radius"] >= params["sequence_length"] or params["quarters"] > 8):
        raise ValueError("invalid DAFAT attention dimensions or temporal scales")
    for key in ("keep_fraction", "volatility_keep_fraction"):
        if not 0 < params[key] <= 1:
            raise ValueError(f"DAFAT {key} must be in (0, 1]")
    for key in ("lr", "eps", "grad_clip", "volatility_threshold"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"DAFAT {key} must be finite and positive")
    if not 0 <= params["dropout"] < 1:
        raise ValueError("DAFAT dropout must be in [0, 1)")
    return params


def _band_plan(params):
    length, radius = params["sequence_length"], params["local_radius"]
    keys = np.arange(length)[:, None] + np.arange(-radius, radius + 1)
    in_window = (keys >= 0) & (keys < length)
    counts = in_window.sum(axis=-1, keepdims=True)
    minimum = np.ceil(counts * params["volatility_keep_fraction"]).astype(np.intp)
    return np.clip(keys, 0, length - 1), in_window, minimum


def _prepared_inputs(source, date, stocks, params, band):
    values, quarterly, calendar, market = source.inputs(date, stocks)
    daily = np.ascontiguousarray(values[:, :, :-1])
    weekly = daily.reshape(len(daily), -1, params["week_sessions"], daily.shape[-1]).mean(axis=2)
    keys, in_window, minimum = band
    volatility = values[:, :, -1][:, keys]
    ranked = np.argsort(-np.where(in_window, volatility, -np.inf), axis=-1, kind="stable")
    cutoff = np.take_along_axis(ranked, np.broadcast_to(minimum - 1, ranked.shape[:-1] + (1,)), axis=-1)
    floor = np.take_along_axis(volatility, cutoff, axis=-1)
    # A fixed fraction of the most volatile local keys remains eligible even in quiet markets.
    eligible = in_window & (volatility >= np.minimum(floor, params["volatility_threshold"]))
    kept = np.ceil(eligible.sum(axis=-1, keepdims=True) * params["keep_fraction"]).astype(np.int32)
    return (daily, weekly, quarterly, eligible, kept), (calendar, market)


def _network(torch, nn, params):
    from torch.nn import functional as F

    width, heads, radius = params["width"], params["heads"], params["local_radius"]
    head_width = width // heads
    scale = head_width ** -0.5

    class MultiscaleFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.convolution = nn.Conv1d(width, width, 3, padding=1)
            self.week = nn.Linear(len(COLUMNS) - 1, width)
            self.quarter = nn.Linear(16, width)
            self.query = nn.Linear(width, width)
            self.daily_kv = nn.Linear(width, width * 2)
            self.week_kv = nn.Linear(width, width * 2)
            self.quarter_kv = nn.Linear(width, width * 2)
            self.gate = nn.Linear(width * 3, 3)
            self.out = nn.Linear(width, width)
            self.norm = nn.LayerNorm(width)

        def split_heads(self, value):
            return value.unflatten(-1, (heads, head_width)).transpose(1, 2)

        def forward(self, hidden, weekly, quarterly):
            daily = F.gelu(self.convolution(hidden.transpose(1, 2)).transpose(1, 2))
            weekly = self.week(weekly)
            observed = quarterly[:, :, 8:].any(-1)
            quarterly = self.quarter(quarterly).masked_fill(~observed[..., None], 0)
            summary = quarterly.sum(1) / observed.sum(1, keepdim=True).clamp_min(1)
            middle = weekly.repeat_interleave(params["week_sessions"], dim=1)
            long = summary[:, None].expand_as(daily)
            gates = self.gate(torch.cat((daily, middle, long), dim=-1))
            gates[:, :, 2] = gates[:, :, 2].masked_fill(~observed.any(1, keepdim=True), -torch.inf)
            gates = gates.softmax(-1)[:, None, :, :]
            q = self.split_heads(self.query(daily)) * scale
            dk, dv = map(self.split_heads, self.daily_kv(daily).chunk(2, dim=-1))
            wk, wv = map(self.split_heads, self.week_kv(weekly).chunk(2, dim=-1))
            qk, qv = map(self.split_heads, self.quarter_kv(quarterly).chunk(2, dim=-1))
            short_logits = (q * dk).sum(-1, keepdim=True) * gates[..., :1]
            middle_logits = (q @ wk.transpose(-1, -2)) * gates[..., 1:2]
            long_logits = (q @ qk.transpose(-1, -2)) * gates[..., 2:]
            long_logits = long_logits.masked_fill(~observed[:, None, None], -torch.inf)
            weights = torch.cat((short_logits, middle_logits, long_logits), dim=-1).softmax(-1)
            short, middle, long = weights.split((1, weekly.shape[1], quarterly.shape[1]), dim=-1)
            fused = short * dv * gates[..., :1] + (middle @ wv) * gates[..., 1:2] + (long @ qv) * gates[..., 2:]
            return self.norm(hidden + self.out(fused.transpose(1, 2).flatten(2)))

    class SparseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(width, 3 * width)
            self.out = nn.Linear(width, width)
            self.dropout = nn.Dropout(params["dropout"])
            self.attention_norm = nn.LayerNorm(width)
            self.ffn_norm = nn.LayerNorm(width)
            self.ffn = nn.Sequential(nn.Linear(width, params["feedforward"]), nn.ReLU(),
                                     self.dropout, nn.Linear(params["feedforward"], width))
            # Align query and key slices for each diagonal of the local attention band.
            length = params["sequence_length"]
            self.offsets = [
                (slice(max(0, -shift), min(length, length - shift)),
                 slice(max(0, shift), min(length, length + shift)),
                 (max(0, -shift), max(0, shift)))
                for shift in range(-radius, radius + 1)
            ]
            self.top = int(np.ceil((2 * radius + 1) * params["keep_fraction"]))

        def forward(self, value, eligible, kept):
            q, k, v = self.qkv(value).unflatten(-1, (3, heads, head_width)).permute(2, 0, 3, 1, 4).unbind()
            scores = torch.stack([
                F.pad((q[:, :, query] * k[:, :, keys]).sum(dim=-1), pad)
                for query, keys, pad in self.offsets
            ], dim=-1) * scale
            scores = scores.masked_fill(~eligible[:, None], -torch.inf)
            top, which = scores.topk(self.top, dim=-1)
            rank = torch.arange(self.top, device=value.device)
            top = top.masked_fill(rank >= kept[:, None], -torch.inf)
            weights = torch.zeros_like(scores).scatter(-1, which, self.dropout(top.softmax(-1)))
            context = sum(
                F.pad(v[:, :, keys] * weights[:, :, query, slot, None], (0, 0, *pad))
                for slot, (query, keys, pad) in enumerate(self.offsets)
            )
            hidden = self.attention_norm(value + self.dropout(self.out(context.transpose(1, 2).flatten(2))))
            return self.ffn_norm(hidden + self.dropout(self.ffn(hidden)))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.daily = nn.Linear(len(COLUMNS) - 1, width)
            self.calendar = nn.Linear(6, width)
            self.market = nn.LSTM(3, params["market_width"], batch_first=True)
            self.market_out = nn.Sequential(nn.Linear(params["market_width"], params["market_width"]), nn.ReLU(),
                                            nn.Linear(params["market_width"], width))
            self.position_gate = nn.Linear(width * 2, 2)
            self.fusion = MultiscaleFusion()
            self.blocks = nn.ModuleList(SparseBlock() for _ in range(params["layers"]))
            self.score = nn.Linear(width, 1)

        def forward(self, daily, weekly, quarterly, eligible, kept, calendar, market):
            calendar = self.calendar(calendar)
            market = self.market_out(self.market(market[None])[0][0])
            weights = self.position_gate(torch.cat((calendar, market), dim=-1)).softmax(-1)
            position = calendar * weights[:, :1] + market * weights[:, 1:]
            hidden = self.fusion(self.daily(daily) + position, weekly, quarterly)
            for block in self.blocks:
                hidden = block(hidden, eligible, kept)
            return self.score(hidden[:, -1]).squeeze(-1)

    return Network()


def _target(frame, label):
    return frame[label].to_numpy(dtype=np.float32, na_value=np.nan)


class DafatAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "dafat_daily":
            raise ValueError("DAFAT requires its daily and quarterly panel")
        return DafatDailyProvider(config)

    def _forward(self, torch, inputs, device):
        by_stock, by_date = inputs
        shared = tuple(torch.from_numpy(value).to(device) for value in by_date)
        batch_size = self.params["batch_size"]
        return torch.cat([
            self.model(*(torch.from_numpy(value[start:start + batch_size]).to(device) for value in by_stock), *shared)
            for start in range(0, len(by_stock[0]), batch_size)
        ])

    def _pass(self, torch, inputs, labels, dates, device, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        total = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for date in dates:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                score = self._forward(torch, inputs[date], device)
                target = torch.from_numpy(labels[date]).to(device)
                loss = full_date_ic_loss(score, target, self.params["eps"])
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params["grad_clip"],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                total += loss.detach()
        result = float(total / len(dates))
        if not np.isfinite(result):
            raise ValueError("DAFAT produced a nonfinite cross-sectional IC loss")
        return result

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(train.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (self.feature_columns != COLUMNS or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min() or context.model_search):
            raise ValueError("DAFAT requires its configured features and chronological train and validation splits")
        self.band = _band_plan(params)
        _set_seed(torch, params["seed"])
        rng = np.random.default_rng(params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, params).to(device)
        self.loss_history = []

        def prepare(bundle):
            source = self._source(bundle)
            sections = labeled_sections(bundle, context.label_column, _target, eps=params["eps"])
            if not sections:
                raise ValueError("DAFAT requires dates with a nonconstant return label in each split")
            source.prepare_financial(max(sections) // 10000)
            rows = ((date, frame.loc[observed, "ts_code"]) for date, (frame, observed, _) in sections.items())
            inputs = materialize_sections(rows, lambda date, stocks: _prepared_inputs(source, date, stocks, params, self.band))
            return inputs, {date: labels for date, (_, _, labels) in sections.items()}

        started = perf_counter()
        train_inputs, train_labels = prepare(train)
        valid_inputs, valid_labels = prepare(valid)
        if _diagnostics(context)["print_epoch"]:
            print(f"dafat prepare train_dates={len(train_inputs)} valid_dates={len(valid_inputs)} "
                  f"elapsed_seconds={perf_counter() - started:.2f}", flush=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        best_loss, best_epoch, state = float("inf"), 0, None
        for epoch in range(1, params["epochs"] + 1):
            started = perf_counter()
            train_loss = self._pass(torch, train_inputs, train_labels, rng.permutation(list(train_inputs)), device, optimizer)
            valid_loss = self._pass(torch, valid_inputs, valid_labels, list(valid_inputs), device)
            if valid_loss < best_loss:
                best_loss, best_epoch, state = valid_loss, epoch, _cpu_state_dict(self.model)
            row = dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=train_loss, valid_loss=valid_loss,
                       train_ic=1 - train_loss, valid_ic=1 - valid_loss, elapsed_seconds=perf_counter() - started)
            self.loss_history.append(row)
            if _diagnostics(context)["print_epoch"]:
                print("dafat " + " ".join(f"{key}={value}" for key, value in row.items()), flush=True)
            if epoch - best_epoch >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, best_epoch=best_epoch,
                               best_valid_ic=1 - best_loss, train_dates=len(train_inputs), valid_dates=len(valid_inputs))

    def _scores(self, torch, bundle, date, frame, device, *, training):
        inputs = _prepared_inputs(self._source(bundle), int(date), frame.ts_code, self.params, self.band)
        return self._forward(torch, inputs, device)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="dafat_daily", version=1, params=self.params,
                                    feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
                                    model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "dafat_daily" or saved.get("version") != 1 or saved["feature_columns"] != COLUMNS:
            raise ValueError("unsupported DAFAT checkpoint")
        instance = cls()
        instance.params = _params(saved["params"])
        instance.band = _band_plan(instance.params)
        instance.feature_columns = saved["feature_columns"]
        instance.input_dim = len(COLUMNS)
        instance.model = _network(torch, nn, instance.params)
        instance.model.load_state_dict(saved["state_dict"])
        instance.model.eval()
        instance.model_info, instance.loss_history = saved["model_info"], saved["loss_history"]
        return instance
