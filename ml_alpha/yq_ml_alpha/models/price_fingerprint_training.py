"""Shared training and prediction plumbing for minute-encoder models."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.price_fingerprint import DAILY_WINDOW, MINUTES, FingerprintProvider
from yq_ml_alpha.models.torch_support import TorchAlphaModel, _cpu_state_dict, _device, _set_seed, _torch_modules
from yq_ml_alpha.models.training_losses import unit_centered
from yq_ml_alpha.output import artifact_io


def fingerprint_encoder(torch, nn, params, input_size, *, cls_token):
    """Fixed feature projection and common causal minute Transformer."""
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            width = params["encoder_width"]
            matrix = torch.randn(width, input_size, generator=torch.Generator().manual_seed(params["seed"]))
            self.register_buffer("projection", torch.linalg.qr(matrix).Q.T.contiguous())
            self.scale = nn.Parameter(torch.ones(input_size)) if cls_token else None
            length = MINUTES + 1 + int(cls_token)
            position = torch.arange(length, dtype=torch.float32)[:, None]
            phase = position * torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
            self.register_buffer("positions", torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1))
            self.position_change = nn.Parameter(torch.zeros(length, width)) if cls_token else None
            self.start = nn.Parameter(torch.zeros(1, 1, width))
            self.summary = nn.Parameter(torch.zeros(1, 1, width)) if cls_token else None
            layer = nn.TransformerEncoderLayer(
                width, params["attention_heads"], params["encoder_ffn"], params["encoder_dropout"],
                activation="gelu", batch_first=True,
            )
            self.layers = nn.TransformerEncoder(layer, params["encoder_layers"], enable_nested_tensor=False)
            self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).triu(1), persistent=False)
            self.register_buffer("slots", torch.arange(MINUTES), persistent=False)

        def forward(self, values, observed, *, causal=True):
            x = (values if self.scale is None else values * self.scale) @ self.projection
            batch = len(x)
            tokens = [self.start.expand(batch, -1, -1), x]
            valid = torch.ones((batch, 1), dtype=torch.bool, device=x.device)
            padding = [valid, observed]
            if self.summary is not None:
                tokens.append(self.summary.expand(batch, -1, -1))
                padding.append(valid)
            positions = self.positions if self.position_change is None else self.positions + self.position_change
            x = self.layers(
                torch.cat(tokens, dim=1) + positions,
                mask=self.causal if causal else None,
                src_key_padding_mask=~torch.cat(padding, dim=1),
                is_causal=causal,
            )
            if self.summary is None:
                last = torch.where(observed, self.slots, 0).amax(dim=1) + 1
                day = x[torch.arange(batch, device=x.device), last]
            else:
                day = x[:, -1]
            return x[:, 1:MINUTES + 1], day

    return Encoder()


def _autocast(torch, device, precision):
    if precision == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _to_device(torch, values, device):
    return torch.from_numpy(values).to(device)


def _training_dates(frame, fraction):
    dates = sorted(map(int, frame.trade_date.unique()))
    count = max(1, math.ceil(fraction * len(dates)))
    if len(dates) <= count:
        raise ValueError("GSZQ encoder pretraining requires separate fitting and validation dates")
    return dates[:-count], dates[-count:]


def _encode_day(torch, encoder, block, device, size, precision):
    values = block.array()
    rows = np.empty((len(values), encoder.projection.shape[1]), dtype=np.float32)
    with torch.no_grad(), _autocast(torch, device, precision):
        for begin in range(0, len(values), size):
            batch = slice(begin, begin + size)
            _, scores = encoder(_to_device(torch, values[batch], device),
                                _to_device(torch, block.observed[batch], device))
            rows[batch] = scores.float().cpu().numpy()
    return block.symbols, rows


def _section(source, encoded, trade_date, rows):
    days = source.window_dates(trade_date)
    symbols = pd.Index(rows.ts_code)
    locations = [encoded[date][0].get_indexer(symbols) for date in days]
    keep = np.logical_and.reduce([positions >= 0 for positions in locations])
    if not keep.any():
        return rows.iloc[:0], None
    kept = symbols[keep]
    daily = source.align_days(days, kept)
    width = encoded[days[0]][1].shape[1]
    x = np.empty((len(kept), DAILY_WINDOW, width + 6), dtype=np.float32)
    for step, (date, positions) in enumerate(zip(days, locations)):
        x[:, step, :width] = encoded[date][1][positions[keep]]
    x[:, :, width:width + 4] = np.log(daily[:, :, :4] / daily[:, -1:, :4])
    activity = daily[:, :, 4:]
    average = activity.mean(axis=1, keepdims=True)
    x[:, :, width + 4:] = np.divide(activity, average, out=np.zeros_like(activity), where=average > 0)
    return rows.iloc[np.flatnonzero(keep)], x


def _sections(source, encoded, frame, label=None):
    for date, rows in frame.groupby("trade_date", sort=True):
        if label is not None:
            rows = rows.loc[np.isfinite(rows[label])]
        kept, x = _section(source, encoded, int(date), rows) if not rows.empty else (rows, None)
        if x is None:
            continue
        if label is None:
            yield kept.index, x, None
        elif len(kept) >= 2 and kept[label].nunique() > 1:
            rank = kept[label].rank(method="average").to_numpy(dtype=np.float32)
            rank = (rank - rank.mean()) / rank.std()
            yield int(date), x, rank


def _exact_rank_loss(torch, score, labels):
    from scipy.stats import rankdata

    rank = torch.as_tensor(rankdata(score.detach().cpu().numpy()), dtype=labels.dtype, device=labels.device)
    return 1.0 - (unit_centered(rank) * unit_centered(labels)).sum()


class FingerprintAlphaModel(TorchAlphaModel):
    """Reuse data and annual stage lifecycle across independent model definitions."""
    prediction_replay_safe = True
    prediction_inputs_readonly = True
    training_requires_previous_window = True
    behavior = False

    def _encoder_precision(self):
        precision = self.params.get("encoder_precision", "auto")
        if precision not in ("auto", "float32"):
            raise ValueError(f"Unsupported GSZQ encoder precision: {precision}")
        return precision

    @classmethod
    def make_feature_provider(cls, config):
        return FingerprintProvider(config, cls.behavior)

    def _log(self, context, **row):
        self.loss_history.append({"window_id": context.artifact_dir.name, **row})
        if context.diagnostics.get("enabled") and context.diagnostics.get("print_epoch"):
            values = " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                              for key, value in row.items())
            print(f"window={context.artifact_dir.name} {values}", flush=True)

    def _previous_encoder(self, source, context):
        year = int(context.artifact_dir.name.removeprefix("annual_"))
        if year == source.config.dates.predict[0] // 10000:
            return None
        path = context.artifact_dir.parent / f"annual_{year - 1}" / "model.pkl"
        item = artifact_io.torch_load(path, map_location="cpu")
        return item["encoder"]

    def _fit_encoder(self, torch, nn, device, blocks, fit_dates, valid_dates, previous, context):
        params = self.params
        precision = self._encoder_precision()
        task = self.build_pretraining(torch, nn).to(device)
        self.prepare_pretraining(task, blocks, fit_dates)
        teacher = None
        if previous is not None:
            task.encoder.load_state_dict(previous)
            teacher = self.prepare_encoder_update(torch, nn, task.encoder, previous, device)
        optimizer = torch.optim.Adam((p for p in task.parameters() if p.requires_grad), lr=params["encoder_lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
        rng = np.random.default_rng(params["seed"])
        device_rng = torch.Generator(device=device)
        def pass_dates(dates, training):
            task.train(training)
            totals = torch.zeros(len(dates), device=device)
            count = 0
            for index, date in enumerate(dates):
                block = blocks[date]
                values = block.array()
                order = rng.permutation(len(values)) if training else np.arange(len(values))
                for start in range(0, len(order), params["encoder_batch_size"]):
                    batch = order[start:start + params["encoder_batch_size"]]
                    if len(batch) < 2:
                        continue
                    x = _to_device(torch, values[batch], device)
                    valid = _to_device(torch, block.observed[batch], device)
                    targets = tuple(_to_device(torch, target[batch], device) for target in block.targets)
                    if not targets and self.behavior:
                        raise ValueError(f"missing behavior pretraining targets for {date}")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training), _autocast(torch, device, precision):
                        loss, embedding = task(x, valid, targets, device_rng)
                        if training and teacher is not None:
                            with torch.no_grad():
                                _, reference = teacher(x, valid)
                            loss = loss + self.encoder_distillation(torch, embedding, reference)
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(task.parameters(), params["encoder_grad_clip"])
                        optimizer.step()
                    totals[index] += loss.detach() * len(batch)
                    count += len(batch)
            daily = totals.cpu().numpy()
            phase = "train" if training else "validation"
            bad = np.flatnonzero(~np.isfinite(daily))
            if len(bad):
                date = dates[bad[0]]
                raise ValueError(f"Nonfinite GSZQ encoder loss: {phase=} {epoch=} {date=} {precision=}")
            if not count:
                raise ValueError(f"No GSZQ encoder samples: {phase=} {epoch=}")
            return float(daily.sum(dtype=np.float64)) / count

        best, stale, state = float("inf"), 0, None
        started = perf_counter()
        for epoch in range(1, params["encoder_epochs"] + 1):
            warmup = params["encoder_warmup"]
            if epoch <= warmup:
                ratio = (epoch - 1) / max(1, warmup - 1)
                optimizer.param_groups[0]["lr"] = params["encoder_lr"] * (0.0001 + 0.9999 * ratio)
            device_rng.manual_seed(params["seed"] + epoch)
            loss = pass_dates(rng.permutation(fit_dates), True)
            device_rng.manual_seed(params["seed"])
            val = pass_dates(valid_dates, False)
            if epoch >= warmup:
                scheduler.step(val)
            improved = val < best
            if improved:
                best, stale, state = val, 0, _cpu_state_dict(task.encoder)
            else:
                stale += 1
            self._log(context, stage="encoder", epoch=epoch, train_loss=loss, valid_loss=val,
                      best_loss=best, is_best=improved, stale_epochs=stale, elapsed_seconds=perf_counter() - started)
            if stale >= params["encoder_patience"]:
                break
        task.encoder.load_state_dict(self.final_encoder_state(state, previous))
        return task.encoder.eval().requires_grad_(False)

    def _fit_returns(self, torch, nn, device, fit, valid, context):
        params = self.params
        self.model = self.build_returns(nn).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        rng = np.random.default_rng(params["seed"])
        best, state, stale = float("inf"), None, 0
        started = perf_counter()
        for epoch in range(1, params["epochs"] + 1):
            warmup = params["return_warmup"]
            if epoch <= warmup:
                ratio = (epoch - 1) / max(1, warmup - 1)
                optimizer.param_groups[0]["lr"] = params["lr"] * (0.01 + 0.99 * ratio)
            self.model.train()
            total = torch.zeros((), device=device)
            for idx in rng.permutation(len(fit)):
                _, x, y = fit[idx]
                x, y = _to_device(torch, x, device), _to_device(torch, y, device)
                optimizer.zero_grad(set_to_none=True)
                loss = self.return_loss(torch, x, y)
                loss.backward()
                optimizer.step()
                total += loss.detach()
            self.model.eval()
            with torch.no_grad():
                val = np.mean([float(_exact_rank_loss(torch, self._score(torch, _to_device(torch, x, device)),
                                                     _to_device(torch, y, device)).cpu()) for _, x, y in valid])
            if not math.isfinite(val):
                raise ValueError("GSZQ downstream validation RankIC is nonfinite")
            improved = val < best
            if improved:
                best, stale, state = val, 0, _cpu_state_dict(self.model)
            else:
                stale += 1
            self._log(context, stage="returns", epoch=epoch, train_loss=float(total.cpu()) / len(fit),
                      valid_loss=float(val), valid_rankic=1.0 - val, best_loss=best, is_best=improved,
                      stale_epochs=stale, elapsed_seconds=perf_counter() - started)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu")

    def _score(self, torch, x):
        return torch.cat([self.model(batch) for batch in x.split(self.params["batch_size"])])

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = context.model_params.copy()
        _set_seed(torch, self.params["seed"])
        device = _device(torch, self.params["device"])
        self.loss_history = []
        source = train.tensor_source
        fit_dates, encoder_valid = _training_dates(train.frame, self.params["encoder_valid_fraction"])
        pretrain_dates = fit_dates + encoder_valid
        target = sorted(set(train.frame.trade_date) | set(valid.frame.trade_date))
        required = sorted({d for date in target for d in source.window_dates(int(date))})
        previous = self._previous_encoder(source, context)
        # Hold sessions outside the encoder-only split in compact RAM until
        # the encoder has been selected.
        blocks = dict(source.minute_blocks(required, pretrain_dates, pack=True))
        encoder = self._fit_encoder(torch, nn, device, blocks, fit_dates, encoder_valid, previous, context)
        self.encoders = {"fingerprint": encoder}
        started = perf_counter()
        precision = self._encoder_precision()
        batch_size = self.params["encoder_batch_size"]
        encoded = {date: _encode_day(torch, encoder, blocks.pop(date), device, batch_size, precision) for date in required}
        encoder.to("cpu")
        fit = list(_sections(source, encoded, train.frame, context.label_column))
        valid_sections = list(_sections(source, encoded, valid.frame, context.label_column))
        del encoded
        if not fit or not valid_sections:
            raise ValueError("GSZQ downstream training requires usable training and validation sections")
        print(f"gszq prepared sections train={len(fit)} valid={len(valid_sections)} "
              f"fingerprint_s={perf_counter()-started:.1f}", flush=True)
        self._fit_returns(torch, nn, device, fit, valid_sections, context)
        self.model_info = {"window_id": context.artifact_dir.name, "model_class": type(self).__name__,
                           "train_rows": sum(len(x) for _, x, _ in fit),
                           "valid_rows": sum(len(x) for _, x, _ in valid_sections),
                           "training_requires_previous_window": True}

    @contextmanager
    def prediction_session(self):
        self._encoded = {}
        self._minute_history = None
        try:
            with super().prediction_session():
                yield self
        finally:
            del self._encoded, self._minute_history

    def predict_bundle(self, bundle, context):
        if not getattr(self, "_prediction_active", False):
            with self.prediction_session():
                return self.predict_bundle(bundle, context)
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        source = bundle.tensor_source
        self.model.to(device).eval()
        encoder = self.encoders["fingerprint"].to(device).eval()
        target = sorted(map(int, bundle.frame.trade_date.unique()))
        required = {day for date in target for day in source.window_dates(date)}
        need = required.difference(self._encoded)
        if self._minute_history is None or (need and self._minute_history.through is not None
                                            and min(need) <= self._minute_history.through):
            self._minute_history = source.activity_history()
        precision = self._encoder_precision()
        batch_size = self.params["encoder_batch_size"]
        for date, block in source.minute_blocks(need, history=self._minute_history):
            self._encoded[date] = _encode_day(torch, encoder, block, device, batch_size, precision)
        result = pd.Series(np.nan, index=bundle.frame.index, dtype=np.float32)
        with torch.no_grad():
            for rows, values, _ in _sections(source, self._encoded, bundle.frame):
                result.loc[rows] = self._score(torch, _to_device(torch, values, device)).cpu().numpy()
        if target:
            latest = set(source.window_dates(target[-1]))
            self._encoded = {day: self._encoded[day] for day in latest}
        return result

    def save(self, path):
        artifact_io.torch_save(dict(params=self.params, encoder=_cpu_state_dict(self.encoders["fingerprint"]),
                                    returns=_cpu_state_dict(self.model), model_info=self.model_info), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        item = artifact_io.torch_load(path, map_location="cpu")
        alpha = cls()
        alpha.params, alpha.model_info = item["params"], item["model_info"]
        encoder = alpha.build_encoder(torch, nn)
        encoder.load_state_dict(item["encoder"])
        alpha.encoders = {"fingerprint": encoder.eval().requires_grad_(False)}
        alpha.model = alpha.build_returns(nn).eval()
        alpha.model.load_state_dict(item["returns"])
        return alpha
