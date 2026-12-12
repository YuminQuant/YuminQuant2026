"""PRIME ranking and an independent out-of-time LightGBM risk guardian."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.features.neutralization import industry_size_residual
from yq_ml_alpha.features.prime_daily import CONTROLS, GROUPS, STOCK, PrimeProvider
from yq_ml_alpha.models.torch_support import (
    TorchAlphaModel, _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules,
)
from yq_ml_alpha.output import artifact_io


def _boundaries(start, params):
    month = pd.Timestamp(str(start)).replace(day=1)
    gate = month + pd.DateOffset(months=params["energy_months"])
    validation = gate - pd.DateOffset(months=params["energy_validation_months"])
    return int(validation.strftime("%Y%m%d")), int(gate.strftime("%Y%m%d"))


def _network(torch, nn, width, params):
    hidden, latent, head = (params[k] for k in ("hidden_size", "latent_size", "head_size"))

    class Encoder(nn.Module):
        def __init__(self, inputs):
            super().__init__()
            self.direction = nn.Parameter(torch.randn(inputs) * 0.1)
            self.importance = nn.Parameter(torch.zeros(inputs))
            self.mlp = nn.Sequential(
                nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, latent),
                nn.Linear(latent, head), nn.GELU(), nn.Linear(head, 1), nn.Softplus(),
            )

        def forward(self, x):
            return self.mlp(x * self.direction.tanh() * self.importance.sigmoid())

    class Prime(nn.Module):
        def __init__(self):
            super().__init__()
            self.widths = [len(group) for group in GROUPS]
            self.encoders = nn.ModuleList(Encoder(n) for n in self.widths)
            self.environment = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                             nn.Linear(hidden, 3), nn.Sigmoid())
            self.register_buffer("center", torch.zeros(width))
            self.register_buffer("scale", torch.ones(width))

        def coefficients(self, states):
            raw = self.environment((states - self.center) / self.scale)
            return torch.cat((0.5 + 1.5 * raw[..., :2], raw[..., 2:]), dim=-1)

        def forward(self, x, coefficients):
            parts = []
            for chunk in x.split(params["batch_size"]):
                parts.append(torch.cat([encoder(v) for encoder, v in
                                        zip(self.encoders, chunk.split(self.widths, dim=1))], dim=1))
            raw = torch.cat(parts)
            # The report specifies location, scale and bounds but not the normalizer.
            z = (raw - raw.mean(0)) / raw.std(0, unbiased=False).clamp_min(1e-6)
            energy = (0.5 + 0.15 * z).clamp(0.1, 0.9)
            bull, bear, heat = energy.unbind(1)
            alpha, beta, gamma = coefficients.unbind(-1)
            score = alpha * bull - beta * bear - params["friction_lambda"] * gamma * heat
            return score, energy

    return Prime()


def _pair_loss(torch, score, target, block):
    # Accumulate the exact all-pairs derivative. Only one tile of the score
    # differences survives at a time, including on dates with >5000 stocks.
    with torch.no_grad():
        total, count = score.new_zeros(()), score.new_zeros((), dtype=torch.long)
        gradient = torch.zeros_like(score)
        for start in range(0, len(score), block):
            rows = slice(start, start + block)
            higher = target[rows, None] > target[None, :]
            diff = score[None, :] - score[rows, None]
            total += torch.nn.functional.softplus(diff).masked_fill_(~higher, 0).sum()
            count += higher.sum()
            if score.requires_grad:
                slopes = diff.sigmoid_().masked_fill_(~higher, 0)
                gradient[rows] -= slopes.sum(1)
                gradient += slopes.sum(0)
    return (total + (score - score.detach()) @ gradient) / count.clamp_min(1)


def _loss(torch, model, features, states, target, index, params):
    # A single date has a single gate. Its variance must be evaluated across
    # dates in the training split, never across repeated rows of one date.
    weights = model.coefficients(states)
    score, energy = model(features, weights[index])
    rank = _pair_loss(torch, score, target, params["batch_size"])
    direction = torch.cat([enc.direction for enc in model.encoders]).abs().neg().exp().mean()
    variance = (params["variance_floor"] - weights[:, :2].var(0, unbiased=False)).relu().sum()
    negative = (-energy).relu().sum(1).mean()
    heat = (energy[:, 2] / energy.sum(1) - params["heat_limit"]).relu().mean()
    return (rank + params["direction_weight"] * direction + params["variance_weight"] * variance
            + params["negative_weight"] * negative + params["heat_weight"] * heat)


def _sections(torch, frame, context, market, device, labeled=True):
    def tensor(values):
        # Pandas copy-on-write can return a read-only NumPy view.
        array = np.require(values.to_numpy(dtype=np.float32), requirements=["C", "W"])
        return torch.as_tensor(array, device=device)

    columns = list(STOCK)
    for day, rows in frame.groupby("trade_date", sort=True).indices.items():
        section = frame.iloc[rows]
        target = tensor(section[context.label_column]) if labeled else None
        yield int(day), rows, tensor(section[columns]), tensor(section.iloc[0][market]), target


def _guardian_inputs(x, score, energy):
    raw = score.cpu().numpy()
    rank = pd.Series(raw).rank(method="average", pct=True).to_numpy(dtype=np.float32)
    return np.column_stack((x.cpu().numpy(), energy.cpu().numpy(), raw, rank))


def _guardian_data(torch, model, dates, params):
    inputs, labels, weights = [], [], []
    with torch.no_grad():
        for _, _, x, state, target in dates:
            score, energy = model(x, model.coefficients(state))
            features = _guardian_inputs(x, score, energy)
            tail = pd.Series(target.cpu().numpy()).rank(pct=True).to_numpy() <= params["tail_fraction"]
            hard = (features[:, -1] > 1 - params["hard_fraction"]) & tail
            inputs.append(features)
            labels.append(tail)
            weights.append(np.where(hard, params["hard_weight"], 1.0).astype(np.float32))
    return np.concatenate(inputs), np.concatenate(labels), np.concatenate(weights)


class PrimeModel(TorchAlphaModel):
    prediction_replay_safe = True

    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "prime_daily":
            raise ValueError("PRIME requires prime_daily features")
        return PrimeProvider(config)

    @staticmethod
    def adjust_training_window(config, calendar, window):
        params = config.model.params
        if (not window.training_start_date or config.label.lookahead_days != 11
                or config.label.id != "future_vwap_return_10d"):
            raise ValueError("PRIME requires rolling training with settled 10-day VWAP labels")
        validation, gate = _boundaries(window.training_start_date, params)
        phases = ([], [], [])
        for date in window.train_dates:
            stage = int(date >= validation) + int(date >= gate)
            if stage < 2:
                end = bisect_left(calendar.dates, date) + config.label.lookahead_days
                if end >= bisect_left(calendar.dates, (validation, gate)[stage]):
                    continue
            phases[stage].append(date)
        if not all(phases) or not window.valid_dates:
            raise ValueError(f"{window.window_id}: empty PRIME stage after label maturity filtering")
        return replace(window, train_dates=sum(phases, []))

    def _fit_energy(self, torch, train, valid, context):
        params, model = self.params, self.model
        states = torch.stack([item[3] for item in train])
        model.center.copy_(states.mean(0))
        model.scale.copy_(states.std(0, unbiased=False).clamp_min(1e-6))
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        best, best_state, stale = np.inf, None, 0
        rng = np.random.default_rng(params["seed"])
        for epoch in range(1, params["epochs"] + 1):
            model.train()
            lr = params["lr"] * min(1., epoch / max(1, params["warmup_epochs"]))
            for group in optimizer.param_groups:
                group["lr"] = lr
            running = states.new_zeros(())
            for i in rng.permutation(len(train)):
                _, _, x, _, target = train[i]
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(torch, model, x, states, target, int(i), params)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                running += loss.detach()
            model.eval()
            with torch.no_grad():
                losses = [_pair_loss(torch, model(x, model.coefficients(state))[0], y, params["batch_size"])
                          for _, _, x, state, y in valid]
                metric = float(torch.stack(losses).mean())
            row = dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=float(running / len(train)),
                       valid_pair_loss=metric, learning_rate=lr)
            self.loss_history.append(row)
            if _diagnostics(context)["print_epoch"]:
                print(f"prime energy {row}", flush=True)
            if metric < best:
                best, best_state, stale = metric, _cpu_state_dict(model), 0
            else:
                stale += 1
                if stale >= params["patience"]:
                    break
        if best_state is None:
            raise ValueError("PRIME has no finite energy validation loss")
        model.load_state_dict(best_state)
        return best

    def fit(self, train_data, valid_data, context):
        import lightgbm as lgb

        torch, nn = _torch_modules()
        p = self.params = dict(context.model_params)
        self.market = list(context.feature_columns[len(STOCK) + len(CONTROLS):])
        _set_seed(torch, p["seed"])
        device = _device(torch, p["device"])
        self.model = _network(torch, nn, len(self.market), p).to(device)
        validation, gate = _boundaries(int(train_data.trade_date.min()), p)
        energy = train_data[train_data.trade_date < gate]
        prepared = list(_sections(torch, energy, context, self.market, device))
        train = [item for item in prepared if item[0] < validation]
        valid = [item for item in prepared if item[0] >= validation]
        best = self._fit_energy(torch, train, valid, context)
        self.model_info = dict(energy_train_dates=len(train), energy_validation_dates=len(valid),
                               best_pair_loss=best, environment=self.market)
        del prepared, train, valid, energy

        # Freeze the selected energy network before generating out-of-time hard negatives.
        def samples(frame):
            sections = _sections(torch, frame, context, self.market, device)
            return _guardian_data(torch, self.model, sections, p)

        x, y, w = samples(train_data[train_data.trade_date >= gate])
        vx, vy, _ = samples(valid_data)
        training = lgb.Dataset(x, label=y.astype(np.int32), weight=w)
        evaluation = lgb.Dataset(vx, label=vy.astype(np.int32), reference=training)
        self.guardian = lgb.train(
            dict(objective="binary", metric="binary_logloss", num_leaves=p["guardian_leaves"],
                 learning_rate=p["guardian_lr"], seed=p["seed"], num_threads=p["guardian_threads"], verbosity=-1),
            training, num_boost_round=p["guardian_trees"], valid_sets=[evaluation], valid_names=["valid"],
            callbacks=[lgb.early_stopping(p["guardian_patience"], verbose=False)],
        )
        self.model_info.update(guardian_samples=len(y), hard_samples=int((w > 1).sum()),
                               guardian_trees=self.guardian.current_iteration(),
                               guardian_logloss=float(self.guardian.best_score["valid"]["binary_logloss"]))
        self.model.cpu()

    def predict(self, data, context):
        torch, _ = _torch_modules()
        if list(context.feature_columns) != [*STOCK, *CONTROLS, *self.market]:
            raise ValueError("PRIME feature or environment version changed; retrain before prediction")
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        output = np.empty(len(data), dtype=np.float32)
        with torch.no_grad():
            for _, rows, x, state, _ in _sections(torch, data, context, self.market, device, labeled=False):
                score, energy = self.model(x, self.model.coefficients(state))
                inputs = _guardian_inputs(x, score, energy)
                risk = self.guardian.predict(inputs, num_threads=self.params["guardian_threads"])
                section = data.iloc[rows]
                signal = industry_size_residual(inputs[:, -2], section.log_mv.to_numpy(),
                                                section.industry.to_numpy(dtype=np.int32))
                # Encode rejection below all admitted stocks while retaining a single continuous score.
                rejected = risk > self.params["risk_threshold"]
                signal[rejected] -= np.ptp(signal) + 1e-6
                output[rows] = signal
        return pd.Series(output, index=data.index)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="prime_daily", params=self.params, market=self.market,
                                    state=_cpu_state_dict(self.model), guardian=self.guardian.model_to_string()), path)

    @classmethod
    def load(cls, path):
        import lightgbm as lgb

        torch, nn = _torch_modules()
        obj = cls()
        checkpoint = artifact_io.torch_load(path, map_location="cpu", weights_only=True)
        if checkpoint["kind"] != "prime_daily":
            raise ValueError("invalid PRIME checkpoint")
        obj.params, obj.market = checkpoint["params"], checkpoint["market"]
        obj.model = _network(torch, nn, len(obj.market), obj.params)
        obj.model.load_state_dict(checkpoint["state"])
        obj.guardian = lgb.Booster(model_str=checkpoint["guardian"])
        return obj
