"""Shared static encoder, differentiable ridge warm start and settled calibration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from yq_ml_alpha.features.online_calibration import CalibrationInputs
from yq_ml_alpha.models.torch_support import (
    TorchAlphaModel, _cpu_state_dict, _device, _diagnostics, _encode_device_batch, _set_seed, _torch_modules,
)
from yq_ml_alpha.output import artifact_io


def network(torch, nn, p, final_head):
    width = p["hidden_size"]

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(23, width)
            angles = torch.arange(p["sequence_length"])[:, None] * torch.exp(
                -math.log(10000) * torch.arange(0, width, 2) / width)
            self.register_buffer("position", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(width, p["heads"], p["feedforward"], p["dropout"], batch_first=True)
                for _ in range(p["layers"])
            ])
            self.static = nn.Parameter(torch.randn(width))
            self.register_buffer("beta", torch.ones(2))
            self.register_buffer("radius", torch.tensor(float("inf")))
            self.log_ridge = nn.Parameter(torch.tensor(math.log(p["initial_ridge"])))
            self.log_tau = nn.Parameter(torch.tensor(math.log(p["initial_decay_days"])))
            self.eta = nn.Parameter(torch.tensor(p["initial_scale"]))
            self.head = final_head(torch, nn, p)

        def forward(self, x):
            h = self.input(x) + self.position
            for layer in self.layers:
                h = layer(h)
            return h[:, -1]

        def score(self, h):
            return h @ nn.functional.normalize(self.static, dim=0)

    return Network()


def residual(x, basis):
    return x - basis @ (basis.T @ x)


def loss_ic(score, target):
    from torch.nn.functional import cosine_similarity
    x = score - score.mean()
    return 1 - cosine_similarity(x, target - target.mean(), dim=0)


class CalibrationEngine:
    def __init__(self, net, params, device):
        self.torch, _ = _torch_modules()
        self.net, self.p, self.device = net.to(device), params, device
        self.eye = self.torch.eye(params["hidden_size"], device=device)
        self.lag = 6  # T+1 to T+6, checked against the feedback schema by CalibrationInputs.

    def tensor(self, values):
        return self.torch.as_tensor(values, device=self.device)

    def encode(self, x, checkpoint=False):
        t = self.torch
        return t.cat([_encode_device_batch(self.net, batch, self.device, checkpointing=checkpoint)
                      for batch in t.from_numpy(x).split(self.p["batch_size"])])

    def information(self, section, features):
        # Projection is differentiable w.r.t. every learned channel. Only the
        # thin, fixed industry/style basis was computed outside the network.
        if not len(section.rows):
            return self.eye * 0, self.eye[0] * 0
        basis = self.tensor(section.support_controls)
        phi = residual(features, basis)
        y = self.tensor(section.feedback[section.rows])
        r = residual(y - self.net.beta[0] * self.net.score(features), basis)
        return phi.T @ phi, phi.T @ r

    def prepare_training(self, data):
        """Group fixed inputs by session, independent of trainable hidden states."""
        self.origin = min(data)
        shape = (len(data), self.p["support_stocks"])
        self.bank = np.zeros((*shape, self.p["sequence_length"], 23), dtype=np.float32)
        width = max(day.support_controls.shape[1] for day in data.values() if len(day.rows))
        controls = np.zeros((*shape, width), dtype=np.float32)
        feedback = np.zeros(shape, dtype=np.float32)
        sizes = np.zeros(len(data), dtype=np.int64)
        self.market = self.tensor(np.stack([data[i].state for i in range(self.origin, max(data) + 1)]))
        for i, day in data.items():
            j, n = i - self.origin, len(day.rows)
            sizes[j] = n
            if not n:
                continue
            self.bank[j, :n] = day.x[day.rows]
            controls[j, :n, :day.support_controls.shape[1]] = day.support_controls
            feedback[j, :n] = day.feedback[day.rows]
            if day.target is None:
                day.x = self.bank[j, :n]
        self.bases = self.tensor(controls)
        self.labels = self.tensor(feedback)
        self.mask = self.tensor(np.arange(shape[1]) < sizes[:, None])

    def support(self, indices):
        """Batched sufficient statistics for consecutive support dates."""
        if not indices:
            return {}
        block = slice(indices[0] - self.origin, indices[-1] - self.origin + 1)
        x = self.bank[block]
        encoded = self.encode(x.reshape(-1, *x.shape[2:]), checkpoint=self.torch.is_grad_enabled())
        h = encoded.view(len(indices), x.shape[1], -1) * self.mask[block, :, None]
        basis = self.bases[block]
        # Zero-padded columns leave QQ' unchanged for rank-deficient controls.
        phi = h - basis @ (basis.transpose(1, 2) @ h)
        r = self.labels[block] - self.net.beta[0] * self.net.score(h)
        r = r.unsqueeze(-1)
        r = r - basis @ (basis.transpose(1, 2) @ r)
        transpose = phi.transpose(1, 2)
        return dict(zip(indices, zip(transpose @ phi, (transpose @ r).squeeze(-1))))

    def ridge(self, info, day, adjustment):
        t = self.torch
        lam, tau = (t.stack([self.net.log_ridge, self.net.log_tau]) + adjustment).exp()
        days = self.p["support_days"]
        weight = t.exp(-t.arange(days - 1, -1, -1, device=self.device) / tau)
        gram, rhs = zip(*(info[i] for i in range(day - self.lag - days + 1, day - self.lag + 1)))
        matrix = (weight[:, None, None] * t.stack(gram)).sum(0) + lam * self.eye
        return t.linalg.solve(matrix, weight @ t.stack(rhs))

    def score(self, day, h, offset, clip=False):
        if clip:
            offset = offset * (self.net.radius / offset.norm().clamp_min(1e-12)).clamp(max=1)
        return (self.net.beta[1] * self.net.score(h)
                + self.net.eta * (residual(h, self.tensor(day.controls)) @ offset))

    def objective(self, day, offset=None):
        valid = np.isfinite(day.target)
        if valid.sum() < 2 or np.ptp(day.target[valid]) == 0:
            raise ValueError(f"invalid query labels at {day.date}")
        y = self.tensor(day.target[valid])
        rows = self.tensor(valid)
        h = self.encode(day.x, checkpoint=offset is not None)
        base = loss_ic(self.net.score(h)[rows], y)
        if offset is None:
            return base
        return (loss_ic(self.score(day, h, offset)[rows], y) + self.p["anchor_weight"] * base
                + self.p["offset_weight"] * (self.net.eta * offset).square().sum())

    def ridge_loss(self, data, i, dynamic):
        start = i - int(dynamic)
        info = self.support(range(start - self.lag - self.p["support_days"] + 1, i - self.lag + 1))
        if not dynamic:
            return self.objective(data[i], self.ridge(info, i, 0))
        shift = self.net.head(self.market[start - self.origin:i - self.origin + 1])
        pair = [self.objective(data[j], self.ridge(info, j, a)) for j, a in zip((start, i), shift)]
        return sum(pair) / 2 + self.p["smooth_weight"] * (shift[1] - shift[0]).square().sum()

    def replay(self, data, queries, stage, policy, clip=False):
        """Causal chronological replay, even for a sparse request or a midyear restart."""
        self.net.eval()
        targets = set(queries)
        start, end = min(targets), max(targets)
        if stage == "static":
            for i in sorted(targets):
                yield i, self.net.score(self.encode(data[i].x)), None
            return
        kalman = stage == "final" and policy.recursive
        depth = self.p["replay_warmup"] if kalman else self.p["support_days"]
        history = {}
        states = {}
        pending = {}
        for j in range(start - self.lag - depth + 1, end + 1):
            if j >= start - depth + 1:
                s = j - self.lag
                h = pending.pop(s)
                obs = self.information(data[s], h)
                if kalman:
                    policy.update(self, states, s, obs, self.tensor(data[s].state))
                else:
                    history[s] = obs
                    history.pop(s - depth, None)
            day = data[j]
            if j in targets:
                features = self.encode(day.x)
                if j + self.lag <= end:
                    pending[j] = features[self.tensor(day.rows)]
                if kalman:
                    delta = policy.offset(self, states, j)
                else:
                    shift = self.net.head(self.tensor(day.state)) if stage == "final" else 0
                    delta = self.ridge(history, j, shift)
                yield j, self.score(day, features, delta, clip), delta.norm()
            elif j + self.lag <= end:
                pending[j] = self.encode(day.x[day.rows])

    def validate(self, data, queries, stage, policy):
        from scipy.stats import rankdata
        ics, norms = [], []
        with self.torch.no_grad():
            for i, score, norm in self.replay(data, queries, stage, policy):
                y = data[i].target
                ok = np.isfinite(y)
                x = score.cpu().numpy()[ok]
                if len(x) >= 2 and np.ptp(x) and np.ptp(y[ok]):
                    ics.append(np.corrcoef(rankdata(x), rankdata(y[ok]))[0, 1])
                if norm is not None:
                    norms.append(norm.item())
        return float(np.mean(ics)), float(np.quantile(norms, self.p["trust_quantile"])) if norms else None

    def fit_slopes(self, data, train):
        # Single pooled slope per horizon, fitted strictly on the training split.
        self.net.eval()
        with self.torch.no_grad():
            sums = self.eye.new_zeros(2, 4, dtype=self.torch.float64)
            count = sums.new_zeros(2)
            for i in train:
                day = data[i]
                g = self.net.score(self.encode(day.x)).double()
                for row, values in enumerate((day.feedback, day.target)):
                    y = self.tensor(values)
                    mask = y.isfinite()
                    x, y = g[mask], y[mask].double()
                    sums[row] += self.torch.stack((x.sum(), y.sum(), x @ x, x @ y))
                    count[row] += mask.sum()
            sx, sy, xx, xy = sums.T
            denom = xx - sx.square() / count
            if not (denom > 0).all():
                raise ValueError("degenerate calibration slope")
            self.net.beta.copy_((xy - sx * sy / count) / denom)


class CalibratedTransformer(TorchAlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True
    recursive = False
    make_feature_provider = staticmethod(CalibrationInputs)

    @staticmethod
    def prepare_prediction_group(items, calendar):
        from yq_ml_alpha.pipelines.calibration_prediction import prepare_calibrated_group
        return prepare_calibrated_group(items, calendar)

    @classmethod
    def prepare_prediction(cls, config, calendar, dates):
        return cls.prepare_prediction_group([(0, cls, config, dates)], calendar)[0]

    def fit_bundle(self, train, valid, context):
        t, nn = _torch_modules()
        self.params = p = dict(context.model_params)
        _set_seed(t, p["seed"])
        self.model = net = network(t, nn, p, self.final_head)
        engine = CalibrationEngine(net, p, _device(t, p["device"]))
        data = train.tensor_source
        engine.prepare_training(data)
        by_date = {day.date: i for i, day in data.items()}
        anchors, validation = ([by_date[d] for d in split.frame.trade_date] for split in (train, valid))
        rng = np.random.default_rng(p["seed"])
        self.loss_history = []
        self.model_info = {}
        for stage in ("static", "mlrr", "final"):
            selected = anchors
            if stage == "static":
                groups = [dict(params=[net.static, *net.input.parameters(), *net.layers.parameters()], lr=p["lr"])]
            else:
                if stage == "mlrr":
                    engine.fit_slopes(data, anchors)
                    net.static.requires_grad_(False)
                gap = p["support_days"] - 1 + engine.lag
                use_filter = stage == "final" and self.recursive
                if use_filter:
                    self.initialize(engine, data, anchors)
                    gap = p["episode_days"] - 1
                elif stage == "final":
                    gap += 1
                selected = [i for i in anchors if i >= min(data) + gap]
                groups = [dict(params=[*net.input.parameters(), *net.layers.parameters()], lr=p["encoder_lr"]),
                          dict(params=[net.eta] if use_filter else [net.eta, net.log_ridge, net.log_tau],
                               lr=p["meta_lr"])]
                if stage == "final":
                    groups.append(dict(params=net.head.parameters(), lr=p["meta_lr"],
                                       weight_decay=p.get("state_weight_decay", p["weight_decay"])))
            if not selected:
                raise ValueError(f"no complete {stage} episode in training window")
            opt = t.optim.AdamW(groups, weight_decay=p["weight_decay"])
            best, stale, weights = -np.inf, 0, None
            for epoch in range(1, p["epochs"] + 1):
                net.train()
                if stage == "static":
                    warm = p["warmup_epochs"]
                    fraction = max(epoch - warm, 0) / max(p["epochs"] - warm, 1)
                    opt.param_groups[0]["lr"] = p["lr"] * min(epoch / warm, 1) * (1 + math.cos(math.pi * fraction)) / 2
                total = engine.eye.new_zeros(())
                for i in rng.permutation(selected).tolist():
                    opt.zero_grad(set_to_none=True)
                    if stage == "static":
                        loss = engine.objective(data[i])
                    elif stage == "final" and self.recursive:
                        loss = self.episode(engine, data, i)
                    else:
                        loss = engine.ridge_loss(data, i, stage == "final")
                    loss.backward()
                    opt.step()
                    total += loss.detach()
                train_loss = total.item() / len(selected)
                ic, radius = engine.validate(data, validation, stage, self)
                if not np.isfinite([train_loss, ic]).all():
                    raise ValueError(f"nonfinite {stage} metrics at epoch {epoch}")
                improved = ic > best
                if improved:
                    if radius is not None:
                        net.radius.fill_(radius)
                    best, best_epoch, stale, weights = ic, epoch, 0, _cpu_state_dict(net)
                else:
                    stale += 1
                self.loss_history.append(dict(window_id=context.artifact_dir.name, stage=stage, epoch=epoch,
                                              train_loss=train_loss, valid_rank_ic=ic, is_best=improved,
                                              stale_epochs=stale))
                if _diagnostics(context)["print_epoch"]:
                    print(f"{context.alpha_id} {stage} epoch={epoch} loss={train_loss:.6f} "
                          f"valid_rank_ic={ic:.6f} stale={stale}", flush=True)
                if stale >= p["patience"]:
                    break
            net.load_state_dict(weights)
            self.model_info[stage] = dict(best_epoch=best_epoch, best_valid_rank_ic=best, queries=len(selected))
        self.model_info.update(beta=net.beta.tolist(), radius=net.radius.item())
        self.model = net.cpu().eval()

    def save(self, path):
        artifact_io.mkdir(Path(path).parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(params=self.params, weights=_cpu_state_dict(self.model)), Path(path))

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        obj = cls()
        obj.params = saved["params"]
        obj.model = network(torch, nn, obj.params, obj.final_head)
        obj.model.load_state_dict(saved["weights"])
        obj.model.eval()
        return obj
