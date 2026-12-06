"""Three supervised stock encoders with a date-wise PPO fusion policy."""
from bisect import bisect_left
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.data.training_sections import labeled_sections
from yq_ml_alpha.features.dtlc_rl_daily import BETA_COLUMNS, COLUMNS, MARKET_COLUMNS, THETA_COLUMNS, DtlcRlDailyProvider
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    for name in ("sequence_length", "width", "heads", "feedforward", "transformer_layers", "actor_width", "tcn_kernel_size",
                 "supervised_months", "policy_months", "contrast_sessions", "positive_pairs",
                 "negative_pairs", "pair_block_size", "batch_size", "supervised_epochs", "policy_epochs",
                 "ppo_passes", "ppo_date_batch_size", "patience"):
        if type(params[name]) is not int or params[name] < 1:
            raise ValueError(f"DTLC {name} must be a positive integer")
    scales = params["alpha_scales"]
    if (len(scales) != 3 or scales != sorted(set(scales)) or min(scales) < 2
            or max(scales) != params["sequence_length"] or params["width"] % params["heads"]):
        raise ValueError("DTLC needs three ordered alpha scales and a head-divisible width")
    if not -1 <= params["negative_threshold"] < params["positive_threshold"] <= 1:
        raise ValueError("invalid DTLC contrastive thresholds")
    for name in ("lr", "policy_lr", "eps", "temperature", "contrast_weight", "orthogonal_weight",
                 "pretrain_concentration", "policy_concentration", "policy_min_concentration", "value_weight",
                 "stability_weight", "diversity_weight", "grad_clip"):
        if not np.isfinite(params[name]) or params[name] <= 0:
            raise ValueError(f"DTLC {name} must be positive and finite")
    for name in ("gamma", "gae_lambda", "ppo_clip", "dropout"):
        if not 0 <= params[name] < 1:
            raise ValueError(f"DTLC {name} must be in [0, 1)")
    return params


def _policy_start(start, params):
    return int((pd.Timestamp(str(start)) + pd.DateOffset(months=params["supervised_months"])).strftime("%Y%m%d"))


def _candidate_rows(scores, threshold, count, *, positive):
    passing = scores > threshold if positive else scores < threshold
    values = np.where(passing, scores, -np.inf)
    count = min(count, scores.shape[1])
    indices = np.argpartition(values, -count, axis=1)[:, -count:]
    return indices, np.take_along_axis(passing, indices, axis=1)


def _contrast_pairs(paths, params):
    """Cache a few close positives and informative negatives per anchor, in stock row order."""
    complete = np.flatnonzero(np.isfinite(paths).all(axis=1))
    paths = paths[complete]
    centered = paths - paths.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    usable = norms > params["eps"]
    rows = complete[usable]
    if len(rows) < 3:
        return None
    unit = centered[usable] / norms[usable, None]
    pairs = []
    block_size = params["pair_block_size"]
    for start in range(0, len(rows), block_size):
        end = min(start + block_size, len(rows))
        scores = unit[start:end] @ unit.T
        diagonal = np.arange(end - start), np.arange(start, end)
        scores[diagonal] = np.nan
        pos, pos_mask = _candidate_rows(scores, params["positive_threshold"], params["positive_pairs"], positive=True)
        neg, neg_mask = _candidate_rows(scores, params["negative_threshold"], params["negative_pairs"], positive=False)
        keep = pos_mask.any(1) & neg_mask.any(1)
        if keep.any():
            pairs.append((rows[start:end][keep], rows[pos[keep]], rows[neg[keep]], pos_mask[keep], neg_mask[keep]))
    return tuple(np.concatenate(column) for column in zip(*pairs)) if pairs else None


def _contrast_loss(torch, embeddings, pairs, temperature):
    if pairs is None:
        return embeddings.new_zeros(())
    from torch.nn import functional as F

    anchors, positive, negative, positive_mask, negative_mask = pairs
    unit = F.normalize(embeddings, dim=-1)
    query = unit[anchors, None]
    positive_logits = (query * unit[positive]).sum(-1) / temperature
    negative_logits = (query * unit[negative]).sum(-1) / temperature
    denominator = negative_logits.masked_fill(~negative_mask[..., None], -torch.inf).logsumexp(dim=1, keepdim=True)
    loss = torch.logaddexp(positive_logits, denominator) - positive_logits
    return loss.masked_fill(~positive_mask[..., None], 0).sum() / (positive_mask.sum() * embeddings.shape[1])


def _orthogonal_loss(embeddings):
    centered = (embeddings - embeddings.mean(0)).transpose(0, 1)
    covariance = centered[[0, 0, 1]].transpose(1, 2) @ centered[[1, 2, 2]] / len(embeddings)
    return covariance.square().mean()


def _network(torch, nn, params):
    from torch.nn import functional as F

    width = params["width"]
    kernel = params["tcn_kernel_size"]

    class CausalBlock(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            padding = (kernel - 1) * dilation
            self.convs = nn.ModuleList(nn.Conv1d(width, width, kernel, dilation=dilation, padding=padding)
                                       for _ in range(2))
            self.normalizers = nn.ModuleList(nn.BatchNorm1d(width) for _ in self.convs)

        def forward(self, values):
            encoded = values
            steps = values.shape[-1]
            for conv, norm in zip(self.convs, self.normalizers):
                encoded = F.relu(norm(conv(encoded)[..., :steps]))
            return values + encoded

    class AlphaEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(len(COLUMNS) - len(BETA_COLUMNS), width)
            self.position = nn.Parameter(torch.empty(params["sequence_length"], width))
            nn.init.normal_(self.position, std=0.02)
            self.encoders = nn.ModuleList(
                nn.TransformerEncoder(nn.TransformerEncoderLayer(
                    width, params["heads"], dim_feedforward=params["feedforward"], dropout=params["dropout"],
                    activation="gelu", batch_first=True,
                ), params["transformer_layers"])
                for _ in params["alpha_scales"]
            )
            self.scale_gate = nn.Linear(width * len(self.encoders), len(self.encoders))
            self.output = nn.Linear(width, width)

        def forward(self, daily):
            values = self.input(daily) + self.position
            steps = values.shape[1]
            encoded = []
            for scale, encoder in zip(params["alpha_scales"], self.encoders):
                hidden = encoder(values[:, -scale:])
                if scale != steps:
                    hidden = F.interpolate(hidden.transpose(1, 2), size=steps,
                                           mode="linear", align_corners=True).transpose(1, 2)
                encoded.append(hidden)
            weights = self.scale_gate(torch.cat(encoded, dim=-1)).softmax(-1)
            merged = (torch.stack(encoded, dim=-2) * weights[..., None]).sum(dim=-2).mean(dim=1)
            return self.output(merged)

    class ThetaEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(len(THETA_COLUMNS), width)
            self.main = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            self.gate = nn.Linear(width, width)
            self.norm = nn.LayerNorm(width)
            self.out = nn.Linear(width, width)

        def forward(self, metrics):
            hidden = self.input(metrics)
            hidden = self.norm(hidden + self.main(hidden) * self.gate(hidden).sigmoid())
            return self.out(hidden).tanh()

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.beta_in = nn.Linear(len(BETA_COLUMNS), width)
            self.beta = nn.Sequential(CausalBlock(1), CausalBlock(2))
            self.alpha = AlphaEncoder()
            self.theta = ThetaEncoder()
            self.head = nn.Linear(width, 1)
            size = 6 * width + len(MARKET_COLUMNS)
            hidden = params["actor_width"]
            self.actor = nn.Sequential(nn.Linear(size, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                       nn.Linear(hidden, 3))
            self.critic = nn.Sequential(nn.Linear(size + 3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                        nn.Linear(hidden, 1))
            self.register_buffer("state_mean", torch.zeros(size))
            self.register_buffer("state_scale", torch.ones(size))

        def encode(self, daily, metrics):
            n_beta = len(BETA_COLUMNS)
            beta = self.beta(self.beta_in(daily[..., :n_beta]).transpose(1, 2)).mean(-1)
            return torch.stack((beta, self.alpha(daily[..., n_beta:]), self.theta(metrics)), dim=1)

        def state(self, embeddings, market):
            return torch.cat((embeddings.mean(0).flatten(), embeddings.std(0, unbiased=False).flatten(), market))

        def policy(self, state):
            logits = self.actor((state - self.state_mean) / self.state_scale)
            concentration = logits.softmax(-1) * params["policy_concentration"] + params["policy_min_concentration"]
            return torch.distributions.Dirichlet(concentration)

        def value(self, states, previous):
            scaled = (states - self.state_mean) / self.state_scale
            return self.critic(torch.cat((scaled, previous), dim=-1)).squeeze(-1)

        def score(self, embeddings, weights):
            return self.head((embeddings * weights[..., None]).sum(dim=1)).squeeze(-1)

        def freeze_encoders(self):
            for module in (self.beta_in, self.beta, self.alpha, self.theta, self.head):
                module.eval().requires_grad_(False)

    return Network()


@dataclass
class _PolicyDates:
    states: object
    covariance: object
    target_covariance: object
    validation_scores: list

    def ic(self, torch, weights, eps):
        # An affine head commutes with convex fusion. Its centered branch scores are fixed here.
        variance = torch.einsum("bi,bij,bj->b", weights, self.covariance, weights)
        return (weights * self.target_covariance).sum(-1) / variance.clamp_min(eps ** 2).sqrt()


def _reinforcement_targets(torch, rewards, values, gamma, decay):
    advantage = torch.zeros_like(rewards)
    shifted = torch.cat((values[1:], values.new_zeros(1)))
    errors = rewards + gamma * shifted - values
    running = errors.new_zeros(())
    for i in reversed(range(len(errors))):
        running = errors[i] + gamma * decay * running
        advantage[i] = running
    return advantage, advantage + values


def _label(frame, name):
    return frame[name].to_numpy(dtype=np.float32, na_value=np.nan)


class DtlcRlAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "dtlc_rl_daily":
            raise ValueError("DTLC requires its daily market and PIT financial inputs")
        return DtlcRlDailyProvider(config)

    @staticmethod
    def adjust_training_window(config, calendar, window):
        params = _params(config.model.params)
        scheme = config.train_scheme
        if (scheme.train_lookback != f"{params['supervised_months'] + params['policy_months'] + 3}m"
                or scheme.validation_lookback != "3m" or config.label.lookahead_days != params["contrast_sessions"] + 1
                or config.features.params.get("supervision_lookahead_days") != config.label.lookahead_days
                or window.training_start_date is None):
            raise ValueError("DTLC requires settled rolling windows matching its supervised, PPO and validation phases")
        start = _policy_start(window.training_start_date, params)
        boundary = bisect_left(calendar.dates, start)
        horizon = config.label.lookahead_days
        supervised = [day for day in window.train_dates if day < start
                      and bisect_left(calendar.dates, day) + horizon < boundary]
        policy = [day for day in window.train_dates if day >= start]
        if not supervised or not policy or not window.valid_dates:
            raise ValueError(f"{window.window_id}: DTLC has an empty phase after label maturity filtering")
        return replace(window, train_dates=supervised + policy)

    def _encode(self, torch, daily, theta, device):
        daily, theta = torch.from_numpy(daily), torch.from_numpy(theta)
        count = self.params["batch_size"]
        return torch.cat([self.model.encode(market.to(device), financial.to(device))
                          for market, financial in zip(daily.split(count), theta.split(count))])

    def _log(self, context, stage, **metrics):
        row = dict(window_id=context.artifact_dir.name, stage=stage, **metrics)
        self.loss_history.append(row)
        if _diagnostics(context)["print_epoch"]:
            print("dtlc-rl " + " ".join(f"{key}={value}" for key, value in row.items()), flush=True)

    def _supervised_inputs(self, source, sections, boundary):
        prepared = {}
        for date, (frame, observed, labels) in sections.items():
            if date >= boundary:
                continue
            stocks = frame.loc[observed, "ts_code"]
            daily, theta, _ = source.inputs(date, stocks)
            paths = source.contrast_paths(date, stocks, self.params["contrast_sessions"], before=boundary)
            prepared[date] = daily, theta, _contrast_pairs(paths, self.params), labels
        return prepared

    def _fit_encoders(self, torch, prepared, rng, device, context):
        params = self.params
        encoder_parameters = [parameter for name, parameter in self.model.named_parameters()
                              if not name.startswith(("actor.", "critic."))]
        optimizer = torch.optim.Adam(encoder_parameters, lr=params["lr"])
        # Expose the common return head to a range of mixtures before freezing it.
        mixtures = torch.distributions.Dirichlet(torch.full((3,), params["pretrain_concentration"], device=device))
        for epoch in range(1, params["supervised_epochs"] + 1):
            started = perf_counter()
            metrics = torch.zeros(4, device=device)
            self.model.train()
            for date in rng.permutation(list(prepared)):
                daily, theta, pairs, target = prepared[date]
                embeddings = self._encode(torch, daily, theta, device)
                label = torch.from_numpy(target).to(device)
                indices = tuple(torch.from_numpy(value).to(device) for value in pairs) if pairs is not None else None
                score = self.model.score(embeddings, mixtures.sample())
                ic_loss = full_date_ic_loss(score, label, params["eps"])
                contrast = _contrast_loss(torch, embeddings, indices, params["temperature"])
                orthogonal = _orthogonal_loss(embeddings)
                loss = ic_loss + params["contrast_weight"] * contrast + params["orthogonal_weight"] * orthogonal
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder_parameters, params["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                metrics += torch.stack((loss, ic_loss, contrast, orthogonal)).detach()
            total, ic_loss, contrast, orthogonal = (metrics / len(prepared)).tolist()
            self._log(context, "encoders", epoch=epoch, train_loss=total, train_ic=1 - ic_loss,
                      contrast_loss=contrast, orthogonal_loss=orthogonal, elapsed_seconds=perf_counter() - started)

    def _policy_inputs(self, torch, source, sections, device, *, validation=False):
        states, covariance, target_covariance, validation_scores = [], [], [], []
        with torch.no_grad():
            for date, (frame, observed, labels) in sections.items():
                daily, theta, market = source.inputs(date, frame.ts_code)
                embeddings = self._encode(torch, daily, theta, device)
                states.append(self.model.state(embeddings, torch.from_numpy(market).to(device)))
                scores = self.model.head(embeddings[torch.from_numpy(observed).to(device)]).squeeze(-1)
                scores = scores - scores.mean(0)
                target = torch.from_numpy(labels).to(device)
                target = target - target.mean()
                covariance.append(scores.T @ scores)
                target_covariance.append((scores.T @ target) / target.norm().clamp_min(self.params["eps"]))
                if validation:
                    ranks = pd.Series(labels).rank().to_numpy()
                    centered = ranks - ranks.mean()
                    validation_scores.append((scores.cpu().numpy(), centered / np.linalg.norm(centered)))
        return _PolicyDates(torch.stack(states), torch.stack(covariance), torch.stack(target_covariance), validation_scores)

    def _ppo_epoch(self, torch, data, optimizer, parameters):
        params = self.params
        states = data.states
        with torch.no_grad():
            behavior = self.model.policy(states)
            action = behavior.sample()
            old_log_probability = behavior.log_prob(action)
            previous = torch.cat((torch.full_like(action[:1], 1 / 3), action[:-1]))
            changes = (action - previous).abs().sum(-1)
            changes[0] = 0
            diversity = -(action * action.log()).sum(-1) / np.log(3)
            ic = data.ic(torch, action, params["eps"])
            rewards = ic - params["stability_weight"] * changes + params["diversity_weight"] * diversity
            values = self.model.value(states, previous)
            advantage, target = _reinforcement_targets(torch, rewards, values, params["gamma"], params["gae_lambda"])
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(params["eps"])
        totals = states.new_zeros(2)
        for _ in range(params["ppo_passes"]):
            for rows in torch.randperm(len(states), device=states.device).split(params["ppo_date_batch_size"]):
                prob = self.model.policy(states[rows]).log_prob(action[rows])
                ratio = (prob - old_log_probability[rows]).exp()
                clipped = ratio.clamp(1 - params["ppo_clip"], 1 + params["ppo_clip"])
                actor = -torch.minimum(ratio * advantage[rows], clipped * advantage[rows]).mean()
                error = self.model.value(states[rows], previous[rows]) - target[rows]
                critic = error.square().mean()
                optimizer.zero_grad(set_to_none=True)
                (actor + params["value_weight"] * critic).backward()
                torch.nn.utils.clip_grad_norm_(parameters, params["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                totals += torch.stack((actor, critic)).detach() * len(rows)
        return (*((totals / (len(states) * params["ppo_passes"])).tolist()), float(ic.mean()), float(rewards.mean()))

    def _fit_policy(self, torch, train, valid, context):
        params = self.params
        parameters = (*self.model.actor.parameters(), *self.model.critic.parameters())
        optimizer = torch.optim.Adam(parameters, lr=params["policy_lr"])
        with torch.no_grad():
            self.model.state_mean.copy_(train.states.mean(0))
            scale = train.states.std(0, unbiased=False)
            self.model.state_scale.copy_(torch.where(scale > params["eps"], scale, 1))
        best, best_epoch, state = -np.inf, 0, None
        for epoch in range(1, params["policy_epochs"] + 1):
            started = perf_counter()
            actor, critic, train_ic, reward = self._ppo_epoch(torch, train, optimizer, parameters)
            with torch.no_grad():
                weights = self.model.policy(valid.states).mean
                valid_ic = float(valid.ic(torch, weights, params["eps"]).mean())
                change = float(weights.diff(dim=0).abs().sum(-1).mean()) if len(weights) > 1 else 0.0
                beta, alpha, theta = weights.mean(0).tolist()
            if not np.isfinite([valid_ic, train_ic, reward, actor, critic]).all():
                raise ValueError("DTLC PPO produced a nonfinite score or loss")
            if valid_ic > best:
                best, best_epoch = valid_ic, epoch
                state = (_cpu_state_dict(self.model.actor), _cpu_state_dict(self.model.critic))
            self._log(context, "ppo", epoch=epoch, actor_loss=actor, critic_loss=critic, train_ic=train_ic,
                      train_reward=reward, valid_ic=valid_ic, valid_beta_weight=beta, valid_alpha_weight=alpha,
                      valid_theta_weight=theta, valid_weight_change=change, elapsed_seconds=perf_counter() - started)
            if epoch - best_epoch >= params["patience"]:
                break
        self.model.actor.load_state_dict(state[0])
        self.model.critic.load_state_dict(state[1])
        with torch.no_grad():
            weights = self.model.policy(valid.states).mean.cpu().numpy()
        rank_ic = []
        for weight, (scores, target_ranks) in zip(weights, valid.validation_scores):
            ranks = pd.Series(scores @ weight).rank().to_numpy()
            centered = ranks - ranks.mean()
            norm = np.linalg.norm(centered)
            rank_ic.append(float(centered @ target_ranks / norm) if norm else 0.0)
        return best_epoch, best, float(np.mean(rank_ic))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(train.feature_columns)
        self.input_dim = len(self.feature_columns)
        if self.feature_columns != COLUMNS or context.model_search:
            raise ValueError("DTLC needs its configured features and fixed training settings")
        boundary = _policy_start(train.training_start_date, params)
        train_source, valid_source = self._source(train), self._source(valid)
        train_dates = labeled_sections(train, context.label_column, _label, eps=params["eps"])
        validation = labeled_sections(valid, context.label_column, _label, eps=params["eps"])
        policy = {day: section for day, section in train_dates.items() if day >= boundary}
        if len(policy) < 2 or not validation or max(policy) >= min(validation):
            raise ValueError("DTLC needs chronological supervised, policy and independent validation sections")
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, params).to(device)
        self.loss_history = []
        train_source.prepare_financial(max(train_dates) // 10000)
        prepared = self._supervised_inputs(train_source, train_dates, boundary)
        if not prepared:
            raise ValueError("DTLC needs supervised training dates before PPO")
        supervised_count = len(prepared)
        self._fit_encoders(torch, prepared, np.random.default_rng(params["seed"]), device, context)
        del prepared
        self.model.eval().freeze_encoders()
        valid_source.prepare_financial(max(validation) // 10000)
        train_policy = self._policy_inputs(torch, train_source, policy, device)
        valid_policy = self._policy_inputs(torch, valid_source, validation, device, validation=True)
        best_epoch, best_ic, rank_ic = self._fit_policy(torch, train_policy, valid_policy, context)
        self.model.to("cpu").eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, supervised_dates=supervised_count,
                               policy_start=boundary, policy_dates=len(policy), valid_dates=len(validation),
                               best_epoch=best_epoch, best_valid_ic=best_ic, best_valid_rank_ic=rank_ic)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        daily, theta, market = self._source(bundle).inputs(int(date), frame.ts_code)
        embeddings = self._encode(torch, daily, theta, device)
        state = self.model.state(embeddings, torch.from_numpy(market).to(device))
        return self.model.score(embeddings, self.model.policy(state).mean)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="dtlc_rl_daily", version=1, params=self.params,
                                    feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
                                    model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        checkpoint = artifact_io.torch_load(Path(path), map_location="cpu")
        if checkpoint.get("kind") != "dtlc_rl_daily" or checkpoint.get("version") != 1:
            raise ValueError("unsupported DTLC checkpoint")
        if checkpoint["feature_columns"] != COLUMNS:
            raise ValueError("DTLC checkpoint feature columns differ from the configured inputs")
        instance = cls()
        instance.params = _params(checkpoint["params"])
        instance.feature_columns = checkpoint["feature_columns"]
        instance.input_dim = len(COLUMNS)
        instance.model = _network(torch, nn, instance.params)
        instance.model.load_state_dict(checkpoint["state_dict"])
        instance.model.eval()
        instance.model_info, instance.loss_history = checkpoint["model_info"], checkpoint["loss_history"]
        return instance
