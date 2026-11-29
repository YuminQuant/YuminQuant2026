"""DFQ-Diversify with alternating domain discovery and return regression."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.diversify_sequence import DiversifySequenceProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    for key in ("input_size", "sequence_length", "hidden_size", "gru_layers", "bottleneck_size",
                "domain_count", "batch_size", "epochs", "patience", "average_epochs"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"Diversify {key} must be a positive integer")
    if params["domain_count"] < 2 or type(params["gradient_checkpointing"]) is not bool:
        raise ValueError("Diversify requires at least two domains and a boolean checkpoint flag")
    for key in ("lr", "grad_clip", "gradient_reversal", "eps"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"Diversify {key} must be positive and finite")
    return params


def _network(torch, nn, params):
    from torch.nn import functional
    from torch.utils.checkpoint import checkpoint

    class ReverseGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values):
            return values.view_as(values)

        @staticmethod
        def backward(ctx, gradient):
            return -params["gradient_reversal"] * gradient

    class Diversify(nn.Module):
        def __init__(self):
            super().__init__()
            width, bottleneck, domains = params["hidden_size"], params["bottleneck_size"], params["domain_count"]
            self.extractor = nn.GRU(params["input_size"], width, params["gru_layers"], batch_first=True)
            self.domain_bottleneck = nn.Linear(width, bottleneck)
            self.return_bottleneck = nn.Linear(width, bottleneck)
            self.domain_classifier = nn.Linear(bottleneck, domains)
            self.return_regressor = nn.Linear(bottleneck, 1)
            self.return_adversary = nn.Linear(bottleneck, 1)
            self.domain_adversary = nn.Linear(bottleneck, domains)

        def encode(self, values):
            def encode_block(block):
                return self.extractor(block)[1][-1]

            recompute = self.training and params["gradient_checkpointing"]
            return torch.cat([checkpoint(encode_block, block, use_reentrant=False, preserve_rng_state=False)
                              if recompute else encode_block(block)
                              for block in values.split(params["batch_size"])])

        def domain_features(self, encoded):
            return self.domain_bottleneck(encoded)

        def forward(self, encoded):
            return self.return_regressor(self.return_bottleneck(encoded)).squeeze(1)

        def domain_objective(self, encoded, domain, labeled, target):
            features = self.domain_features(encoded)
            logits = self.domain_classifier(features)
            adversarial_return = self.return_adversary(ReverseGradient.apply(features[labeled])).squeeze(1)
            regression = functional.mse_loss(adversarial_return, target) if target.numel() else logits.new_zeros(())
            classifier = functional.cross_entropy(logits, domain)
            return classifier, regression

        def returns_objective(self, encoded, domain, labeled, target):
            features = self.return_bottleneck(encoded)
            prediction = self.return_regressor(features[labeled]).squeeze(1)
            logits = self.domain_adversary(ReverseGradient.apply(features))
            regression = functional.mse_loss(prediction, target) if target.numel() else logits.new_zeros(())
            classifier = functional.cross_entropy(logits, domain)
            return regression, classifier

    return Diversify()


@dataclass(frozen=True)
class _Section:
    date: int
    symbols: list[str]
    labeled: np.ndarray
    target: np.ndarray


def _sections(frame, label):
    sections = []
    for date, rows in frame.groupby("trade_date", sort=True):
        raw = rows[label].to_numpy(dtype=np.float32, na_value=np.nan)
        labeled = np.flatnonzero(np.isfinite(raw))
        target = zscore_observed(raw[:, None], mad5=True).ravel()[labeled]
        sections.append(_Section(int(date), rows.ts_code.tolist(), labeled, target))
    return sections


class DiversifyAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "diversify_sequence":
            raise ValueError("Diversify requires diversify_sequence")
        return DiversifySequenceProvider(config)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        values = torch.from_numpy(self._inputs(bundle, date, frame)).to(device)
        return self.model(self.model.encode(values))

    @staticmethod
    def _tensor(torch, source, section, device):
        return torch.from_numpy(source.get(section.date, section.symbols)).to(device)

    def _refresh_domains(self, torch, source, sections, device):
        """Stream sufficient statistics, then assign nearest cosine centers in a second pass."""
        from torch.nn import functional

        self.model.eval()
        with torch.no_grad():
            domains = self.params["domain_count"]
            width = self.input_dim * source.length
            sums = torch.zeros(domains, width, device=device)
            counts = torch.zeros(domains, device=device)
            for section in sections:
                values = self._tensor(torch, source, section, device)
                features = self.model.domain_features(self.model.encode(values))
                probabilities = self.model.domain_classifier(features).softmax(dim=1)
                sums.addmm_(probabilities.T, values.flatten(1))
                counts += probabilities.sum(dim=0)
            eps = self.params["eps"]
            centers = functional.normalize(sums / counts.clamp_min(eps)[:, None], dim=1, eps=eps)
            labels = []
            for section in sections:
                values = self._tensor(torch, source, section, device).flatten(1)
                # The sample norm is common to all candidate centers.
                labels.append((values @ centers.T).argmax(dim=1).cpu())
            histogram = torch.bincount(torch.cat(labels), minlength=domains).tolist()
        return labels, histogram

    def _update(self, torch, source, sections, labels, device, optimizer, objective):
        self.model.train()
        totals = torch.zeros(2, device=device)
        for section, domain in zip(sections, labels):
            optimizer.zero_grad(set_to_none=True)
            encoded = self.model.encode(self._tensor(torch, source, section, device))
            primary, adversary = objective(encoded, domain.to(device), torch.from_numpy(section.labeled).to(device),
                                            torch.from_numpy(section.target).to(device))
            (primary + adversary).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((primary.detach(), adversary.detach()))
        return (totals / len(sections)).tolist()

    def _validate(self, torch, source, sections, device):
        self.model.eval()
        metrics = []
        with torch.no_grad():
            for section in sections:
                if len(section.target) < 2 or section.target.std() <= self.params["eps"]:
                    continue
                scores = self.model(self.model.encode(self._tensor(torch, source, section, device))).cpu().numpy()
                scores = scores[section.labeled]
                if not np.isfinite(scores).all():
                    raise ValueError(f"nonfinite Diversify validation predictions on {section.date}")
                ic = np.corrcoef(scores, section.target)[0, 1] if scores.std() > self.params["eps"] else 0.0
                metrics.append(ic)
        if not metrics:
            raise ValueError("Diversify needs at least one validation date with varying labels")
        return float(np.mean(metrics))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source, valid_source = self._source(train), self._source(valid)
        if (self.input_dim != params["input_size"] or train.label_column != context.label_column
                or valid.label_column != context.label_column or context.model_search or train.frame.empty
                or valid.frame.empty or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError("Diversify requires matching inputs and separate chronological training and validation")
        train_dates, valid_dates = (_sections(bundle.frame, context.label_column) for bundle in (train, valid))
        if not any(section.target.size for section in train_dates):
            raise ValueError("Diversify has no usable training return labels")
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        domains = [torch.randint(params["domain_count"], (len(section.symbols),)) for section in train_dates]
        best, best_epoch, best_state, stale = -np.inf, 0, None, 0
        recent = deque(maxlen=params["average_epochs"])
        diagnostics = _diagnostics(context)
        self.loss_history = []
        for epoch in range(1, params["epochs"] + 1):
            start = perf_counter()
            cache_before = source.cache_info()
            domain_ce, adversary_mse = self._update(torch, source, train_dates, domains, device, optimizer,
                                                    self.model.domain_objective)
            domain_seconds = perf_counter() - start
            refresh_started = perf_counter()
            domains, histogram = self._refresh_domains(torch, source, train_dates, device)
            refresh_seconds = perf_counter() - refresh_started
            returns_started = perf_counter()
            return_mse, adversary_ce = self._update(torch, source, train_dates, domains, device, optimizer,
                                                    self.model.returns_objective)
            returns_seconds = perf_counter() - returns_started
            live = _cpu_state_dict(self.model)
            recent.append(live)
            averaged = {name: sum(state[name] for state in recent) / len(recent) for name in live}
            self.model.load_state_dict(averaged)
            metric = self._validate(torch, valid_source, valid_dates, device)
            self.model.load_state_dict(live)
            improved = metric > best
            if improved:
                best, best_epoch, best_state, stale = metric, epoch, averaged, 0
            else:
                stale += 1
            elapsed = perf_counter() - start
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                domain_ce=domain_ce, adversarial_return_mse=adversary_mse, train_mse=return_mse,
                adversarial_domain_ce=adversary_ce, domain_counts=histogram, valid_ic=metric, best_ic=best,
                is_best=improved, train_dates=len(train_dates), stale_epochs=stale, elapsed_seconds=elapsed,
                domain_update_seconds=domain_seconds, domain_refresh_seconds=refresh_seconds,
                return_update_seconds=returns_seconds))
            if diagnostics["print_epoch"]:
                print(f"diversify epoch={epoch} dates={len(train_dates)} domains={histogram} "
                      f"domain_ce={domain_ce:.6g} adversarial_return_mse={adversary_mse:.6g} "
                      f"return_mse={return_mse:.6g} adversarial_domain_ce={adversary_ce:.6g} "
                      f"valid_ic={metric:.6g} domain_s={domain_seconds:.2f} refresh_s={refresh_seconds:.2f} "
                      f"returns_s={returns_seconds:.2f} epoch_s={elapsed:.2f}", flush=True)
                source.log_cache(f"diversify_epoch_{epoch}", before=cache_before)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(best_state)
        self.model.to("cpu").eval()
        self.model_info = dict(params=params, feature_columns=self.feature_columns, best_epoch=best_epoch,
                               best_valid_ic=best, train_dates=len(train_dates), valid_dates=len(valid_dates),
                               epochs_run=len(self.loss_history), selection="mean_datewise_validation_pearson_ic")

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="diversify", version=1, params=self.params, feature_columns=self.feature_columns,
            state_dict=_cpu_state_dict(self.model), loss_history=self.loss_history, model_info=self.model_info), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "diversify" or saved.get("version") != 1:
            raise ValueError("unsupported Diversify checkpoint")
        instance = cls()
        instance.params = _params(saved["params"])
        instance.feature_columns = list(saved["feature_columns"])
        instance.input_dim = len(instance.feature_columns)
        instance.model = _network(torch, nn, instance.params)
        instance.model.load_state_dict(saved["state_dict"])
        instance.model.eval()
        instance.loss_history, instance.model_info = saved["loss_history"], saved["model_info"]
        return instance
