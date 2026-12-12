"""DFQ-FactorGCL with historical hypergraphs and training-only future supervision."""
from __future__ import annotations

from yq_ml_alpha.data.training_sections import labeled_sections
from yq_ml_alpha.output import artifact_io

from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.transforms import _zscore_series
from yq_ml_alpha.models.torch_support import _release_torch_memory
from yq_ml_alpha.models.contrastive import residual_contrastive_loss
from yq_ml_alpha.models.hypergraph import propagate_hypergraph
from yq_ml_alpha.models.torch_support import (
    TorchAlphaModel,
    _cpu_state_dict,
    _device,
    _encode_device_batch,
    _set_seed,
    _torch_modules,
)


def _params(raw):
    params = dict(sequence_length=30, future_look=20, hidden_size=128, num_layers=2,
                  num_factor=48, epochs=100, patience=10, average_epochs=5,
                  batch_size=5000, contrastive_chunk_size=512, lr=0.00009, weight_decay=0.0,
                  gamma=1.0, tau=0.25, min_delta=1e-8, negative_slope=0.01,
                  seed=42, device="auto", gradient_checkpointing=True)
    unknown = set(raw).difference(params)
    if unknown:
        raise ValueError(f"unknown FactorGCL parameters: {sorted(unknown)}")
    params.update(raw)
    for key in ("sequence_length", "future_look", "hidden_size", "num_layers", "num_factor",
                "epochs", "patience", "average_epochs", "batch_size", "contrastive_chunk_size"):
        value = params[key]
        params[key] = int(value)
        if params[key] <= 0 or params[key] != value:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "weight_decay", "gamma", "tau", "min_delta", "negative_slope"):
        params[key] = float(params[key])
        if not np.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not params["lr"] or not params["tau"]:
        raise ValueError("lr and tau must be positive")
    if not isinstance(params["gradient_checkpointing"], bool):
        raise ValueError("gradient_checkpointing must be boolean")
    params["seed"] = int(params["seed"])
    return params


def build_factor_gcl(nn, input_size, params):
    import torch

    width = params["hidden_size"]

    class HyperGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.transform = nn.Linear(width, width, bias=False)
            self.activation = nn.LeakyReLU(params["negative_slope"])

        def forward(self, x, incidence):
            return self.activation(propagate_hypergraph(self.transform(x), incidence))

    class FactorGCL(nn.Module):
        def __init__(self):
            super().__init__()
            self.past_encoder = nn.GRU(input_size, width, params["num_layers"], batch_first=True)
            self.future_encoder = nn.GRU(input_size, width, params["num_layers"], batch_first=True)
            self.prior = HyperGCN()
            self.hidden = HyperGCN()
            self.prototypes = nn.Parameter(torch.randn(params["num_factor"], width) / width ** 0.5)
            self.alpha = nn.Sequential(nn.Linear(width, width), nn.LeakyReLU(params["negative_slope"]))
            self.head = nn.Linear(3 * width, 1)
            self.projection = nn.Sequential(nn.Linear(width, width), nn.LeakyReLU(params["negative_slope"]),
                                            nn.Linear(width, width))

        def encode(self, host, device, future=False):
            encoder = self.future_encoder if future else self.past_encoder

            def run(values):
                return encoder(values)[1][-1]

            return _encode_device_batch(run, host, device, reentrant=True,
                                        checkpointing=self.training and params["gradient_checkpointing"])

        def historical(self, encoded, incidence):
            prior = self.prior(encoded, incidence)
            residual = encoded - prior
            beta = torch.sigmoid(residual @ self.prototypes.T)
            hidden = self.hidden(residual, beta)
            alpha = self.alpha(residual - hidden)
            score = self.head(torch.cat([prior, hidden, alpha], dim=1)).squeeze(-1)
            return score, alpha, beta

        def future_alpha(self, encoded, incidence, historical_beta):
            residual = encoded - self.prior(encoded, incidence)
            return self.alpha(residual - self.hidden(residual, historical_beta))

    return FactorGCL()


def _target(rows, label):
    raw = pd.to_numeric(rows[label], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return _zscore_series(raw.rank(method="average", pct=True)).to_numpy(dtype=np.float32)


class FactorGCLAlphaModel(TorchAlphaModel):
    def __init__(self):
        super().__init__()
        self.feature_columns = []

    def fit(self, train_data, valid_data, context):
        raise ValueError("FactorGCL requires daily price/volume histories and binary concept graphs")

    def predict(self, data, context):
        raise ValueError("FactorGCL requires complete-date predict_bundle")

    def _source(self, bundle):
        source = bundle.tensor_source
        if (source is None or list(bundle.feature_columns) != self.feature_columns
                or source.columns != self.feature_columns or source.length != self.params["sequence_length"]
                or getattr(source, "history_transform", None) != "zscore_clip3"
                or getattr(source, "concepts", None) is None):
            raise ValueError("FactorGCL requires zscore_clip3 daily histories and binary concept graphs")
        return source

    def _encode(self, window, device, future=False):
        torch, _ = _torch_modules()
        chunks = [self.model.encode(batch, device, future=future)
                  for batch in window.split(self.params["batch_size"])]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

    def _history(self, date, rows, source):
        torch, _ = _torch_modules()
        symbols = rows.ts_code.tolist()
        expected = source.symbols(date)
        if symbols != expected and sorted(symbols) != expected:
            raise ValueError("FactorGCL must retain complete historical date nodes, including unlabeled stocks")
        return torch.from_numpy(source.get(date, symbols)), source.concepts.load_binary(date, symbols)

    def _historical(self, history, device):
        window, incidence = history
        return self.model.historical(self._encode(window, device), incidence.to(device))

    def _prepare_training(self, sections, source, ends, future_source):
        """Only the training split receives future features. Both branches share daily source arrays."""
        torch, _ = _torch_modules()
        prepared = {}
        with future_source.prefetch_targets([ends[date] for date in sections]):
            for date, (rows, keep, target) in sections.items():
                history = self._history(date, rows, source)
                end = ends[date]
                available = future_source.symbols(end)
                positions = np.flatnonzero(rows.ts_code.isin(available).to_numpy())
                indices = torch.from_numpy(positions)
                future = None
                if len(indices) >= 2:
                    codes = rows.ts_code.iloc[positions]
                    future = (torch.from_numpy(future_source.get(end, codes)), history[1].subset(indices))
                prepared[date] = history, keep, target, indices, future
        return prepared

    def _future_ends(self, train, valid, source):
        if train.information_cutoff is None or train.supervision_lookahead_days < self.params["future_look"]:
            raise ValueError("FactorGCL requires a shared training cutoff and declared auxiliary supervision horizon")
        first_valid = int(valid.frame.trade_date.min())
        ends = {}
        for date in train.frame.trade_date.unique():
            position = source.positions[int(date)] + self.params["future_look"]
            if position >= len(source.dates):
                raise ValueError(f"missing forward supervision calendar on {date}")
            end = source.dates[position]
            if end > train.information_cutoff or end >= first_valid:
                raise ValueError(f"future supervision on {date} crosses training information/split boundary")
            ends[int(date)] = end
        return ends

    def _evaluate(self, sections, device):
        torch, _ = _torch_modules()
        self.model.eval()
        metrics = []
        with torch.no_grad():
            for date, (history, keep, y) in sections.items():
                score = self._historical(history, device)[0].cpu().numpy()[keep]
                if not np.isfinite(score).all():
                    raise ValueError(f"nonfinite FactorGCL validation score on {date}")
                metrics.append(float(np.corrcoef(score, y)[0, 1]) if score.std() > 1e-8 else 0.0)
        if not metrics:
            raise ValueError("FactorGCL validation has no usable labeled dates")
        return float(np.mean(metrics))

    def fit_bundle(self, train, valid, context):
        self.params = _params(context.model_params)
        if context.model_search:
            raise ValueError("FactorGCL does not use model.search")
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source = self._source(train)
        valid_source = self._source(valid)
        if not self.input_dim or train.frame.empty or valid.frame.empty:
            raise ValueError("FactorGCL requires daily inputs and nonempty chronological train/validation partitions")
        if train.frame.trade_date.max() >= valid.frame.trade_date.min():
            raise ValueError("FactorGCL train/validation dates must be chronological and disjoint")
        if train.label_column != context.label_column or valid.label_column != context.label_column:
            raise ValueError("FactorGCL label columns must match context")
        ends = self._future_ends(train, valid, source)
        sections = labeled_sections(train, context.label_column, _target, eps=1e-8)
        valid_sections = labeled_sections(valid, context.label_column, _target, eps=1e-8)
        validation = {date: (self._history(date, rows, valid_source), keep, target)
                      for date, (rows, keep, target) in valid_sections.items()}
        future_source = source.forward_view(self.params["future_look"])
        try:
            training = self._prepare_training(sections, source, ends, future_source)
        finally:
            future_source.close()
        torch, nn = _torch_modules()
        _set_seed(torch, self.params["seed"])
        device = _device(torch, self.params["device"])
        self.model = build_factor_gcl(nn, self.input_dim, self.params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params["lr"], weight_decay=self.params["weight_decay"])
        recent = deque(maxlen=self.params["average_epochs"])
        best, best_state, best_epoch, stale = -np.inf, None, 0, 0
        self.loss_history = []
        started = perf_counter()
        try:
            for epoch in range(1, self.params["epochs"] + 1):
                self.model.train()
                totals = np.zeros(4)
                used, paired, missing, unpaired_dates = 0, 0, 0, 0
                for date, (history, keep, y, positions, future) in training.items():
                    optimizer.zero_grad(set_to_none=True)
                    score, past_alpha, beta = self._historical(history, device)
                    mask = torch.as_tensor(keep, device=device)
                    mse = (score[mask] - torch.as_tensor(y, device=device)).square().mean()
                    projected = self.model.projection(past_alpha)
                    kwargs = dict(temperature=self.params["tau"], chunk_size=self.params["contrastive_chunk_size"],
                                  checkpointing=self.params["gradient_checkpointing"])
                    cross = residual_contrastive_loss(projected, projected, **kwargs)
                    missing += len(keep) - len(positions)
                    temporal = projected.sum() * 0
                    if future is not None:
                        future_window, future_incidence = future
                        positions = positions.to(device)
                        future_encoded = self._encode(future_window, device, future=True)
                        # Restrict historical beta rows; never re-estimate beta using future features.
                        future_alpha = self.model.future_alpha(future_encoded, future_incidence.to(device), beta[positions])
                        temporal = residual_contrastive_loss(projected[positions], self.model.projection(future_alpha),
                                                             squared=True, **kwargs)
                        paired += len(positions)
                        del future_encoded, future_alpha
                    else:
                        unpaired_dates += 1
                    loss = mse + self.params["gamma"] * (temporal + cross)
                    if not bool(torch.isfinite(loss).item()):
                        raise ValueError(f"nonfinite FactorGCL loss on {date}")
                    loss.backward()
                    finite = torch.stack([torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None])
                    if not bool(finite.all().item()):
                        raise ValueError(f"nonfinite FactorGCL gradients on {date}")
                    optimizer.step()
                    totals += [value.detach().item() for value in (loss, mse, temporal, cross)]
                    used += 1
                    del score, past_alpha, beta, projected, loss, mse, temporal, cross
                if not used:
                    raise ValueError("FactorGCL epoch has no usable labeled dates")
                live = _cpu_state_dict(self.model)
                recent.append(live)
                averaged = {name: sum(state[name] for state in recent) / len(recent) for name in live}
                self.model.load_state_dict(averaged)
                try:
                    metric = self._evaluate(validation, device)
                finally:
                    self.model.load_state_dict(live)
                if not np.isfinite(metric):
                    raise ValueError("nonfinite FactorGCL validation IC")
                improved = metric > best + self.params["min_delta"]
                if improved:
                    best, best_state, best_epoch, stale = metric, averaged, epoch, 0
                else:
                    stale += 1
                losses = (totals / used).tolist()
                self.loss_history.append(dict(
                    window_id=context.artifact_dir.name, epoch=epoch, train_loss=losses[0], mse=losses[1],
                    temporal_nce=losses[2], cross_section_nce=losses[3], valid_ic=metric, best_ic=best,
                    is_best=improved, stale_epochs=stale, train_date_count=used, averaged_epochs=len(recent),
                    temporal_pairs=paired, missing_future_stocks=missing, dates_without_temporal_pairs=unpaired_dates,
                    elapsed_seconds=perf_counter() - started,
                ))
                if context.diagnostics.get("print_epoch", False):
                    print(f"factorgcl window={context.artifact_dir.name} epoch={epoch} loss={losses[0]:.6g} "
                          f"mse={losses[1]:.6g} temporal={losses[2]:.6g} cross={losses[3]:.6g} "
                          f"valid_ic={metric:.6g} pairs={paired} missing_future={missing} stale={stale}", flush=True)
                if stale >= self.params["patience"]:
                    break
            self.model.load_state_dict(best_state)
        finally:
            self.model.cpu().eval()
            del optimizer
            _release_torch_memory(torch)
        self.model_info = dict(
            model_class=self.__class__.__name__, alpha_id=context.alpha_id, window_id=context.artifact_dir.name,
            feature_columns=self.feature_columns, params=self.params, best_epoch=best_epoch, best_valid_ic=best,
            epochs_run=len(self.loss_history), train_rows=len(train.frame), valid_rows=len(valid.frame),
            information_cutoff=train.information_cutoff, last_future_feature=max(ends.values()),
            declared_supervision_lookahead_days=train.supervision_lookahead_days, device=str(device),
            label_transform="cross_section_rank_pct_zscore", incidence="binary_prior_and_sigmoid_historical_prototypes",
            temporal_loss="signed_square_positive_square_denominator_mean", cross_loss="cosine_infonce_mean",
            inference="historical_only_complete_date", checkpoint="best_validation_trailing_epoch_parameter_mean",
        )

    def predict_bundle(self, bundle, context):
        if self.model is None:
            raise RuntimeError("FactorGCL is not fitted")
        if list(context.feature_columns) != self.feature_columns:
            raise ValueError("FactorGCL prediction feature order changed")
        source = self._source(bundle)
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        frame = bundle.frame.reset_index(drop=True)
        result = np.empty(len(frame), dtype=np.float32)
        try:
            with torch.no_grad():
                for date, rows in frame.groupby("trade_date", sort=True):
                    history = self._history(int(date), rows, source)
                    score = self._historical(history, device)[0].cpu().numpy()
                    if not np.isfinite(score).all():
                        raise ValueError(f"nonfinite FactorGCL predictions on {date}")
                    result[rows.index.to_numpy()] = score
            return pd.Series(result, index=bundle.frame.index)
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.cpu()
                _release_torch_memory(torch)

    def save(self, path):
        if self.model is None:
            raise RuntimeError("cannot save unfitted FactorGCL")
        torch, _ = _torch_modules()
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(version=1, model_kind="factor_gcl", params=self.params, feature_columns=self.feature_columns,
                        state_dict=_cpu_state_dict(self.model), loss_history=self.loss_history, model_info=self.model_info), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(path, map_location="cpu")
        if saved.get("version") != 1 or saved.get("model_kind") != "factor_gcl":
            raise ValueError("unsupported FactorGCL checkpoint")
        model = cls()
        model.params = _params(saved["params"])
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.model = build_factor_gcl(nn, model.input_dim, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.loss_history, model.model_info = saved["loss_history"], saved["model_info"]
        return model
