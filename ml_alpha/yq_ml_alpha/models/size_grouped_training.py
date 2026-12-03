"""Full-date optimization and artifacts for stock models with fixed SIZE groups."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.size_grouped_sequence import SizeGroupedSequenceProvider
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def demean_stock_groups(values, group_ids, group_counts):
    shape = (len(group_counts), *values.shape[1:])
    totals = values.new_zeros(shape).index_add_(0, group_ids, values)
    means = totals / group_counts[:, None, None]
    return values - means.index_select(0, group_ids)


def _rank_unit(values):
    ranked = pd.Series(values).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    ranked -= ranked.mean()
    norm = np.linalg.norm(ranked)
    return ranked / norm if norm else ranked


@dataclass
class LabeledSection:
    market: np.ndarray
    groups: np.ndarray
    counts: np.ndarray
    rows: np.ndarray
    target: np.ndarray
    weights: np.ndarray | None
    ranks: np.ndarray | None


class SizeGroupedAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "size_grouped_market":
            raise ValueError("size-grouped models require size_grouped_market inputs")
        return SizeGroupedSequenceProvider(config)

    def _normalize_params(self, raw):
        params = dict(raw)
        for key in ("sequence_length", "input_width", "hidden_width", "size_groups", "trend_width",
                    "patch_size", "batch_size", "epochs", "patience"):
            if type(params[key]) is not int or params[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if params["sequence_length"] % params["patch_size"] or params["trend_width"] > params["sequence_length"]:
            raise ValueError("trend width and non-overlapping patches must fit the configured sequence")
        if params["loss"] not in {"negative_ic", "weighted_mse"}:
            raise ValueError("unsupported size-grouped training loss")
        for key in ("lr", "eps", "weight_tau", "weight_alpha", "weight_beta", "weight_decay"):
            if not np.isfinite(params[key]) or params[key] < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if params["lr"] == 0 or params["eps"] == 0:
            raise ValueError("lr and eps must be positive")
        return params

    def _source(self, bundle):
        source = bundle.tensor_source
        if (source is None or source.sequence_length != self.params["sequence_length"]
                or source.groups != self.params["size_groups"] or source.names != self.feature_columns
                or bundle.feature_columns != self.feature_columns):
            raise ValueError("market input history does not match the trained size-grouped model")
        return source

    def _standardize(self, market):
        market -= self.market_mean
        market /= self.market_scale
        np.copyto(market, 0, where=~np.isfinite(market))

    def _scores(self, torch, bundle, date, frame, device, *, training):
        market, _, groups, counts = self._source(bundle).inputs(int(date), frame.ts_code)
        self._standardize(market)
        return self.model(torch.from_numpy(market).to(device), torch.from_numpy(groups).to(device),
                          torch.from_numpy(counts).to(device))

    def _prepare(self, bundle, label, *, validation):
        source = self._source(bundle)
        sections = []
        for date, frame in bundle.frame.groupby("trade_date", sort=True):
            stocks = frame.ts_code
            market, size, groups, counts = source.inputs(int(date), stocks)
            returns = frame[label].to_numpy(dtype=np.float64, na_value=np.nan)
            residual = source.neutralized_target(returns, size, stocks, int(date))
            rows = np.flatnonzero(np.isfinite(residual))
            if len(rows) < 2:
                continue
            target = residual[rows]
            ranks = _rank_unit(target) if validation or self.params["loss"] == "negative_ic" else None
            weights = None
            if self.params["loss"] == "negative_ic":
                if not np.any(ranks):
                    continue
                target = ranks.astype(np.float32)
            else:
                deviation = target.std(dtype=np.float64)
                if deviation <= self.params["eps"]:
                    continue
                target = ((target - target.mean(dtype=np.float64)) / deviation).astype(np.float32)
                excess = np.maximum(target - self.params["weight_tau"], 0.0)
                sigmoid = 1 / (1 + np.exp(-self.params["weight_beta"] * excess))
                weights = (1 + self.params["weight_alpha"] * (sigmoid - 0.5)).astype(np.float32)
            sections.append(LabeledSection(market, groups, counts, rows, target, weights,
                                           ranks if validation else None))
        if not sections:
            raise ValueError("size-grouped split has no usable labeled cross-sections")
        return sections

    def _fit_market_scaler(self, sections):
        width = self.params["input_width"]
        counts = np.zeros(width, dtype=np.int64)
        sums = np.zeros(width, dtype=np.float64)
        square_sums = np.zeros(width, dtype=np.float64)
        for section in sections:
            values = section.market.reshape(-1, width)
            finite = np.isfinite(values)
            counts += finite.sum(axis=0)
            observed = np.where(finite, values, 0)
            sums += observed.sum(axis=0, dtype=np.float64)
            square_sums += np.einsum("ij,ij->j", observed, observed, dtype=np.float64)
        counts = np.maximum(counts, 1)
        mean = sums / counts
        variance = square_sums / counts - mean ** 2
        scale = np.sqrt(np.maximum(variance, 0))
        self.market_mean = mean.astype(np.float32)
        self.market_scale = np.where(scale > self.params["eps"], scale, 1).astype(np.float32)

    def _epoch(self, torch, sections, device, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        total = torch.zeros((), device=device)
        rank_ics = []
        to_device = lambda array: torch.from_numpy(array).to(device)
        with torch.set_grad_enabled(training):
            for section in sections:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                prediction = self.model(to_device(section.market), to_device(section.groups),
                                        to_device(section.counts))
                selected = prediction.index_select(0, to_device(section.rows))
                target = to_device(section.target)
                if section.weights is None:
                    loss = full_date_ic_loss(selected, target, self.params["eps"]) - 1
                else:
                    loss = (to_device(section.weights) * (selected - target).square()).mean()
                if training:
                    loss.backward()
                    optimizer.step()
                else:
                    rank_ics.append(float(_rank_unit(selected.cpu().numpy()) @ section.ranks))
                total += loss.detach()
        return float(total / len(sections)), float(np.mean(rank_ics)) if rank_ics else None

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = self._normalize_params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (train.frame.empty or valid.frame.empty or train.frame.trade_date.max() >= valid.frame.trade_date.min()
                or self.input_dim != params["input_width"] or context.model_search):
            raise ValueError("size-grouped training requires chronological train/validation and fixed inputs")
        started = perf_counter()
        training = self._prepare(train, context.label_column, validation=False)
        self._fit_market_scaler(training)
        validation = self._prepare(valid, context.label_column, validation=True)
        for sections in (training, validation):
            for section in sections:
                self._standardize(section.market)
        diagnostics = _diagnostics(context)
        if diagnostics["enabled"]:
            market_bytes = sum(section.market.nbytes for sections in (training, validation) for section in sections)
            print(f"{self.checkpoint_kind} prepared train_dates={len(training)} valid_dates={len(validation)} "
                  f"market_mib={market_bytes / 2**20:.1f} elapsed_s={perf_counter() - started:.2f}", flush=True)
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = self._network(torch, nn, params).to(device)
        optimizer = self._optimizer(torch, self.model.parameters(), params)
        best, state, best_epoch, stale = -np.inf, None, 0, 0
        self.loss_history = []
        for epoch in range(1, params["epochs"] + 1):
            order = np.random.default_rng(params["seed"] + epoch).permutation(len(training))
            train_loss, _ = self._epoch(torch, [training[i] for i in order], device, optimizer)
            valid_loss, rank_ic = self._epoch(torch, validation, device)
            if not np.isfinite([train_loss, valid_loss, rank_ic]).all():
                raise ValueError(f"nonfinite {self.checkpoint_kind} metrics at epoch {epoch}")
            improved = rank_ic > best
            if improved:
                best, state, best_epoch, stale = rank_ic, _cpu_state_dict(self.model), epoch, 0
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=train_loss,
                valid_loss=valid_loss, valid_rank_ic=rank_ic, best_rank_ic=best, is_best=improved,
                stale_epochs=stale, elapsed_seconds=perf_counter() - started))
            if diagnostics["print_epoch"]:
                print(f"{self.checkpoint_kind} epoch={epoch} train_loss={train_loss:.6g} "
                      f"valid_loss={valid_loss:.6g} valid_rank_ic={rank_ic:.6g} "
                      f"stale={stale}/{params['patience']}", flush=True)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.model_info = dict(params=params, feature_columns=self.feature_columns, best_epoch=best_epoch,
                               best_valid_rank_ic=best, epochs_run=len(self.loss_history),
                               train_dates=len(training), valid_dates=len(validation), loss=params["loss"])

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind=self.checkpoint_kind, version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            market_mean=self.market_mean.tolist(), market_scale=self.market_scale.tolist(),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != cls.checkpoint_kind or saved.get("version") != 1:
            raise ValueError(f"unsupported {cls.checkpoint_kind} checkpoint")
        model = cls()
        model.params = model._normalize_params(saved["params"])
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.market_mean = np.asarray(saved["market_mean"], dtype=np.float32)
        model.market_scale = np.asarray(saved["market_scale"], dtype=np.float32)
        model.model = model._network(torch, nn, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.loss_history, model.model_info = saved["loss_history"], saved["model_info"]
        return model
